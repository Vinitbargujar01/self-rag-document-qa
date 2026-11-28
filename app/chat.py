"""The chat service (Phase 5, D-064): one question in a conversation, with its history.

`ask` refuses another owner's conversation and any document outside the conversation's
collection before the graph runs, gives the graph the history window, and stores the user
turn and the assistant turn together. Citations are rebuilt from the verified statements by
chunk id (the graph's `citations` field is never filled, and the best pass's chunks may be
gone from relevant_docs). The caller builds the graph with condense_on_error="continue".
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

from app.config import Settings
from app.graph.nodes import ListDocuments
from app.graph.state import GraphState, initial_state
from app.retrieval.naive import ChunkRecord
from app.storage.chats import ChatStore, Turn, history_window

ChunkLookup = Callable[[str, Sequence[str]], dict[str, ChunkRecord]]  # (owner, ids) -> records
TITLE_CHARS = 60
SHOWN_KINDS = ("verified", "partial")  # answers whose verified statements are shown


class DocumentNotInCollectionError(ValueError):
    """A selected document is not one of this owner's documents in the conversation's
    collection."""


@dataclass(frozen=True)
class ChatReply:
    conversation_id: str
    answer: str
    answer_kind: str | None
    confidence: str | None
    citations: list[dict]
    standalone_question: str
    trace: list[dict]
    llm_calls: int = 0  # every LLM call of the question, cached or not


def lookup_from_records(records: Iterable[ChunkRecord]) -> ChunkLookup:
    """A chunk lookup over records already loaded (tests, the demo); filters by owner."""
    by_id = {r.chunk_id: r for r in records}

    def lookup(owner_id: str, chunk_ids: Sequence[str]) -> dict[str, ChunkRecord]:
        found = (by_id.get(i) for i in chunk_ids)
        return {r.chunk_id: r for r in found if r is not None and r.owner_id == owner_id}

    return lookup


def citations_from(state: GraphState, owner_id: str, lookup: ChunkLookup) -> list[dict]:
    """One citation per (chunk, quote) of the statements that are shown; none for not-found
    or chat answers."""
    if state.get("answer_kind") not in SHOWN_KINDS:
        return []
    sources = [s for st in state.get("verified_statements") or [] for s in st.sources]
    chunks = lookup(owner_id, list(dict.fromkeys(s.chunk_id for s in sources if s.chunk_id)))
    out, seen = [], set()
    for s in sources:
        chunk = chunks.get(s.chunk_id or "")
        if chunk is None or (s.chunk_id, s.quote) in seen:
            continue
        seen.add((s.chunk_id, s.quote))
        out.append({"document_id": chunk.document_id, "file_name": chunk.file_name,
                    "locator": s.locator, "quote": s.quote})  # fmt: skip
    return out


class ChatService:
    def __init__(
        self,
        store: ChatStore,
        graph,
        settings: Settings,
        lookup: ChunkLookup,
        *,
        list_documents: ListDocuments,
    ) -> None:
        self.store, self.graph, self.settings = store, graph, settings
        self.lookup, self.list_documents = lookup, list_documents

    def start(self, owner_id: str, collection_id: str, first_question: str) -> str:
        return self.store.create_conversation(owner_id, collection_id, first_question[:TITLE_CHARS])

    def ask(
        self,
        owner_id: str,
        conversation_id: str,
        question: str,
        doc_ids: list[str] | None = None,
    ) -> ChatReply:
        conv = self.store.conversation(owner_id, conversation_id)  # refuses another owner's
        collection_id = conv["collection_id"]
        if doc_ids is not None:
            known = {d["id"] for d in self.list_documents(owner_id, collection_id)}
            unknown = [d for d in doc_ids if d not in known]
            if unknown:
                raise DocumentNotInCollectionError(
                    f"not documents of this collection: {', '.join(unknown)}"
                )
        window = history_window(
            self.store.turns(owner_id, conversation_id),
            max_exchanges=self.settings.chat_history_turns,
            max_chars=self.settings.chat_turn_max_chars,
        )
        out = self.graph.invoke(
            initial_state(
                question,
                owner_id=owner_id,
                collection_id=collection_id,
                doc_ids=doc_ids,
                chat_history=window,
            )  # fmt: skip
        )
        standalone = out.get("standalone_question") or question
        citations = citations_from(out, owner_id, self.lookup)
        trace = [dict(e) for e in out.get("trace") or []]
        answer = out.get("answer") or ""
        self.store.add_exchange(
            owner_id,
            conversation_id,
            Turn("user", question, standalone_question=standalone),
            Turn(
                "assistant",
                answer,
                answer_kind=out.get("answer_kind"),
                confidence=out.get("confidence"),
                citations=citations,
                trace=trace,
            ),  # fmt: skip
        )
        return ChatReply(
            conversation_id,
            answer,
            out.get("answer_kind"),
            out.get("confidence"),
            citations,
            standalone,
            trace,
            out.get("llm_calls", 0),
        )
