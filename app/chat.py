"""The chat service (Phase 5, D-064): one question in a conversation, with its history.

`ask` refuses another owner's conversation and any document outside the conversation's
collection before the graph runs, gives the graph the history window, and stores the user
turn and the assistant turn together. Citations are rebuilt from the verified statements by
chunk id (the graph's `citations` field is never filled, and the best pass's chunks may be
gone from relevant_docs). The caller builds the graph with condense_on_error="continue".
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass

from app.config import Settings
from app.graph.nodes import ListDocuments
from app.graph.state import GraphState, initial_state
from app.retrieval.naive import ChunkRecord
from app.storage.chats import ChatStore, Turn, history_window

ChunkLookup = Callable[[str, Sequence[str]], dict[str, ChunkRecord]]  # (owner, ids) -> records
TITLE_CHARS = 60
SHOWN_KINDS = ("verified", "partial")  # answers whose verified statements are shown
NOT_SUMMARIZED = (
    "Not included, because they have no summary yet: {names}. Summarize them under Documents, "
    "or ask about them by name."
)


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
    message_id: str | None = None  # the stored answer's id, so the UI can attach feedback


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
    # review finding 3: a document deleted while the question ran is gone from storage, but
    # its record is still in this pass's state; the citation then reads back as deleted
    for record in [*(state.get("relevant_docs") or []), *(state.get("docs") or [])]:
        rid = getattr(record, "chunk_id", None)
        if rid is not None and rid not in chunks and record.owner_id == owner_id:
            chunks[rid] = record
    out, seen = [], set()
    for s in sources:
        chunk = chunks.get(s.chunk_id or "")
        if chunk is None or (s.chunk_id, s.quote) in seen:
            continue
        seen.add((s.chunk_id, s.quote))
        out.append({"document_id": chunk.document_id, "file_name": chunk.file_name,
                    "locator": s.locator, "quote": s.quote})  # fmt: skip
    return out


def with_missing_summaries(state: GraphState) -> str:
    """The answer; when it was built from document summaries, also which documents were left
    out for having none (D-082). Written by code from the document list, not by the model."""
    answer = state.get("answer") or ""
    names = state.get("summaries_missing") or []
    sources = [s for st in state.get("verified_statements") or [] for s in st.sources]
    from_summaries = any((s.chunk_id or "").startswith("sum:") for s in sources)
    if not names or not from_summaries or state.get("answer_kind") not in SHOWN_KINDS:
        return answer
    return f"{answer}\n\n{NOT_SUMMARIZED.format(names=', '.join(names))}"


class ChatService:
    def __init__(
        self,
        store: ChatStore,
        graph,
        settings: Settings,
        lookup: ChunkLookup,
        *,
        list_documents: ListDocuments,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.store, self.graph, self.settings = store, graph, settings
        self.lookup, self.list_documents = lookup, list_documents
        self.clock = clock  # the question's time limit runs on this clock (D-075)

    def start(self, owner_id: str, collection_id: str, first_question: str) -> str:
        return self.store.create_conversation(owner_id, collection_id, first_question[:TITLE_CHARS])

    def ask(
        self,
        owner_id: str,
        conversation_id: str,
        question: str,
        doc_ids: list[str] | None = None,
    ) -> ChatReply:
        """The whole question at once: `ask_stream` read to the end."""
        reply = None
        for kind, payload in self.ask_stream(owner_id, conversation_id, question, doc_ids):
            if kind == "reply":
                reply = payload
        assert reply is not None
        return reply

    def ask_stream(
        self,
        owner_id: str,
        conversation_id: str,
        question: str,
        doc_ids: list[str] | None = None,
    ) -> Iterator[tuple[str, dict | ChatReply]]:
        """Phase 6 (D-066): yields ("trace", entry) as each node finishes, then ("reply",
        ChatReply) once both turns are stored. An error raises and stores nothing (rule 3)."""
        conv = self.store.conversation(owner_id, conversation_id)  # refuses another owner's
        collection_id = conv["collection_id"]
        known = {d["id"]: d["file_name"] for d in self.list_documents(owner_id, collection_id)}
        if doc_ids is not None:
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
        start = initial_state(
            question,
            owner_id=owner_id,
            collection_id=collection_id,
            doc_ids=doc_ids,
            chat_history=window,
            deadline_at=self.clock() + self.settings.question_time_limit_seconds,
            time_limit_s=self.settings.question_time_limit_seconds,
        )
        out: GraphState = start
        sent = 0
        config = {"recursion_limit": self.settings.recursion_limit}  # not LangGraph's 25
        for state in self.graph.stream(start, config=config, stream_mode="values"):
            out = state
            entries = state.get("trace") or []
            for entry in entries[sent:]:
                yield "trace", dict(entry)
            sent = len(entries)
        standalone = out.get("standalone_question") or question
        citations = citations_from(out, owner_id, self.lookup)
        trace = [dict(e) for e in out.get("trace") or []]
        answer = with_missing_summaries(out)
        stored = self.store.add_exchange_if_sources_exist(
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
        if stored is None:
            # The document was deleted while the question ran; storing the answer would keep
            # text from a deleted file. The check and the store are one step (D-076).
            self.store.note_removed(owner_id, conversation_id)
            yield (
                "reply",
                ChatReply(conversation_id, answer, out.get("answer_kind"), out.get("confidence"),
                          citations, standalone, trace, out.get("llm_calls", 0), None),
            )  # fmt: skip
            return
        _, answer_seq = stored
        self._scrub_deleted(owner_id, collection_id, known)
        yield (
            "reply",
            ChatReply(
                conversation_id,
                answer,
                out.get("answer_kind"),
                out.get("confidence"),
                citations,
                standalone,
                trace,
                out.get("llm_calls", 0),
                self.store.message_id(owner_id, conversation_id, answer_seq),
            ),
        )

    def _scrub_deleted(self, owner_id: str, collection_id: str, before: dict[str, str]) -> None:
        """A document deleted while the question ran was scrubbed before this answer was stored,
        so its name is scrubbed again (D-082, rule 21). A delete after this check scrubs the
        stored answer itself."""
        left = {d["id"]: d["file_name"] for d in self.list_documents(owner_id, collection_id)}
        still_used = {name.lower() for name in left.values()}
        for doc_id, name in before.items():
            if doc_id not in left and name.lower() not in still_used:
                self.store.scrub_file_name(owner_id, collection_id, name)
