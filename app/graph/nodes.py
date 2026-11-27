"""Graph nodes: one small function each, state in, partial update out (SPEC.md:63).

Dependencies (the LLM client, the retriever, the document list) are passed as keyword
arguments and bound once in app/graph/build.py, so tests pass fakes.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Literal

from pydantic import BaseModel, Field

from app.baseline import Retriever
from app.graph.state import GraphState, TraceEntry
from app.llm import CallInfo, LLMClient, Messages
from app.prompts import ANALYZE_SYSTEM, ANALYZE_USER, ANALYZE_VERSION

ListDocuments = Callable[[str, str], list[dict]]  # (owner_id, collection_id) -> rows


class AnalyzeDecision(BaseModel):
    intent: Literal["chat", "lookup", "overview", "comparison"] = Field(
        description="One of chat, lookup, overview or comparison, chosen by the rules in the "
        "instructions."
    )
    reason: str = Field(description="One short sentence explaining the choice.")


def _entry(
    node: str, decision: str, reason: str, start: float, info: CallInfo | None = None
) -> TraceEntry:
    return TraceEntry(
        node=node,
        decision=decision,
        reason=reason,
        duration_ms=round((time.perf_counter() - start) * 1000, 1),
        tokens=(info.input_tokens + info.output_tokens) if info else 0,
        cost=info.shadow_cost_usd if info else 0.0,
        cached=info.cached if info else False,
        waited_s=round(sum(w.seconds for w in info.waits), 3) if info else 0.0,
    )


# ---------------------------------------------------------------------- analyze_query


def analyze_messages(question: str) -> Messages:
    return [("system", ANALYZE_SYSTEM), ("human", ANALYZE_USER.format(question=question))]


def analyze_query(state: GraphState, *, llm: LLMClient) -> dict:
    """The intent of the user's question (never of the search query: rule 1)."""
    start = time.perf_counter()
    decision, info = llm.structured(
        "analyze",
        AnalyzeDecision,
        analyze_messages(state["question"]),
        ANALYZE_VERSION,
        label="analyze_query",
    )
    return {
        "intent": decision.intent,
        "llm_calls": state.get("llm_calls", 0) + 1,
        "trace": [_entry("analyze_query", decision.intent, decision.reason, start, info)],
    }


# ------------------------------------------------------------------------ chat_answer

SOURCE_NOTE = "(Source: the collection's document list in the app database.)"


def chat_answer(state: GraphState, *, list_documents: ListDocuments) -> dict:
    """Greetings and questions about the app or the collection, answered from the database,
    never from model knowledge (SPEC.md:30; D-007: the answer names its source)."""
    start = time.perf_counter()
    docs = list_documents(state["owner_id"], state["collection_id"])
    selected = state.get("doc_ids")
    if selected is not None:
        docs = [d for d in docs if d["id"] in selected]
    if docs:
        names = ", ".join(f"{d['file_name']} ({d['status']})" for d in docs)
        count = f"{len(docs)} document{'s' if len(docs) != 1 else ''}"
        answer = (
            f"This collection has {count}: {names}. Ask a question about their content and "
            f"I will answer from them with citations. {SOURCE_NOTE}"
        )
    else:
        answer = (
            "This collection has no documents yet. Upload a file to ask questions about it. "
            f"{SOURCE_NOTE}"
        )
    return {
        "answer": answer,
        "citations": [],
        "trace": [_entry("chat_answer", "answered", f"{len(docs)} documents listed", start)],
    }


# --------------------------------------------------------------------------- retrieve

OWN_PATH_LATER: dict[str, str] = {
    "overview": "overview: its own path (stored summaries) comes in stage 4.8; lookup search used",
    "comparison": "comparison: its own path (one sub-question per document) comes in stage "
    "4.8; lookup search used",
}


def retrieve(state: GraphState, *, retriever: Retriever, k: int) -> dict:
    """Search with retrieval_query, which starts as the user's question (rule 1)."""
    start = time.perf_counter()
    hits = retriever.search(state["owner_id"], state["collection_id"], state["retrieval_query"], k)
    intent = state.get("intent") or "lookup"
    reason = OWN_PATH_LATER.get(intent, "hybrid search with retrieval_query")
    return {
        "docs": [c for c, _ in hits],
        "rerank_scores": [s for _, s in hits],
        "trace": [_entry("retrieve", f"{len(hits)} chunks", reason, start)],
    }
