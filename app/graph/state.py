"""The Self-RAG graph state (SPEC.md:41; D-009, D-010, D-051).

Every field is optional (total=False, rule 14). Per-pass fields belong to one retrieval
pass and are cleared by `reset_pass()` before a new pass (rule 9, used from 4.7); global
fields live for the whole question. `trace` is append-only: each node returns a list of new
entries and LangGraph adds them to the list (the `operator.add` reducer).
"""

from __future__ import annotations

import operator
import time
from collections.abc import Callable
from typing import Annotated, Any, Literal, TypedDict

from app.llm import CallPolicy

Intent = Literal["chat", "lookup", "overview", "comparison"]


class TraceEntry(TypedDict, total=False):
    node: str
    decision: str
    reason: str
    duration_ms: float
    tokens: int  # input + output tokens of the node's LLM calls (0 without a call)
    cost: float  # shadow cost in USD (free tier: nothing is billed)
    cached: bool  # answered from the LLM cache (no request sent)
    waited_s: float  # time a rate limit held the node's calls back


class GraphState(TypedDict, total=False):
    # global (D-010; D-051 for the D-009 extras D-010 does not name)
    question: str
    retrieval_query: str
    collection_id: str
    owner_id: str
    doc_ids: list[str] | None
    intent: Intent
    rewrite_tries: int
    revise_tries: int
    llm_calls: int
    verified_statements: list[Any]
    trace: Annotated[list[TraceEntry], operator.add]
    confidence: str | None
    citations: list[Any]
    chat_history: list[tuple[str, str]]
    comparison_targets: list[str]
    # global, D-060 (4.7, 4.8)
    queries_tried: list[str]  # every search query of this question (D-007 not-found text)
    verified_outcome: str | None  # issup of the pass that produced verified_statements
    verified_not_covered: list[str]  # not_covered of that same pass
    sub_questions: list[str]  # comparison: one per target
    answer_kind: str | None  # verified | partial | not_found
    # global, D-082: ready documents a collection overview could not use (no summary yet)
    summaries_missing: list[str]
    # global, D-064 (Phase 5): the question made standalone by condensing (none without history)
    standalone_question: str
    # global, D-075 (Phase 8): the question's time limit; absent = no limit (evaluation runners)
    deadline_at: float  # clock time after which no new model call starts
    time_limit_s: float  # the limit in seconds, for the message
    max_llm_retries: int  # D-076: replaces the retry setting for this question's model calls
    # per pass (D-010)
    docs: list[Any]
    relevant_docs: list[Any]
    statements: list[Any]
    not_covered: list[str]  # D-056: what the passages do not answer (4.3)
    pass_verified: list[Any]  # D-062: this pass's verified statements (confidence, citations)
    answer: str | None
    issup: str | None
    unsupported_claims: list[str]
    isuse: str | None
    use_reason: str | None
    rerank_scores: list[float]


PASS_DEFAULTS: dict[str, Any] = {
    "docs": [],
    "relevant_docs": [],
    "statements": [],
    "not_covered": [],
    "pass_verified": [],
    "answer": None,
    "issup": None,
    "unsupported_claims": [],
    "isuse": None,
    "use_reason": None,
    "rerank_scores": [],
}
PER_PASS_FIELDS = tuple(PASS_DEFAULTS)
GLOBAL_FIELDS = tuple(f for f in GraphState.__annotations__ if f not in PASS_DEFAULTS)


Clock = Callable[[], float]


def time_is_up(state: GraphState, now: Clock = time.monotonic) -> bool:
    """The question's time limit (D-075): true once the clock passes `deadline_at`. A state
    without a deadline (every evaluation runner) never runs out of time."""
    deadline = state.get("deadline_at")
    return deadline is not None and now() >= deadline


def policy_from_state(state: GraphState, now: Clock = time.monotonic) -> CallPolicy | None:
    """The call policy of one question's model calls (D-076): the seconds left before its
    deadline and its retry count. None when the state has neither (every evaluation runner), so
    those behave exactly as before."""
    deadline = state.get("deadline_at")
    retries = state.get("max_llm_retries")
    if deadline is None and retries is None:
        return None
    remaining = None if deadline is None else (lambda: deadline - now())
    return CallPolicy(remaining_s=remaining, max_retries=retries)


def asked(state: GraphState) -> str:
    """The question every node after analyze_query works on (D-064): the standalone question
    when condensing made one, else the user's own words (rule 1)."""
    return state.get("standalone_question") or state["question"]


def reset_pass() -> dict[str, Any]:
    """The update that clears every per-pass field (fresh lists, never shared)."""
    return {k: ([] if isinstance(v, list) else v) for k, v in PASS_DEFAULTS.items()}


def initial_state(
    question: str,
    *,
    owner_id: str,
    collection_id: str,
    doc_ids: list[str] | None = None,
    chat_history: list[tuple[str, str]] | None = None,
    deadline_at: float | None = None,
    time_limit_s: float | None = None,
    max_llm_retries: int | None = None,
) -> GraphState:
    """The first search uses the user's question (rule 1); the history never replaces it. A
    deadline is set only for the running app (D-075); without one there is no time limit."""
    state = GraphState(
        question=question,
        retrieval_query=question,
        owner_id=owner_id,
        collection_id=collection_id,
        doc_ids=doc_ids,
        chat_history=list(chat_history or []),
        rewrite_tries=0,
        revise_tries=0,
        llm_calls=0,
        verified_statements=[],
        queries_tried=[question],
        trace=[],
    )
    if deadline_at is not None:
        state["deadline_at"] = deadline_at
        if time_limit_s is not None:
            state["time_limit_s"] = time_limit_s
    if max_llm_retries is not None:
        state["max_llm_retries"] = max_llm_retries
    return state
