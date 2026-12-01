"""Routing functions: named route_after_<node>, return string labels, and are wired with
add_conditional_edges (SPEC.md:63). Stage 4.7 (D-060): no_support, zero relevant chunks or
not_useful -> rewrite_question (one shared cap of 2); any cap or the per-question call limit
-> fallback (SPEC.md:40)."""

from __future__ import annotations

import time

from app.graph.state import Clock, GraphState, time_is_up

PASS_CALLS = 4  # rewrite + IsREL (batched: 1 call) + generate + IsSUP (D-060)


def _room(state: GraphState, calls: int, max_llm_calls: int, now: Clock = time.monotonic) -> bool:
    """Room for `calls` more model calls: under the call limit and before the deadline."""
    return state.get("llm_calls", 0) + calls <= max_llm_calls and not time_is_up(state, now)


def _can_rewrite(
    state: GraphState, max_rewrites: int, max_llm_calls: int, room: int, now: Clock
) -> bool:
    return state.get("rewrite_tries", 0) < max_rewrites and _room(state, room, max_llm_calls, now)


def _rewrite_or_fallback(
    state: GraphState,
    max_rewrites: int,
    max_llm_calls: int,
    room: int = PASS_CALLS,
    now: Clock = time.monotonic,
) -> str:
    ok = _can_rewrite(state, max_rewrites, max_llm_calls, room, now)
    return "rewrite" if ok else "fallback"


def route_after_analyze(state: GraphState) -> str:
    """chat -> answered from the database; comparison -> split into sub-questions (4.8);
    anything else, or no intent, retrieves."""
    intent = state.get("intent")
    if intent == "chat":
        return "chat"
    return "split" if intent == "comparison" else "retrieve"


def route_after_is_relevant(
    state: GraphState,
    *,
    max_rewrites: int,
    max_llm_calls: int,
    room: int = PASS_CALLS,
    now: Clock = time.monotonic,
) -> str:
    """At least one relevant chunk -> generate; zero -> rewrite, not not-found (rule 2)."""
    if state.get("relevant_docs"):
        return "generate" if _room(state, 2, max_llm_calls, now) else "fallback"  # + its IsSUP
    return _rewrite_or_fallback(state, max_rewrites, max_llm_calls, room, now)


def route_after_is_sup(
    state: GraphState,
    *,
    max_revisions: int,
    max_rewrites: int,
    max_llm_calls: int,
    room: int = PASS_CALLS,
    now: Clock = time.monotonic,
) -> str:
    """fully_supported -> is_use; partially_supported -> revise_answer while under the global
    revision cap (D-002), then fallback; no_support or no verdict -> rewrite while allowed."""
    issup = state.get("issup")
    if issup == "fully_supported":
        return "is_use" if _room(state, 1, max_llm_calls, now) else "fallback"
    if issup == "partially_supported":
        if state.get("revise_tries", 0) < max_revisions and _room(state, 2, max_llm_calls, now):
            return "revise_answer"  # revise + the IsSUP re-check
        return "fallback"
    return _rewrite_or_fallback(state, max_rewrites, max_llm_calls, room, now)


def route_after_is_use(
    state: GraphState,
    *,
    max_rewrites: int,
    max_llm_calls: int,
    room: int = PASS_CALLS,
    now: Clock = time.monotonic,
) -> str:
    """useful -> end (even when time is up: the answer is finished); not_useful -> rewrite
    while allowed, else fallback."""
    if state.get("isuse") == "useful":
        return "end"
    return _rewrite_or_fallback(state, max_rewrites, max_llm_calls, room, now)
