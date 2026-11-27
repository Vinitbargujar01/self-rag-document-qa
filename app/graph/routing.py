"""Routing functions: named route_after_<node>, return string labels, and are wired with
add_conditional_edges (SPEC.md:63)."""

from __future__ import annotations

from app.graph.state import GraphState


def route_after_analyze(state: GraphState) -> str:
    """chat -> answered from the database; anything else, or no intent, retrieves."""
    return "chat" if state.get("intent") == "chat" else "retrieve"


def route_after_is_sup(state: GraphState, *, max_revisions: int, max_llm_calls: int) -> str:
    """fully_supported -> is_use; partially_supported -> revise_answer while under the global
    revision cap (D-002); anything else, or a next step that would pass the per-question call
    limit (rule 13), -> stop. Stage 4.7 replaces "stop" with rewrite and fallback."""
    calls = state.get("llm_calls", 0)
    issup = state.get("issup")
    if issup == "fully_supported" and calls + 1 <= max_llm_calls:
        return "is_use"
    if (
        issup == "partially_supported"
        and state.get("revise_tries", 0) < max_revisions
        and calls + 2 <= max_llm_calls  # revise + the IsSUP re-check
    ):
        return "revise_answer"
    return "stop"
