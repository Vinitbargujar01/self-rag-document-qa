"""Routing functions: named route_after_<node>, return string labels, and are wired with
add_conditional_edges (SPEC.md:63)."""

from __future__ import annotations

from app.graph.state import GraphState


def route_after_analyze(state: GraphState) -> str:
    """chat -> answered from the database; anything else, or no intent, retrieves."""
    return "chat" if state.get("intent") == "chat" else "retrieve"
