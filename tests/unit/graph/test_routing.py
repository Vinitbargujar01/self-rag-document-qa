"""Stage 4.1: route_after_analyze. Retrieve by default (SPEC.md:30)."""

from __future__ import annotations

import inspect

import pytest

from app.graph import routing
from app.graph.routing import route_after_analyze


def test_chat_goes_to_the_chat_answer() -> None:
    assert route_after_analyze({"intent": "chat"}) == "chat"


@pytest.mark.parametrize("intent", ["lookup", "overview", "comparison"])
def test_document_intents_retrieve(intent: str) -> None:
    assert route_after_analyze({"intent": intent}) == "retrieve"


@pytest.mark.parametrize("state", [{}, {"intent": None}, {"intent": "unknown"}])
def test_a_missing_or_unknown_intent_retrieves(state: dict) -> None:
    assert route_after_analyze(state) == "retrieve"


def test_routing_functions_are_named_route_after_and_return_labels() -> None:
    funcs = [f for n, f in inspect.getmembers(routing, inspect.isfunction)
             if f.__module__ == routing.__name__]  # fmt: skip
    assert funcs and all(f.__name__.startswith("route_after_") for f in funcs)
    assert all(inspect.signature(f).return_annotation in (str, "str") for f in funcs)
