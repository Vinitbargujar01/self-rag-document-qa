"""Stage 4.1: route_after_analyze. Retrieve by default (SPEC.md:30)."""

from __future__ import annotations

import inspect

import pytest

from app.graph import routing
from app.graph.routing import route_after_analyze, route_after_is_sup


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


# ------------------------------------------------------------- after is_sup (4.4)


def after(issup, revise_tries=0, llm_calls=4, max_revisions=2, max_llm_calls=20):
    state = {"issup": issup, "revise_tries": revise_tries, "llm_calls": llm_calls}
    return route_after_is_sup(state, max_revisions=max_revisions, max_llm_calls=max_llm_calls)


def test_fully_supported_goes_to_is_use() -> None:
    assert after("fully_supported") == "is_use"


def test_partially_supported_is_revised_while_under_the_cap() -> None:
    assert after("partially_supported", revise_tries=0) == "revise_answer"
    assert after("partially_supported", revise_tries=1) == "revise_answer"


def test_the_revision_cap_is_two_and_global() -> None:  # rule 13, D-002
    assert after("partially_supported", revise_tries=2) == "stop"


@pytest.mark.parametrize("issup", ["no_support", None, "unknown"])
def test_no_support_or_a_missing_verdict_stops(issup) -> None:  # 4.7 adds rewrite/fallback
    assert after(issup) == "stop"


def test_the_call_limit_stops_a_revision_that_would_pass_it() -> None:  # rule 13
    assert after("partially_supported", llm_calls=18) == "revise_answer"  # 18 + 2 = 20
    assert after("partially_supported", llm_calls=19) == "stop"


def test_the_call_limit_stops_is_use_that_would_pass_it() -> None:
    assert after("fully_supported", llm_calls=19) == "is_use"
    assert after("fully_supported", llm_calls=20) == "stop"
