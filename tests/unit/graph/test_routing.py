"""Routing (SPEC.md:40): 4.1 route_after_analyze, 4.4 route_after_is_sup, 4.7 rewrite and
fallback (D-060)."""

from __future__ import annotations

import inspect

import pytest

from app.graph import routing
from app.graph.routing import (
    route_after_analyze,
    route_after_is_relevant,
    route_after_is_sup,
    route_after_is_use,
)


def test_chat_goes_to_the_chat_answer() -> None:
    assert route_after_analyze({"intent": "chat"}) == "chat"


def test_comparison_is_split_first() -> None:  # 4.8, D-060
    assert route_after_analyze({"intent": "comparison"}) == "split"


@pytest.mark.parametrize("intent", ["lookup", "overview"])
def test_document_intents_retrieve(intent: str) -> None:
    assert route_after_analyze({"intent": intent}) == "retrieve"


@pytest.mark.parametrize("state", [{}, {"intent": None}, {"intent": "unknown"}])
def test_a_missing_or_unknown_intent_retrieves(state: dict) -> None:
    assert route_after_analyze(state) == "retrieve"


def test_routing_functions_are_named_route_after_and_return_labels() -> None:
    funcs = [f for n, f in inspect.getmembers(routing, inspect.isfunction)
             if f.__module__ == routing.__name__ and not n.startswith("_")]  # fmt: skip
    assert funcs and all(f.__name__.startswith("route_after_") for f in funcs)
    assert all(inspect.signature(f).return_annotation in (str, "str") for f in funcs)


# ------------------------------------------------- after is_sup (4.4, 4.7 D-060)

CAPS = {"max_rewrites": 2, "max_llm_calls": 20}


def after(issup, revise_tries=0, llm_calls=4, rewrite_tries=0, max_revisions=2):
    state = {"issup": issup, "revise_tries": revise_tries, "llm_calls": llm_calls,
             "rewrite_tries": rewrite_tries}  # fmt: skip
    return route_after_is_sup(state, max_revisions=max_revisions, **CAPS)


def test_fully_supported_goes_to_is_use() -> None:
    assert after("fully_supported") == "is_use"


def test_partially_supported_is_revised_while_under_the_cap() -> None:
    assert after("partially_supported", revise_tries=0) == "revise_answer"
    assert after("partially_supported", revise_tries=1) == "revise_answer"


def test_partial_at_the_revision_cap_goes_to_fallback() -> None:  # rule 13, D-002, D-060
    assert after("partially_supported", revise_tries=2) == "fallback"


@pytest.mark.parametrize("issup", ["no_support", None, "unknown"])
def test_no_support_rewrites_while_allowed(issup) -> None:  # SPEC.md:40
    assert after(issup) == "rewrite"
    assert after(issup, rewrite_tries=1) == "rewrite"
    assert after(issup, rewrite_tries=2) == "fallback"  # one shared cap of 2


def test_a_rewrite_needs_room_for_a_whole_pass() -> None:  # rewrite+IsREL+generate+IsSUP
    assert after("no_support", llm_calls=16) == "rewrite"
    assert after("no_support", llm_calls=17) == "fallback"


def test_the_call_limit_stops_a_revision_that_would_pass_it() -> None:  # rule 13
    assert after("partially_supported", llm_calls=18) == "revise_answer"  # 18 + 2 = 20
    assert after("partially_supported", llm_calls=19) == "fallback"


def test_the_call_limit_sends_is_use_that_would_pass_it_to_fallback() -> None:
    assert after("fully_supported", llm_calls=19) == "is_use"
    assert after("fully_supported", llm_calls=20) == "fallback"


# ------------------------------------------------------- after is_relevant (4.7)


def rel(n_relevant, rewrite_tries=0, llm_calls=2):
    state = {"relevant_docs": ["c"] * n_relevant, "rewrite_tries": rewrite_tries,
             "llm_calls": llm_calls}  # fmt: skip
    return route_after_is_relevant(state, **CAPS)


def test_relevant_chunks_go_to_generation() -> None:
    assert rel(1) == "generate"
    assert rel(1, rewrite_tries=2) == "generate"


def test_zero_relevant_rewrites_not_not_found() -> None:  # rule 2
    assert rel(0) == "rewrite"
    assert rel(0, rewrite_tries=1) == "rewrite"


def test_zero_relevant_at_the_cap_or_limit_goes_to_fallback() -> None:
    assert rel(0, rewrite_tries=2) == "fallback"
    assert rel(0, llm_calls=17) == "fallback"


def test_relevant_but_no_room_to_generate_goes_to_fallback() -> None:  # rule 13
    assert rel(1, llm_calls=20) == "fallback"


def test_generation_needs_room_for_its_issup_check() -> None:  # final review: 19+2 > 20
    assert rel(1, llm_calls=18) == "generate"  # generate + IsSUP = 20
    assert rel(1, llm_calls=19) == "fallback"


# ----------------------------------------------------------- after is_use (4.7)


def use(isuse, rewrite_tries=0, llm_calls=5):
    state = {"isuse": isuse, "rewrite_tries": rewrite_tries, "llm_calls": llm_calls}
    return route_after_is_use(state, **CAPS)


def test_useful_ends() -> None:
    assert use("useful") == "end"
    assert use("useful", llm_calls=20) == "end"


@pytest.mark.parametrize("isuse", ["not_useful", None])
def test_not_useful_rewrites_then_falls_back(isuse) -> None:
    assert use(isuse) == "rewrite"
    assert use(isuse, rewrite_tries=2) == "fallback"
    assert use(isuse, llm_calls=17) == "fallback"


# ------------------------------------------- Phase 8 Task 6 (D-075): the question's time limit

CAPS = {"max_rewrites": 2, "max_llm_calls": 20}
DOC = object()


def at(seconds: float):
    return lambda: seconds


def timed(state: dict, deadline: float = 50.0) -> dict:
    return {**state, "deadline_at": deadline}


TIME_UP_CASES = [  # each would go on to another model call if there were time
    (route_after_is_relevant, {"relevant_docs": [DOC]}, {**CAPS}),
    (route_after_is_relevant, {"relevant_docs": []}, {**CAPS}),
    (route_after_is_sup, {"issup": "fully_supported"}, {**CAPS, "max_revisions": 2}),
    (route_after_is_sup, {"issup": "partially_supported"}, {**CAPS, "max_revisions": 2}),
    (route_after_is_sup, {"issup": "no_support"}, {**CAPS, "max_revisions": 2}),
    (route_after_is_use, {"isuse": "not_useful"}, {**CAPS}),
]
NORMAL_ROUTES = ["generate", "rewrite", "is_use", "revise_answer", "rewrite", "rewrite"]


@pytest.mark.parametrize(("router", "state", "kw"), TIME_UP_CASES)
def test_time_up_routes_every_router_to_fallback(router, state, kw) -> None:
    assert router(timed(state), now=at(100.0), **kw) == "fallback"


def test_time_up_does_not_throw_away_a_finished_useful_answer() -> None:
    assert route_after_is_use(timed({"isuse": "useful"}), now=at(100.0), **CAPS) == "end"


@pytest.mark.parametrize(("case", "expected"), list(zip(TIME_UP_CASES, NORMAL_ROUTES, strict=True)))
def test_before_the_deadline_routing_is_unchanged(case, expected) -> None:
    router, state, kw = case
    assert router(timed(state), now=at(40.0), **kw) == expected


@pytest.mark.parametrize(("case", "expected"), list(zip(TIME_UP_CASES, NORMAL_ROUTES, strict=True)))
def test_no_deadline_means_no_time_limit(case, expected) -> None:
    router, state, kw = case
    assert router(state, now=at(10.0**9), **kw) == expected  # evaluation runners set no deadline
    assert router(state, **kw) == expected  # and the default clock is never consulted
