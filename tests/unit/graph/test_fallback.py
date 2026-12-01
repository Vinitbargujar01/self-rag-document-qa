"""Stage 4.7: fallback (SPEC.md:38, D-060) and rule 4 (no web path). Fallback makes no LLM
call: it shows only verified statements (rule 3) or a not-found message that says what was
searched (D-007). Mocked LLM only: nothing is ever sent."""

from __future__ import annotations

from app.config import Settings
from app.graph.nodes import DraftStatement, ResolvedSource, fallback
from app.graph.state import initial_state
from tests.unit.graph.test_graph import graph

QUESTION = "What is the notice period?"


def stmt(text: str = "The notice period is thirty days.") -> DraftStatement:
    return DraftStatement(text, [ResolvedSource("C1", "k1", "thirty days", "[a.pdf, p.2]")])


def state_with(**extra):
    base = initial_state(QUESTION, owner_id="u1", collection_id="c1")
    return {**base, "llm_calls": 9, "answer": "UNVERIFIED DRAFT", **extra}


def test_verified_statements_are_shown_with_the_best_pass_not_covered() -> None:
    out = fallback(state_with(verified_statements=[stmt()], verified_outcome="partially_supported",
                              verified_not_covered=["the start date"], revise_tries=2,
                              not_covered=["a later pass item"]), max_revisions=2)  # fmt: skip
    assert out["answer"] == (
        "The notice period is thirty days. [a.pdf, p.2]\n"
        "The documents do not cover: the start date."
    )
    assert out["answer_kind"] == "partial"
    assert "UNVERIFIED" not in out["answer"]  # rule 3


def test_partial_at_the_revision_cap_is_medium() -> None:  # owner decision 1 (D-060)
    out = fallback(state_with(verified_statements=[stmt()], verified_outcome="partially_supported",
                              revise_tries=2), max_revisions=2)  # fmt: skip
    assert out["confidence"] == "medium"


def test_every_other_fallback_is_low() -> None:
    cases = [
        {"verified_outcome": "partially_supported", "revise_tries": 1},  # call limit
        {"verified_outcome": "fully_supported", "revise_tries": 0},  # not useful / limit
        {"verified_outcome": "fully_supported", "revise_tries": 2},
    ]
    for extra in cases:
        out = fallback(state_with(verified_statements=[stmt()], **extra), max_revisions=2)
        assert out["confidence"] == "low", extra


def test_nothing_verified_gives_the_not_found_message() -> None:  # F02 case, D-007
    out = fallback(state_with(verified_statements=[], not_covered=["the notice period"],
                              queries_tried=[QUESTION, "notice period termination days"]),
                   max_revisions=2)  # fmt: skip
    answer = out["answer"]
    assert QUESTION in answer and "notice period termination days" in answer
    assert "do not cover" not in answer
    assert out["answer_kind"] == "not_found" and out["confidence"] == "low"


def test_fallback_makes_no_call_and_traces_itself() -> None:
    out = fallback(state_with(verified_statements=[]), max_revisions=2)
    assert out.get("llm_calls", 9) == 9
    assert out["trace"][0]["node"] == "fallback" and out["trace"][0]["tokens"] == 0


def test_no_web_node(answer_llm) -> None:  # rule 4: web path dropped (D-054, D-055)
    compiled, *_ = graph(answer_llm)
    assert not [n for n in compiled.get_graph().nodes if "web" in n.casefold()]
    assert Settings().web_search_enabled is False


# ------------------------------------------- Phase 8 Task 6 (D-075): the question's time limit

from app.graph.nodes import NOT_FOUND, TOO_SLOW  # noqa: E402

LATE = {"deadline_at": 10.0, "time_limit_s": 180.0}


def test_time_up_with_nothing_verified_says_too_slow() -> None:
    out = fallback(state_with(**LATE), max_revisions=2, now=lambda: 20.0)
    assert out["answer"] == TOO_SLOW.format(seconds=180)
    assert out["answer"].startswith("This question took longer than the time limit (180 s)")
    assert (out["answer_kind"], out["confidence"]) == ("timeout", "low")
    assert "time limit reached" in out["trace"][0]["reason"]
    assert "UNVERIFIED" not in out["answer"]  # rule 3


def test_time_up_keeps_verified_statements() -> None:
    out = fallback(state_with(verified_statements=[stmt()], verified_outcome="fully_supported",
                              **LATE), max_revisions=2, now=lambda: 20.0)  # fmt: skip
    assert out["answer"].startswith("The notice period is thirty days. [a.pdf, p.2]")
    assert out["answer_kind"] == "partial"
    assert "time limit reached" in out["trace"][0]["reason"]


def test_before_the_deadline_the_fallback_is_unchanged() -> None:
    out = fallback(state_with(**LATE), max_revisions=2, now=lambda: 5.0)
    assert out["answer"] == NOT_FOUND.format(queries=f'"{QUESTION}"')
    assert out["answer_kind"] == "not_found" and "time limit" not in out["trace"][0]["reason"]


def test_without_a_deadline_the_fallback_ignores_the_clock() -> None:
    out = fallback(state_with(), max_revisions=2, now=lambda: 10.0**9)
    assert out["answer_kind"] == "not_found"
