"""Stage 4.6: is_use (IsUSE, D-058) and confidence on the useful path (D-050). IsUSE sees only
the verified answer. Mocked LLM only: nothing is ever sent."""

from __future__ import annotations

import pytest

from app.graph.nodes import (
    DraftStatement,
    ResolvedSource,
    UseDecision,
    confidence_for,
    is_use,
    isuse_messages,
)
from app.graph.state import initial_state
from tests.conftest import FakeAnswerBackend


def stmt(*chunk_ids: str) -> DraftStatement:
    return DraftStatement(
        "Claim.", [ResolvedSource("C1", c, "q", "[a.pdf, p.2]") for c in chunk_ids]
    )


def use(isuse="useful"):
    return lambda schema, messages: UseDecision(isuse=isuse, reason="it answers the question")


def state_with(answer, verified, issup="fully_supported", calls=5):
    return {
        **initial_state("What is the notice period?", owner_id="u1", collection_id="c1"),
        "retrieval_query": "a rewritten query",
        "statements": [DraftStatement("UNVERIFIED CLAIM.", [])],
        "verified_statements": verified,
        "issup": issup,
        "answer": answer,
        "llm_calls": calls,
    }


@pytest.mark.parametrize(
    ("issup", "chunks", "label"),
    [
        ("fully_supported", [("k1",), ("k2",)], "high"),
        ("fully_supported", [("k1", "k2")], "high"),  # two chunks in one statement
        ("fully_supported", [("k1",), ("k1",)], "medium"),  # the same chunk twice
        ("fully_supported", [("k1",)], "medium"),
        ("partially_supported", [("k1",), ("k2",)], None),  # 4.7 decides (D-058)
        ("no_support", [], None),
    ],
)
def test_confidence_comes_only_from_verification(issup, chunks, label) -> None:  # D-050
    assert confidence_for(issup, [stmt(*c) for c in chunks]) == label


def test_is_use_sees_only_the_verified_answer_and_the_users_question(answer_llm) -> None:
    llm, backend = answer_llm(FakeAnswerBackend(respond=use()))
    is_use(state_with("Thirty days. [a.pdf, p.2]", [stmt("k1")]), llm=llm)
    human = backend.calls[0][1][-1][1]
    assert "Thirty days." in human and "UNVERIFIED" not in human
    assert "What is the notice period?" in human and "rewritten" not in human
    assert human == isuse_messages("What is the notice period?", "Thirty days. [a.pdf, p.2]")[-1][1]


def test_a_useful_answer_gets_confidence(answer_llm) -> None:
    llm, _ = answer_llm(FakeAnswerBackend(respond=use()))
    out = is_use(state_with("A. [a.pdf, p.2]", [stmt("k1"), stmt("k2")]), llm=llm)
    assert out["isuse"] == "useful" and out["confidence"] == "high"
    assert out["use_reason"] == "it answers the question" and out["llm_calls"] == 6
    assert out["trace"][0]["node"] == "is_use" and out["trace"][0]["decision"] == "useful"


def test_a_not_useful_answer_gets_no_confidence(answer_llm) -> None:  # 4.7 rewrites it
    llm, _ = answer_llm(FakeAnswerBackend(respond=use("not_useful")))
    out = is_use(state_with("A. [a.pdf, p.2]", [stmt("k1")]), llm=llm)
    assert out["isuse"] == "not_useful" and out.get("confidence") is None


def test_an_empty_answer_is_not_useful_without_a_call(answer_llm) -> None:
    llm, backend = answer_llm(FakeAnswerBackend(respond=use()))
    out = is_use(state_with(None, []), llm=llm)
    assert backend.calls == [] and out["isuse"] == "not_useful" and out["llm_calls"] == 5
    assert out.get("confidence") is None and out["trace"][0]["tokens"] == 0


def test_a_useful_answer_is_marked_verified(answer_llm) -> None:  # D-060 answer_kind
    llm, _ = answer_llm(FakeAnswerBackend(respond=use()))
    out = is_use(state_with("The notice period is thirty days.", [stmt("k1")]), llm=llm)
    assert out["answer_kind"] == "verified"
    llm, _ = answer_llm(FakeAnswerBackend(respond=use("not_useful")))
    out = is_use(state_with("Fees are waived.", [stmt("k1")]), llm=llm)  # not a cache hit
    assert out["isuse"] == "not_useful" and "answer_kind" not in out
