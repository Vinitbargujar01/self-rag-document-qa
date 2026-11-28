"""Stage 4.7: rewrite_question (D-060). The rewriter sees only the user's question, the
queries already tried and a trigger computed in code; never an answer (rule 9). Mocked LLM
only: nothing is ever sent."""

from __future__ import annotations

from app.graph.nodes import (
    DraftStatement,
    RewriteDecision,
    protected_tokens,
    rewrite_messages,
    rewrite_question,
    rewrite_trigger,
)
from app.graph.state import PER_PASS_FIELDS, initial_state
from tests.conftest import FakeAnswerBackend

QUESTION = "Since Maria Lindqvist became CEO, how has PX-114 changed?"


def decide(query: str, reason: str = "other words"):
    return lambda schema, messages: RewriteDecision(retrieval_query=query, reason=reason)


def state_with(**extra):
    base = initial_state(QUESTION, owner_id="u1", collection_id="c1")
    return {**base, "llm_calls": 3, **extra}


def test_rewriter_never_sees_answer(answer_llm) -> None:  # rule 9
    llm, backend = answer_llm(
        FakeAnswerBackend(respond=decide("PX-114 changes Maria Lindqvist CEO"))
    )
    state = state_with(
        queries_tried=[QUESTION, "an earlier query"],
        answer="MARKER-ANSWER",
        statements=[DraftStatement("MARKER-STATEMENT.", [])],
        verified_statements=[DraftStatement("MARKER-VERIFIED.", [])],
        use_reason="MARKER-USE",
        unsupported_claims=["MARKER-CLAIM"],
        not_covered=["MARKER-NOT-COVERED"],
        relevant_docs=[],
    )
    rewrite_question(state, llm=llm)
    sent = "\n".join(text for _, text in backend.calls[0][1])
    assert "MARKER" not in sent
    assert QUESTION in sent and "an earlier query" in sent and "zero_relevant" in sent


def test_trigger_order() -> None:
    assert rewrite_trigger({"relevant_docs": [], "issup": "no_support"}) == "zero_relevant"
    assert rewrite_trigger({"relevant_docs": ["c"], "issup": "no_support"}) == "no_support"
    assert rewrite_trigger({"relevant_docs": ["c"], "issup": "fully_supported",
                            "isuse": "not_useful"}) == "not_useful"  # fmt: skip


def test_protected_tokens() -> None:
    tokens = protected_tokens(QUESTION)
    assert {"Maria", "Lindqvist", "CEO", "PX-114"} <= set(tokens)
    assert "Since" not in tokens and "how" not in tokens
    assert "2025" in protected_tokens("What changed in 2025? Revenue grew 4.5 percent.")
    assert "Revenue" not in protected_tokens("What changed in 2025? Revenue grew.")


def test_missing_tokens_appended_and_traced(answer_llm) -> None:
    llm, _ = answer_llm(FakeAnswerBackend(respond=decide("headcount change since the new CEO")))
    out = rewrite_question(state_with(relevant_docs=[]), llm=llm)
    query = out["retrieval_query"]
    assert query.startswith("headcount change since the new CEO")
    for token in ("Maria", "Lindqvist", "PX-114"):
        assert token in query
    assert "Maria" in out["trace"][0]["reason"] and "PX-114" in out["trace"][0]["reason"]


def test_rewrite_update(answer_llm) -> None:
    query = "Maria Lindqvist CEO PX-114 history"
    llm, _ = answer_llm(FakeAnswerBackend(respond=decide(query)))
    state = state_with(relevant_docs=[], rewrite_tries=1, queries_tried=[QUESTION, "q2"])
    out = rewrite_question(state, llm=llm)
    assert set(PER_PASS_FIELDS) <= set(out)  # every per-pass field is cleared (rule 9)
    assert out["docs"] == [] and out["answer"] is None
    assert out["retrieval_query"] == query
    assert out["rewrite_tries"] == 2
    assert out["queries_tried"] == [QUESTION, "q2", query]
    assert out["llm_calls"] == 4
    assert out["trace"][0]["node"] == "rewrite_question"
    assert state["queries_tried"] == [QUESTION, "q2"]  # input not mutated


def test_the_messages_hold_only_question_queries_and_trigger() -> None:
    msgs = rewrite_messages(QUESTION, [QUESTION, "q2"], "no_support")
    assert [role for role, _ in msgs] == ["system", "human"]
    assert "q2" in msgs[1][1] and "no_support" in msgs[1][1]


def test_a_hyphen_before_a_token_still_keeps_it() -> None:  # RW04 scorer bug (D-060)
    from app.graph.nodes import missing_tokens

    q = "What warranty does the Halcyon-7 have for units sold after 1 July 2025?"
    assert missing_tokens(q, "Halcyon-7 post-July 1 2025 guarantee period") == []
    assert missing_tokens("What does error code E-21 mean?", "error code E21 meaning") == ["E-21"]
    assert missing_tokens("Is PX-114 listed?", "PX-1145 list") == ["PX-114"]
