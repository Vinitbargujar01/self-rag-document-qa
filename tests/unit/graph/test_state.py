"""Stage 4.1: graph state (D-009, D-010, D-051); rule 1 (question vs retrieval_query) and
the optional-fields half of rule 14."""

from __future__ import annotations

from typing import get_type_hints

from app.graph.state import (
    GLOBAL_FIELDS,
    PER_PASS_FIELDS,
    GraphState,
    initial_state,
    reset_pass,
)

SPEC_FIELDS = {
    "question", "retrieval_query", "collection_id", "owner_id", "intent", "docs",
    "relevant_docs", "statements", "answer", "issup", "unsupported_claims", "isuse",
    "use_reason", "rewrite_tries", "revise_tries", "llm_calls", "trace",
}  # fmt: skip
D009_FIELDS = {
    "doc_ids", "verified_statements", "rerank_scores", "confidence", "citations",
    "chat_history", "comparison_targets",
}  # fmt: skip
D056_FIELDS = {"not_covered", "pass_verified"}  # per pass: 4.3 not_covered; D-062 pass_verified
D060_FIELDS = {
    "queries_tried",
    "verified_outcome",
    "verified_not_covered",
    "sub_questions",
    "summaries_missing",  # D-082
    "answer_kind",
}  # fmt: skip  (4.7, 4.8: global)
D064_FIELDS = {"standalone_question"}  # Phase 5: the condensed question (global)
D075_FIELDS = {"deadline_at", "time_limit_s", "max_llm_retries"}  # Phase 8: limits (global)


def test_state_has_the_spec_fields_and_the_d009_extras() -> None:
    assert (
        set(get_type_hints(GraphState))
        == SPEC_FIELDS | D009_FIELDS | D056_FIELDS | D060_FIELDS | D064_FIELDS | D075_FIELDS
    )


def test_every_state_field_is_optional() -> None:  # rule 14: state fields are optional
    assert GraphState.__total__ is False
    assert GraphState.__required_keys__ == frozenset()


def test_every_field_is_either_per_pass_or_global() -> None:
    assert not set(PER_PASS_FIELDS) & set(GLOBAL_FIELDS)
    assert (
        set(PER_PASS_FIELDS) | set(GLOBAL_FIELDS)
        == SPEC_FIELDS | D009_FIELDS | D056_FIELDS | D060_FIELDS | D064_FIELDS | D075_FIELDS
    )


def test_per_pass_fields_are_d010s_plus_not_covered() -> None:  # D-010, D-056
    assert set(PER_PASS_FIELDS) == {
        "docs", "relevant_docs", "statements", "answer", "issup", "unsupported_claims",
        "isuse", "use_reason", "rerank_scores", "not_covered", "pass_verified",
    }  # fmt: skip


def test_the_first_search_query_is_the_users_question() -> None:  # rule 1
    s = initial_state("What is the notice period?", owner_id="u1", collection_id="c1")
    assert s["question"] == s["retrieval_query"] == "What is the notice period?"
    assert (s["owner_id"], s["collection_id"]) == ("u1", "c1")
    assert (s["rewrite_tries"], s["revise_tries"], s["llm_calls"]) == (0, 0, 0)
    assert s["trace"] == [] and s["doc_ids"] is None and s["chat_history"] == []


def test_initial_state_keeps_the_selected_documents_and_history() -> None:
    s = initial_state(
        "And the second one?",
        owner_id="u1",
        collection_id="c1",
        doc_ids=["d2"],
        chat_history=[("user", "Name the two files.")],
    )
    assert s["doc_ids"] == ["d2"] and s["chat_history"] == [("user", "Name the two files.")]
    assert s["retrieval_query"] == "And the second one?"  # never the history (rule 1)


def test_reset_pass_clears_only_per_pass_fields() -> None:
    update = reset_pass()
    assert set(update) == set(PER_PASS_FIELDS)
    assert all(v in ([], None) for v in update.values())


def test_initial_state_fields_are_all_declared() -> None:
    s = initial_state("q?", owner_id="u1", collection_id="c1")
    assert set(s) <= set(get_type_hints(GraphState))


def test_new_fields_are_global() -> None:  # D-060: they live for the whole question
    assert not D060_FIELDS & set(PER_PASS_FIELDS)
    assert set(GLOBAL_FIELDS) >= D060_FIELDS
    assert not D060_FIELDS & set(reset_pass())


def test_initial_state_records_the_first_query() -> None:  # D-007: what was searched
    s = initial_state("How long?", owner_id="o", collection_id="c")
    assert s["queries_tried"] == ["How long?"]


def test_initial_state_has_no_deadline_unless_one_is_given() -> None:
    plain = initial_state("q", owner_id="u1", collection_id="c1")
    assert "deadline_at" not in plain and "time_limit_s" not in plain  # absent = no limit
    timed = initial_state("q", owner_id="u1", collection_id="c1", deadline_at=1180.0,
                          time_limit_s=180.0)  # fmt: skip
    assert (timed["deadline_at"], timed["time_limit_s"]) == (1180.0, 180.0)


# ------------------------------------------- Phase 8 follow-up Task 2 (D-076): the call policy


def test_initial_state_has_no_retry_override_unless_given() -> None:
    assert "max_llm_retries" not in initial_state("q", owner_id="u1", collection_id="c1")
    got = initial_state("q", owner_id="u1", collection_id="c1", max_llm_retries=0)
    assert got["max_llm_retries"] == 0


def test_policy_from_state_is_none_without_a_deadline_or_override() -> None:
    from app.graph.state import policy_from_state

    state = initial_state("q", owner_id="u1", collection_id="c1")
    assert policy_from_state(state, lambda: 1000.0) is None  # evaluation runners


def test_policy_from_state_follows_the_clock_and_carries_the_retries() -> None:
    from app.graph.state import policy_from_state

    now = [1000.0]
    state = initial_state("q", owner_id="u1", collection_id="c1", deadline_at=1180.0,
                          time_limit_s=180.0, max_llm_retries=0)  # fmt: skip
    policy = policy_from_state(state, lambda: now[0])
    assert policy.max_retries == 0 and policy.remaining_s() == 180.0
    now[0] = 1170.0
    assert policy.remaining_s() == 10.0
    only_retries = initial_state("q", owner_id="u1", collection_id="c1", max_llm_retries=2)
    p2 = policy_from_state(only_retries, lambda: 5.0)
    assert p2.max_retries == 2 and p2.remaining_s is None
