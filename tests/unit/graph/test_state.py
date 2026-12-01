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
    "answer_kind",
}  # fmt: skip  (4.7, 4.8: global)
D064_FIELDS = {"standalone_question"}  # Phase 5: the condensed question (global)
D075_FIELDS = {"deadline_at", "time_limit_s"}  # Phase 8: the question's time limit (global)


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
