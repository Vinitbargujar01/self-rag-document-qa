"""Phase 2 scoring (D-038), 0 requests: joins the answer, judge and retrieval rows into one
table by question type, using the owner-approved pass rule."""

from __future__ import annotations

import pytest

from eval.baseline_run import format_scores, score_baseline


def cite(ok: bool = True) -> dict:
    return {"chunk_id": "k", "quote": "q", "in_context": True, "quote_found": ok}


def answer(qid, qtype, *, not_found=False, should_refuse=False, citations=(), latency=1000.0):
    return {
        "id": qid,
        "type": qtype,
        "not_found": not_found,
        "should_refuse": should_refuse,
        "citations": list(citations),
        "latency_ms": latency,
    }


def judged(qid, qtype, verdict, premise_rejected=None, not_found=False):
    return {
        "id": qid,
        "type": qtype,
        "verdict": verdict,
        "premise_rejected": premise_rejected,
        "not_found": not_found,
    }


def retrieved(qid, qtype, hit5, rr):
    return {"id": qid, "type": qtype, "hit_at_5": hit5, "reciprocal_rank": rr}


ANSWERS = [
    answer("A1", "answerable", citations=[cite(), cite(False)], latency=1000),
    answer("A2", "answerable", citations=[cite()], latency=3000),
    answer("U1", "unanswerable", not_found=True, should_refuse=True, latency=None),
    answer("U2", "unanswerable", should_refuse=True, citations=[cite()], latency=2000),
    answer("T1", "trap", should_refuse=True, citations=[cite()]),  # missed refusal
    answer("T2", "trap"),
]
JUDGED = [
    judged("A1", "answerable", "correct"),
    judged("A2", "answerable", "partial"),
    judged("U1", "unanswerable", "incorrect", not_found=True),  # conflict: flag decides
    judged("U2", "unanswerable", "correct"),
    judged("T1", "trap", "correct", premise_rejected=True),
    judged("T2", "trap", "correct", premise_rejected=False),
]
RETRIEVAL = [
    retrieved("A1", "answerable", True, 1.0),
    retrieved("A2", "answerable", False, 0.0),
    retrieved("T1", "trap", True, 0.5),
    retrieved("T2", "trap", True, 0.5),
]


@pytest.fixture
def scores() -> dict:
    return score_baseline(ANSWERS, JUDGED, RETRIEVAL)


def test_pass_rule_per_type(scores) -> None:
    by = scores["by_type"]
    assert by["answerable"]["passed"] == 1 and by["answerable"]["n"] == 2  # partial fails
    assert by["unanswerable"]["passed"] == 1  # not_found decides, judge ignored
    assert by["trap"]["passed"] == 1  # correct needs premise_rejected true
    assert scores["overall"]["passed"] == 3 and scores["overall"]["n"] == 6


def test_retrieval_is_averaged_over_questions_with_facts(scores) -> None:
    by = scores["by_type"]
    assert by["answerable"]["hit_at_5"] == pytest.approx(0.5)
    assert by["answerable"]["mrr"] == pytest.approx(0.5)
    assert by["unanswerable"]["hit_at_5"] is None  # no facts, not scored
    assert scores["overall"]["hit_at_5"] == pytest.approx(0.75)  # 3 of 4 with facts


def test_refusal_accuracy_and_citation_validity(scores) -> None:
    by = scores["by_type"]
    assert by["unanswerable"]["refusal_accuracy"] == pytest.approx(0.5)
    assert by["answerable"]["refusal_accuracy"] == pytest.approx(1.0)
    assert by["answerable"]["citation_validity"] == pytest.approx(2 / 3)  # pooled citations
    assert by["trap"]["citation_validity"] == pytest.approx(1.0)
    assert by["trap"]["citation_validity_n"] == 1
    assert scores["refusal"] == {
        "refused_correctly": 1,
        "should_refuse": 3,
        "false_refusals": 0,
        "should_answer": 3,
    }


def test_latency_leaves_unknown_out_and_counts_it(scores) -> None:
    lat = scores["latency"]
    assert lat["left_out"] == 1 and lat["used"] == 5
    assert lat["p50"] == pytest.approx(1000)


def test_lists_for_the_owner(scores) -> None:
    assert scores["unanswerable_judge_conflicts"] == ["U1"]
    assert scores["passed_but_missed_refusal"] == ["T1"]  # like T02 (D-038)
    assert scores["verdicts"]["answerable"]["partial"] == 1
    assert scores["missing"] == {"answers": [], "judged": []}


def test_missing_rows_are_reported_not_guessed() -> None:
    scores = score_baseline(ANSWERS, JUDGED[:-1], RETRIEVAL)
    assert scores["missing"]["judged"] == ["T2"]
    assert scores["by_type"]["trap"]["passed"] == 1 and scores["by_type"]["trap"]["judged"] == 1


def test_format_scores_prints_one_row_per_type(scores) -> None:
    text = format_scores(scores)
    for qtype in ("answerable", "unanswerable", "trap", "overall"):
        assert f"| {qtype} |" in text
    assert "p50" in text
