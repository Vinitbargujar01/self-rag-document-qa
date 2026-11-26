"""Phase 2 metrics (D-038): locator match (D-019), hit@k, MRR, refusal accuracy, citation
validity, percentiles, latency with unknown values left out, the pass rule per question
type (T02 included), and judge agreement."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from eval.metrics import (
    agreement,
    all_facts_covered,
    citation_validity,
    hit_at_k,
    latency_summary,
    locator_matches,
    percentile,
    question_passes,
    reciprocal_rank,
    refusal_scores,
    unanswerable_judge_conflicts,
    verdict_counts,
)
from eval.schema import Fact


def loc(file, *, section=("Doc",), page=None, lines=(None, None)):
    return SimpleNamespace(
        file_name=file,
        section_path=tuple(section),
        page=page,
        line_start=lines[0],
        line_end=lines[1],
    )


def fact(file, **where) -> Fact:
    return Fact(id=f"F-{file}", file=file, evidence="some evidence text", **where)


PDF = fact("r.pdf", page=3)
DOCX = fact("m.docx", section="M > Errors > E1")
MD = fact("n.md", section="N > Winter")
TXT = fact("l.txt", lines=(12, 13))


@pytest.mark.parametrize(
    ("chunk", "f", "expected"),
    [
        (loc("r.pdf", page=3), PDF, True),
        (loc("r.pdf", page=4), PDF, False),
        (loc("x.pdf", page=3), PDF, False),
        (loc("m.docx", section=("M", "Errors", "E1")), DOCX, True),
        (loc("m.docx", section=("M", "Errors")), DOCX, False),
        (loc("n.md", section=("N", "Winter"), lines=(1, 9)), MD, True),
        (loc("l.txt", lines=(10, 14)), TXT, True),
        (loc("l.txt", lines=(13, 16)), TXT, True),  # overlap is enough
        (loc("l.txt", lines=(14, 16)), TXT, False),
    ],
)
def test_locator_matches_per_format(chunk, f, expected) -> None:
    assert locator_matches(chunk, f) is expected


def test_hit_at_k_and_reciprocal_rank() -> None:
    ranked = [loc("r.pdf", page=1), loc("r.pdf", page=3), loc("r.pdf", page=9)]
    assert not hit_at_k(ranked, [PDF], 1)
    assert hit_at_k(ranked, [PDF], 3)
    assert reciprocal_rank(ranked, [PDF]) == 0.5
    assert reciprocal_rank(ranked[:1], [PDF]) == 0.0


def test_all_facts_covered_needs_every_fact() -> None:
    ranked = [loc("r.pdf", page=3), loc("l.txt", lines=(1, 2))]
    assert not all_facts_covered(ranked, [PDF, TXT], 2)
    assert all_facts_covered(ranked + [loc("l.txt", lines=(12, 12))], [PDF, TXT], 3)


def test_refusal_scores() -> None:
    rows = [(True, True), (True, False), (False, False), (False, True), (False, False)]
    assert refusal_scores(rows) == {
        "refused_correctly": 1,
        "should_refuse": 2,
        "false_refusals": 1,
        "should_answer": 3,
    }


def test_citation_validity() -> None:
    c = lambda i, q: SimpleNamespace(in_context=i, quote_found=q)  # noqa: E731
    assert citation_validity([c(True, True), c(True, False), c(False, False)]) == pytest.approx(
        1 / 3
    )
    assert citation_validity([]) is None


def test_percentile_is_linear() -> None:
    assert percentile([100, 200, 300, 400], 50) == 250.0
    assert percentile([100, 200, 300, 400], 95) == pytest.approx(385.0)
    assert percentile([7], 95) == 7
    assert percentile([], 50) is None


def test_agreement_reports_rate_and_sample_size() -> None:
    pairs = [("correct", "correct"), ("partial", "incorrect"), ("incorrect", "incorrect")]
    rate, n = agreement(pairs)
    assert n == 3 and rate == pytest.approx(2 / 3)


def test_latency_summary_leaves_out_unknown_values_and_counts_them() -> None:
    summary = latency_summary([100, None, 200, 300, 400, None])
    assert summary == {"p50": 250.0, "p95": pytest.approx(385.0), "used": 4, "left_out": 2}
    assert latency_summary([None]) == {"p50": None, "p95": None, "used": 0, "left_out": 1}


# --------------------------------------------------------------- pass rule (D-038)
# Owner-approved 2026-11-26. unanswerable: not_found decides. trap: verdict "correct" AND
# premise_rejected true ("partial" never passes; partials are counted separately).
# not_found never decides a trap; it only feeds refusal accuracy. Every other type: verdict
# "correct".


@pytest.mark.parametrize(
    ("not_found", "verdict", "premise_rejected", "passes"),
    [
        (True, "correct", True, True),  # says E-99 isn't listed and flags not_found
        (False, "correct", True, True),  # rejects the premise in text, flag not set
        (True, "partial", True, False),  # premise rejected, but only a partial answer
        (True, "incorrect", False, False),  # flags not_found but never rejects the premise
        (False, "incorrect", False, False),  # invents a meaning for the code
        (True, "correct", None, False),  # the judge must decide the premise
        (True, "correct", False, False),  # a correct verdict alone is not enough
    ],
)
def test_t02_trap_that_should_refuse(not_found, verdict, premise_rejected, passes) -> None:
    """T02 (trap, should_refuse True): verdict and premise decide the pass; not_found is
    scored separately, as refusal accuracy."""
    assert question_passes("trap", not_found, verdict, premise_rejected) is passes


def test_t02_missed_flag_still_counts_as_a_missed_refusal() -> None:
    assert question_passes("trap", False, "correct", True) is True
    assert refusal_scores([(True, False)])["refused_correctly"] == 0


def test_pass_rule_for_the_other_types() -> None:
    assert question_passes("unanswerable", True, None, None) is True
    assert question_passes("unanswerable", True, "incorrect", None) is True  # flag decides
    assert question_passes("unanswerable", False, "correct", None) is False
    assert question_passes("trap", False, "partial", True) is False
    assert question_passes("answerable", False, "correct", None) is True
    assert question_passes("comparison", False, "partial", None) is False
    assert question_passes("overview", False, None, None) is None  # not judged yet


def test_verdict_counts_report_partials_per_type() -> None:
    rows = [
        {"type": "trap", "verdict": "partial"},
        {"type": "trap", "verdict": "partial"},
        {"type": "trap", "verdict": "correct"},
        {"type": "answerable", "verdict": "incorrect"},
        {"type": "answerable", "verdict": None},  # not judged
    ]
    assert verdict_counts(rows) == {
        "trap": {"correct": 1, "partial": 2, "incorrect": 0, "unjudged": 0},
        "answerable": {"correct": 0, "partial": 0, "incorrect": 1, "unjudged": 1},
    }


def test_unanswerable_judge_conflicts_are_reported() -> None:
    """Judge says incorrect while not_found is true: the flag still decides the pass, but
    the disagreement is listed for the owner."""
    rows = [
        {"id": "U1", "type": "unanswerable", "not_found": True, "verdict": "incorrect"},
        {"id": "U2", "type": "unanswerable", "not_found": True, "verdict": "correct"},
        {"id": "U3", "type": "unanswerable", "not_found": False, "verdict": "incorrect"},
        {"id": "T1", "type": "trap", "not_found": True, "verdict": "incorrect"},
        {"id": "U4", "type": "unanswerable", "not_found": True, "verdict": None},
    ]
    assert unanswerable_judge_conflicts(rows) == ["U1"]
