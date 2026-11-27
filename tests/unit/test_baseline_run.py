"""Phase 2 runner safety (D-039, D-043): a required request cap that counts failed attempts
but not cache hits, retries 0, a 503 skips its question and the run goes on (any other error,
2 failures in a row or 5 in one run end it), a failure total across reruns (stop for the
Pacific day above 25), the summary guard, resume from the results file first and the
cache second, latency stored per answer (null when unknown), and a dry run that reports
what it would send. The judge never sees the documents (D-038)."""

from __future__ import annotations

import json

import pytest

from app.config import get_settings
from app.ingestion.embed import FakeEmbedder
from app.retrieval.naive import ChunkRecord, NaiveRetriever
from app.storage.vectors import InMemoryVectorStore
from eval.baseline_run import FailureLedger, format_plan, run_generate, run_judge
from eval.schema import GoldenQuestion, Rubric, RubricPoint, Turn
from tests.conftest import FakeAnswerBackend

CHUNK_TEXT = "The pump stops when the inlet pressure falls below two bar."
CHUNK = ChunkRecord(
    chunk_id="k1",
    owner_id="local",
    collection_id="c1",
    document_id="d1",
    file_name="m.pdf",
    chunk_index=0,
    text=CHUNK_TEXT,
    embed_text=CHUNK_TEXT,
    section_path=("M",),
    page=2,
    line_start=None,
    line_end=None,
)
_STORE = InMemoryVectorStore()
_STORE.upsert(
    "c1",
    ["k1"],
    FakeEmbedder().embed_documents([CHUNK_TEXT]),
    [{"owner_id": "local", "collection_id": "c1", "document_id": "d1"}],
)
RETRIEVER = NaiveRetriever(_STORE, [CHUNK], FakeEmbedder())
ANSWERS = "baseline_answers.jsonl"
JUDGED = "baseline_judged.jsonl"


def q(qid: str, **extra) -> GoldenQuestion:
    data = {
        "id": qid,
        "type": "answerable",
        "question": f"Question {qid}?",
        "expected_answer": f"Expected {qid}.",
        "fact_ids": ["F1"],
        "should_refuse": False,
    }
    return GoldenQuestion(**{**data, **extra})


def qs(*ids: str) -> list[GoldenQuestion]:
    return [q(i) for i in ids]


def gen(llm, questions, results_dir, max_requests=10, **kw):
    return run_generate(
        questions,
        retriever=RETRIEVER,
        llm=llm,
        owner_id="local",
        collection_id="c1",
        results_dir=results_dir,
        max_requests=max_requests,
        **kw,
    )


def rows(path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


# ------------------------------------------------------------------ preconditions


def test_live_run_needs_a_cap(answer_llm, tmp_path) -> None:
    llm, backend = answer_llm()
    with pytest.raises(ValueError, match="max.requests"):
        gen(llm, qs("A"), tmp_path, max_requests=None)
    assert backend.calls == []


def test_live_run_refuses_retries_above_0(answer_llm, tmp_path) -> None:
    llm, backend = answer_llm(max_llm_retries=3)
    with pytest.raises(ValueError, match="retries"):
        gen(llm, qs("A"), tmp_path)
    assert backend.calls == []


# ---------------------------------------------------------------------- dry run


def test_dry_run_counts_answered_cached_and_to_send(answer_llm, tmp_path) -> None:
    llm, _ = answer_llm()
    gen(llm, qs("A", "B"), tmp_path, max_requests=2)  # staged run: in the results file
    gen(llm, qs("C"), tmp_path / "elsewhere", max_requests=1)  # only in the cache
    llm, backend = answer_llm()
    report = gen(llm, qs("A", "B", "C", "D", "E"), tmp_path, max_requests=None, dry_run=True)
    assert report.already_done == ["A", "B"]
    assert report.cached == 1 and report.would_send == 2 and report.sent == 0
    assert backend.calls == [] and llm.requests_sent == 0


def test_dry_run_plan_prints_the_three_numbers(answer_llm, tmp_path) -> None:
    """Before the full run the owner expects: 5 already answered, 78 to send (83 - 5)."""
    llm, _ = answer_llm()
    staged = [f"S{i}" for i in range(5)]
    gen(llm, qs(*staged), tmp_path, max_requests=5)
    llm, _ = answer_llm()
    everything = qs(*staged, *[f"N{i}" for i in range(78)])
    report = gen(llm, everything, tmp_path, max_requests=None, dry_run=True)
    text = format_plan(report)
    assert "already answered: 5" in text
    assert "cached: 0" in text
    assert "to send: 78" in text


# ---------------------------------------------------------------------- the cap


def test_cap_stops_before_sending(answer_llm, tmp_path) -> None:
    llm, backend = answer_llm()
    report = gen(llm, qs("A", "B", "C"), tmp_path, max_requests=2)
    assert len(backend.calls) == 2 and report.sent == 2
    assert report.stopped == "cap" and report.done == ["A", "B"]
    assert [r["id"] for r in rows(tmp_path / ANSWERS)] == ["A", "B"]


def test_cache_hits_do_not_count_toward_the_cap(answer_llm, tmp_path) -> None:
    llm, _ = answer_llm()
    gen(llm, qs("A", "C"), tmp_path / "warm", max_requests=2)
    llm, backend = answer_llm()
    report = gen(llm, qs("A", "B", "C", "D"), tmp_path, max_requests=1)
    assert report.done == ["A", "B", "C"] and report.stopped == "cap"
    assert report.sent == 1 and report.cached == 2 and len(backend.calls) == 1


# ------------------------------------------------------------------- failures


def test_a_503_is_recorded_skipped_and_the_run_continues(answer_llm, fake_clock, tmp_path):
    """D-043: a 503 skips that question (never re-sent in the same run), waits for the
    circuit to close, and the run goes on to the next question."""
    llm, backend = answer_llm(
        FakeAnswerBackend(fail_calls={2}, clock=fake_clock), circuit_cooldown_seconds=60
    )
    report = gen(llm, qs("A", "B", "C"), tmp_path, max_requests=5)
    assert len(backend.calls) == 3 and report.sent == 3
    assert report.stopped is None and report.done == ["A", "C"] and report.failed == ["B"]
    assert "503" in report.error and "high demand" in report.error  # Google's text (D-035)
    assert 60 in fake_clock.slept  # waited for the circuit, so C was not blocked
    assert [r["id"] for r in rows(tmp_path / ANSWERS)] == ["A", "C"]
    assert [r["id"] for r in rows(tmp_path / "baseline_failures.jsonl")] == ["B"]
    assert llm.usage.requests_today(llm.model_for("generator")) == 3


def test_any_error_other_than_503_ends_the_run(answer_llm, fake_clock, tmp_path) -> None:
    llm, backend = answer_llm(FakeAnswerBackend(fail_calls={2}, clock=fake_clock, fail_code=429))
    report = gen(llm, qs("A", "B", "C"), tmp_path, max_requests=5)
    assert len(backend.calls) == 2 and report.sent == 2
    assert report.stopped == "failure" and report.done == ["A"] and report.failed == ["B"]
    assert "429" in report.error


def test_two_503s_in_a_row_end_the_run(answer_llm, fake_clock, tmp_path) -> None:
    assert get_settings().baseline_max_consecutive_failures == 2
    llm, backend = answer_llm(FakeAnswerBackend(fail_calls={2, 3}, clock=fake_clock))
    report = gen(llm, qs("A", "B", "C", "D"), tmp_path, max_requests=10)
    assert len(backend.calls) == 3 and report.stopped == "failures_in_a_row"
    assert report.done == ["A"] and report.failed == ["B", "C"]


def test_five_503s_in_one_run_end_the_run(answer_llm, fake_clock, tmp_path) -> None:
    assert get_settings().baseline_max_failures_per_run == 5
    llm, backend = answer_llm(FakeAnswerBackend(fail_calls={1, 3, 5, 7, 9}, clock=fake_clock))
    report = gen(llm, qs(*"ABCDEFGHIJ"), tmp_path, max_requests=20)
    assert len(backend.calls) == 9 and report.stopped == "failures_per_run"
    assert report.failed == ["A", "C", "E", "G", "I"] and report.done == ["B", "D", "F", "H"]


def test_failed_attempts_count_toward_the_cap(answer_llm, fake_clock, tmp_path) -> None:
    llm, backend = answer_llm(FakeAnswerBackend(fail_calls={1}, clock=fake_clock))
    report = gen(llm, qs("A", "B"), tmp_path, max_requests=1)
    assert report.sent == 1 and report.stopped == "cap" and len(backend.calls) == 1
    assert report.failed == ["A"]


def test_failures_are_totalled_across_reruns(answer_llm, fake_clock, tmp_path) -> None:
    for _ in range(2):
        llm, _ = answer_llm(FakeAnswerBackend(fail_calls={1}, clock=fake_clock))
        gen(llm, qs("A"), tmp_path, max_requests=1)
    assert FailureLedger(tmp_path).total_today() == 2


@pytest.mark.parametrize(("failures", "runs"), [(25, True), (26, False)])
def test_runner_stops_for_the_day_above_25_failures(answer_llm, tmp_path, failures, runs):
    assert get_settings().baseline_max_failures_per_day == 25  # D-043 (was 10)
    ledger = FailureLedger(tmp_path)
    for i in range(failures):
        ledger.record("generate", f"X{i}", "HTTP 503 UNAVAILABLE: high demand")
    llm, backend = answer_llm()
    report = gen(llm, qs("A"), tmp_path, max_requests=1)
    if runs:
        assert report.done == ["A"] and len(backend.calls) == 1
    else:
        assert report.stopped == "failure_limit" and report.sent == 0 and backend.calls == []


# --------------------------------------------------------------- resume and latency


def test_rerun_skips_questions_already_in_the_results_file(answer_llm, fake_clock, tmp_path):
    llm, _ = answer_llm(FakeAnswerBackend(clock=fake_clock, step_seconds=1.234))
    gen(llm, qs("A"), tmp_path)
    llm, backend = answer_llm()
    report = gen(llm, qs("A"), tmp_path)
    assert report.already_done == ["A"] and report.sent == 0 and report.cached == 0
    assert backend.calls == []
    (row,) = rows(tmp_path / ANSWERS)  # still exactly one row, latency kept
    assert row["latency_ms"] == pytest.approx(1234, abs=1) and row["cached"] is False


def test_rerun_sends_only_the_missing_questions(answer_llm, fake_clock, tmp_path) -> None:
    llm, _ = answer_llm(FakeAnswerBackend(fail_calls={2}, clock=fake_clock))
    gen(llm, qs("A", "B", "C"), tmp_path, max_requests=5)
    llm, backend = answer_llm()  # a new process: fresh breaker, same cache
    report = gen(llm, qs("A", "B", "C"), tmp_path, max_requests=5)
    assert report.already_done == ["A", "C"] and report.done == ["B"]  # B was skipped (503)
    assert report.sent == 1 and len(backend.calls) == 1
    assert sorted(r["id"] for r in rows(tmp_path / ANSWERS)) == ["A", "B", "C"]


def test_cache_hit_without_a_results_row_has_null_latency(answer_llm, fake_clock, tmp_path):
    llm, _ = answer_llm(FakeAnswerBackend(clock=fake_clock, step_seconds=1.234))
    gen(llm, qs("A"), tmp_path / "live")
    llm, _ = answer_llm()
    gen(llm, qs("A"), tmp_path / "fresh")  # results file gone: only the cache knows A
    (row,) = rows(tmp_path / "fresh" / ANSWERS)
    assert row["cached"] is True and row["latency_ms"] is None


# ------------------------------------------------------------- guard and results


def test_summary_guard_stops_the_run(answer_llm, tmp_path) -> None:
    snapshots = iter([{"d1": "pending"}] * 2 + [{"d1": "done"}] * 10)
    llm, backend = answer_llm()
    report = gen(llm, qs("A", "B", "C"), tmp_path, summary_snapshot=lambda: next(snapshots))
    assert report.stopped == "summary_changed"
    assert "C" not in report.done and len(backend.calls) < 3


def test_answer_rows_hold_what_the_metrics_need(answer_llm, tmp_path) -> None:
    history = [Turn(role="user", content="First?"), Turn(role="assistant", content="Yes.")]
    llm, _ = answer_llm()
    gen(llm, [q("F", type="follow_up", history=history)], tmp_path)
    (row,) = rows(tmp_path / ANSWERS)
    assert row["retrieval_query"] == "Question F?"
    assert row["chunk_ids"] == ["k1"] and row["locators"] == ["[m.pdf, p.2]"]
    keys = ("id", "type", "scores", "answer", "not_found", "citations", "cached")
    keys += ("latency_ms", "input_tokens", "output_tokens", "prompt_version")
    for key in keys:
        assert key in row, key


# ------------------------------------------------------------------------ judge


def test_judge_sees_the_reference_and_answer_but_not_the_documents(answer_llm, tmp_path):
    llm, _ = answer_llm()
    gen(llm, qs("A"), tmp_path)
    llm, backend = answer_llm()
    report = run_judge(qs("A"), llm=llm, results_dir=tmp_path, max_requests=1)
    assert report.done == ["A"]
    name, messages = backend.calls[0]
    text = "\n".join(t for _, t in messages)
    assert name == "JudgeVerdict"
    assert "Expected A." in text and "stub answer" in text
    assert CHUNK_TEXT not in text
    (row,) = rows(tmp_path / JUDGED)
    assert row["verdict"] == "correct" and row["self_judged"] is True


def test_judge_gets_rubric_and_expected_behavior(answer_llm, tmp_path) -> None:
    rubric = Rubric(items=[RubricPoint(points=2, criterion="Names both values")], pass_min=2)
    question = q("R", expected_behavior="State both values, pick neither.", rubric=rubric)
    llm, _ = answer_llm()
    gen(llm, [question], tmp_path)
    llm, backend = answer_llm()
    run_judge([question], llm=llm, results_dir=tmp_path, max_requests=1)
    text = "\n".join(t for _, t in backend.calls[0][1])
    assert "State both values, pick neither." in text and "Names both values" in text


def test_judge_skips_questions_without_an_answer(answer_llm, tmp_path) -> None:
    llm, backend = answer_llm()
    report = run_judge(qs("B"), llm=llm, results_dir=tmp_path, max_requests=1)
    assert backend.calls == [] and report.done == [] and report.skipped == ["B"]


def test_judge_rerun_skips_questions_already_judged(answer_llm, tmp_path) -> None:
    llm, _ = answer_llm()
    gen(llm, qs("A"), tmp_path)
    run_judge(qs("A"), llm=llm, results_dir=tmp_path, max_requests=1)
    llm, backend = answer_llm()
    report = run_judge(qs("A"), llm=llm, results_dir=tmp_path, max_requests=1)
    assert report.already_done == ["A"] and backend.calls == []
    assert len(rows(tmp_path / JUDGED)) == 1


def test_judge_records_a_verdict_for_unanswerable_questions(answer_llm, tmp_path) -> None:
    question = q("U", type="unanswerable", fact_ids=[], should_refuse=True)
    llm, _ = answer_llm()
    gen(llm, [question], tmp_path)
    llm, backend = answer_llm()
    report = run_judge([question], llm=llm, results_dir=tmp_path, max_requests=1)
    assert report.done == ["U"] and len(backend.calls) == 1
    (row,) = rows(tmp_path / JUDGED)
    assert row["type"] == "unanswerable" and row["verdict"] == "correct"
    assert row["not_found"] is False  # copied from the answer row, for the conflict report
