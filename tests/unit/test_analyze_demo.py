"""Stage 4.1 runner (eval/analyze_demo.py): dry run (D-042), request cap, stop rules (D-043),
resume, and the reports. Mocked LLM only: nothing is ever sent."""

from __future__ import annotations

import json

import pytest

from app.config import Settings
from app.graph.build import GraphDeps, build_graph
from eval.analyze_demo import (
    CASES_PATH,
    STAGE_MAX_REQUESTS,
    case_scores,
    demo_questions,
    demo_scores,
    expected_intent,
    format_cases_table,
    load_cases,
    run_cases,
    run_demo,
)
from eval.holdout import HOLDOUT_PATH
from eval.schema import load_golden
from tests.conftest import FakeAnswerBackend
from tests.unit.graph.test_graph import DocList, FixedRetriever

CASES = load_cases(CASES_PATH)
GOLDEN = load_golden(Settings().golden_path)
DEMO = demo_questions(GOLDEN)


def always(intent: str):
    return lambda schema, messages: schema(intent=intent, reason="stub")


def by_case(schema, messages):
    """Right for every case except AQ16 (says chat)."""
    q = messages[-1][1].removeprefix("User message: ")
    case = next((c for c in CASES if c.question == q), None)
    if case is None:
        return schema(intent="lookup", reason="demo")
    return schema(intent="chat" if case.id == "AQ16" else case.expected_intent, reason="stub")


def cases(llm, tmp_path, **kw):
    return run_cases(CASES, llm=llm, results_dir=tmp_path, **kw)


def demo(llm, tmp_path, **kw):
    deps = GraphDeps(llm=llm, retriever=FixedRetriever(["c1", "c2"]), list_documents=DocList(), k=5)
    app = build_graph(deps, last_node="retrieve")  # the 4.1 graph
    return run_demo(DEMO, graph=app, llm=llm, owner_id="u1", collection_id="c1",
                    results_dir=tmp_path, **kw)  # fmt: skip


def rows(path) -> list[dict]:
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


# --------------------------------------------------------------------------- selection


def test_demo_is_the_12_demo_ids_from_the_holdout_file_in_order() -> None:
    stored = json.loads(HOLDOUT_PATH.read_text("utf-8"))
    ids = [i for t in stored["demo"].values() for i in t]
    held = {i for t in stored["holdout"].values() for i in t}
    assert [q.id for q in DEMO] == ids and len(DEMO) == 12 and not held & set(ids)


def test_expected_intent_by_golden_type() -> None:
    assert expected_intent("overview") == "overview"
    assert expected_intent("comparison") == "comparison"
    for t in ("answerable", "unanswerable", "trap", "follow_up"):
        assert expected_intent(t) == "lookup"


# ---------------------------------------------------------------------------- dry run


def test_dry_run_plans_28_plus_12_requests_and_sends_nothing(answer_llm, tmp_path) -> None:
    llm, backend = answer_llm(FakeAnswerBackend(respond=by_case))
    c, d = cases(llm, tmp_path, max_requests=None, dry_run=True), demo(llm, tmp_path,
                                                                     max_requests=None,
                                                                     dry_run=True)  # fmt: skip
    assert (c.would_send, d.would_send) == (28, 12)
    assert c.would_send + d.would_send == STAGE_MAX_REQUESTS == 40
    assert backend.calls == [] and llm.requests_sent == 0
    assert not list(tmp_path.glob("phase4_1_*.jsonl"))  # a dry run writes no results


def test_dry_run_counts_cached_calls_as_free(answer_llm, tmp_path) -> None:
    llm, _ = answer_llm(FakeAnswerBackend(respond=by_case))
    cases(llm, tmp_path, max_requests=3)
    (tmp_path / "phase4_1_cases.jsonl").unlink()  # answered rows gone, the cache stays
    plan = cases(llm, tmp_path, max_requests=None, dry_run=True)
    assert (plan.cached, plan.would_send) == (3, 25)


# ------------------------------------------------------------------------- live rules


def test_a_live_run_needs_a_cap_and_no_retries(answer_llm, tmp_path) -> None:
    llm, _ = answer_llm(FakeAnswerBackend(respond=by_case))
    with pytest.raises(ValueError, match="max-requests"):
        cases(llm, tmp_path, max_requests=None)
    llm1, _ = answer_llm(FakeAnswerBackend(respond=by_case), max_llm_retries=1)
    with pytest.raises(ValueError, match="RETRIES"):
        demo(llm1, tmp_path, max_requests=12)


def test_the_cap_stops_the_run(answer_llm, tmp_path) -> None:
    llm, backend = answer_llm(FakeAnswerBackend(respond=by_case))
    report = cases(llm, tmp_path, max_requests=5)
    assert (report.sent, len(report.done), report.stopped) == (5, 5, "cap")
    assert len(backend.calls) == 5


def test_a_503_skips_its_question_and_another_error_ends_the_run(answer_llm, tmp_path) -> None:
    llm, _ = answer_llm(FakeAnswerBackend(respond=by_case, fail_calls=(2,)))
    report = cases(llm, tmp_path, max_requests=28)
    assert report.failed == ["AQ02"] and report.stopped is None and len(report.done) == 27
    # same cache store: AQ01 is cached (free), so the first request sent is AQ02's, and a
    # 429 ends the run there
    llm2, _ = answer_llm(FakeAnswerBackend(respond=by_case, fail_calls=(1,), fail_code=429))
    stopped = cases(llm2, tmp_path / "other", max_requests=28)
    assert stopped.stopped == "failure" and "429" in stopped.error
    assert stopped.done == ["AQ01"] and stopped.failed == ["AQ02"] and stopped.sent == 1


def test_a_rerun_skips_rows_already_written(answer_llm, tmp_path) -> None:
    llm, backend = answer_llm(FakeAnswerBackend(respond=by_case))
    cases(llm, tmp_path, max_requests=4)
    again = cases(llm, tmp_path, max_requests=28)
    assert len(again.already_done) == 4 and len(again.done) == 24 and len(backend.calls) == 28


# ---------------------------------------------------------------------------- reports


def test_case_rows_and_accuracy(answer_llm, tmp_path) -> None:
    llm, _ = answer_llm(FakeAnswerBackend(respond=by_case))
    cases(llm, tmp_path, max_requests=28)
    out = rows(tmp_path / "phase4_1_cases.jsonl")
    assert len(out) == 28 and {"id", "question", "expected_intent", "intent", "correct",
                               "reason", "cached"} <= set(out[0])  # fmt: skip
    scores = case_scores(out)
    assert (scores["correct"], scores["n"]) == (27, 28)
    # the harmful error: a document question labelled chat skips retrieval (target 0)
    assert (scores["labelled_chat"], scores["labelled_chat_ids"]) == (1, ["AQ16"])
    assert scores["wrong"] == [("AQ16", "overview", "chat")]
    assert scores["by_intent"]["overview"] == (6, 7) and scores["by_intent"]["chat"] == (6, 6)


def test_demo_rows_keep_the_question_and_count_calls(answer_llm, tmp_path) -> None:  # rule 1
    llm, _ = answer_llm(FakeAnswerBackend(respond=always("lookup")))
    report = demo(llm, tmp_path, max_requests=12)
    assert len(report.done) == 12 and report.sent == 12
    out = rows(tmp_path / "phase4_1_demo.jsonl")
    assert all(r["question_unchanged"] for r in out)
    assert all(r["path"] == ["analyze_query", "retrieve"] and r["llm_calls"] == 1 for r in out)
    assert out[0]["chunk_ids"] == ["c1", "c2"] and out[0]["locators"][0].startswith("[a.pdf")
    scores = demo_scores(out)
    assert (scores["llm_calls_median"], scores["llm_calls_max"]) == (1, 1)
    assert scores["intent_correct"] == 8  # lookup is right for 8 of the 12 (not overview/comp.)


def test_cases_table_lists_question_and_expected_intent() -> None:
    table = format_cases_table(CASES)
    lines = table.splitlines()
    assert lines[0].startswith("| id | question | expected intent |") and len(lines) == 30
    assert "| AQ16 | What is this collection about overall? | overview |" in table


def test_labelled_chat_counts_only_document_questions_called_chat() -> None:
    out = [
        {"id": "A", "expected_intent": "lookup", "intent": "chat", "correct": False},
        {"id": "B", "expected_intent": "chat", "intent": "lookup", "correct": False},
        {"id": "C", "expected_intent": "comparison", "intent": "chat", "correct": False},
        {"id": "D", "expected_intent": "chat", "intent": "chat", "correct": True},
    ]
    scores = case_scores(out)
    assert (scores["labelled_chat"], scores["labelled_chat_ids"]) == (2, ["A", "C"])
    assert scores["labelled_chat_target"] == 0
