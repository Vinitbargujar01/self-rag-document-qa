"""Group 3 live work, tested offline (D-060): IsREL v2 cases, splitter cases, rewrite cases,
the gate, and the 12-question demo through the full graph. Mocked LLM only."""

from __future__ import annotations

import json
import sqlite3

import pytest

from app.graph.nodes import BatchRelevance, ComparisonSplit, RewriteDecision, TagDecision, Target
from app.prompts import ISREL_BATCH_SYSTEM_V2
from eval.baseline_run import RunReport
from eval.group3_demo import (
    DEMO_CAP,
    STAGE_MAX_FLASH,
    check_cap,
    gate,
    isrel_scores,
    load_rewrite_cases,
    load_split_cases,
    premise_cases,
    rewrite_ok,
    rewrite_scores,
    run_isrel_cases,
    run_rewrite_cases,
    run_sequence,
    run_split_cases,
    split_ok,
    split_scores,
)
from eval.isrel_demo import load_cases
from tests.conftest import FakeAnswerBackend
from tests.unit.graph.test_graph import rec


def test_the_stage_maximum_is_the_plan_s() -> None:  # D-060: 7 + 20 + 10 + 100
    assert (STAGE_MAX_FLASH, DEMO_CAP) == (137, 100)
    check_cap(137)
    for bad in (None, -1, 138):
        with pytest.raises(ValueError):
            check_cap(bad)


# ----------------------------------------------------------------------------- gate

GOOD = {
    "isrel": {"old_n": 25, "old_correct": 23, "false_positives": 1, "premise_n": 3,
              "premise_correct": 2},
    "split": {"n": 20, "correct": 16},
    "rewrite": {"n": 10, "correct": 8},
}  # fmt: skip


def test_gate_passes_at_the_thresholds() -> None:
    assert gate(GOOD["isrel"], GOOD["split"], GOOD["rewrite"])


@pytest.mark.parametrize(
    "part, key, value",
    [
        ("isrel", "old_correct", 22),
        ("isrel", "false_positives", 2),
        ("isrel", "premise_correct", 1),
        ("isrel", "old_n", 24),  # every case must have run
        ("split", "correct", 15),
        ("split", "n", 19),
        ("rewrite", "correct", 7),
        ("rewrite", "n", 9),
    ],
)
def test_gate_fails_below_any_threshold(part, key, value) -> None:
    parts = {p: dict(v) for p, v in GOOD.items()}
    parts[part][key] = value
    assert not gate(parts["isrel"], parts["split"], parts["rewrite"])


def test_gate_fails_on_missing_results() -> None:
    assert not gate({}, GOOD["split"], GOOD["rewrite"])


# ----------------------------------------------------------------- scoring helpers


def test_split_ok_matches_names_loosely_and_counts_exactly() -> None:
    assert split_ok(["PX-114", "PX-209"], ["Plant PX-114", "plant px-209"])
    assert split_ok(["user manual", "annual report"], ["the user manual", "annual report"])
    assert not split_ok(["S1", "S2", "S3"], ["S1", "S2"])
    assert not split_ok(["A", "B"], ["A", "C"])


def test_rewrite_ok_needs_tokens_kept_a_new_query_and_no_answer() -> None:
    base = {"missing": [], "repeated": False, "answered": False}
    assert rewrite_ok(base)
    assert not rewrite_ok({**base, "missing": ["PX-114"]})
    assert not rewrite_ok({**base, "repeated": True})
    assert not rewrite_ok({**base, "answered": True})


def test_isrel_scores_separate_old_and_premise_cases() -> None:
    rows = [{"id": "G1", "cases": [
        {"id": "IR01", "expected": True, "predicted": True, "premise": False},
        {"id": "IR02", "expected": False, "predicted": True, "premise": False},
        {"id": "IR26", "expected": True, "predicted": True, "premise": True},
        {"id": "IR28", "expected": False, "predicted": False, "premise": True},
    ]}]  # fmt: skip
    s = isrel_scores(rows)
    assert (s["old_n"], s["old_correct"], s["false_positives"]) == (2, 1, 1)
    assert (s["premise_n"], s["premise_correct"]) == (2, 2) and s["wrong"] == ["IR02"]


# ---------------------------------------------------------------- the case files


def test_case_files_load() -> None:
    assert len(load_split_cases()) == 20
    rewrite = load_rewrite_cases()
    assert len(rewrite) == 10
    assert {c.trigger for c in rewrite} == {"zero_relevant", "no_support", "not_useful"}
    assert all(c.queries_tried and c.queries_tried[0] == c.question for c in rewrite)
    assert [c.id for c in premise_cases()] == ["IR26", "IR27", "IR28"]


# ------------------------------------------------------------------- the case runs


def by_id_for(cases):
    return {c.chunk_id: rec(c.chunk_id) for c in cases}


def test_isrel_cases_use_v2_one_call_per_group(answer_llm, tmp_path) -> None:
    cases = load_cases() + premise_cases()

    def respond(schema, messages):
        n = messages[-1][1].count("</document>")
        return BatchRelevance(decisions=[TagDecision(tag=f"C{i}", is_relevant=True)
                                         for i in range(1, n + 1)])  # fmt: skip

    llm, backend = answer_llm(FakeAnswerBackend(respond=respond))
    dry = run_isrel_cases(cases, by_id_for(cases), llm=llm, results_dir=tmp_path,
                          max_requests=None, dry_run=True)  # fmt: skip
    assert dry.would_send == 7 and backend.calls == []
    report = run_isrel_cases(cases, by_id_for(cases), llm=llm, results_dir=tmp_path,
                             max_requests=7)  # fmt: skip
    assert report.sent == 7 and len(backend.calls) == 7
    assert all(m[0][1] == ISREL_BATCH_SYSTEM_V2 for _, m in backend.calls)
    rows = [
        json.loads(x) for x in (tmp_path / "phase4_7_isrel_cases.jsonl").read_text().splitlines()
    ]
    s = isrel_scores(rows)
    assert (s["old_n"], s["premise_n"]) == (25, 3)


def test_split_cases_score_through_the_node(answer_llm, tmp_path) -> None:
    cases = load_split_cases()[:2]

    def respond(schema, messages):
        q = messages[-1][1]
        names = ["Halcyon-7", "Halcyon-Mini"] if "Mini" in q else ["2024", "2023"]
        return ComparisonSplit(targets=[Target(name=n, sub_question=f"{n}?") for n in names])

    llm, _ = answer_llm(FakeAnswerBackend(respond=respond))
    run_split_cases(cases, llm=llm, results_dir=tmp_path, max_requests=2)
    rows = [
        json.loads(x) for x in (tmp_path / "phase4_8_split_cases.jsonl").read_text().splitlines()
    ]
    assert split_scores(rows) == {"n": 2, "correct": 1, "wrong": [cases[1].id]}


def test_rewrite_cases_score_the_raw_model_query(answer_llm, tmp_path) -> None:
    cases = load_rewrite_cases()[:1]
    q = cases[0].question

    def respond(schema, messages):
        return RewriteDecision(retrieval_query=q, reason="same")  # a repeat: not ok

    llm, _ = answer_llm(FakeAnswerBackend(respond=respond))
    run_rewrite_cases(cases, llm=llm, results_dir=tmp_path, max_requests=1)
    rows = [
        json.loads(x) for x in (tmp_path / "phase4_7_rewrite_cases.jsonl").read_text().splitlines()
    ]
    assert rows[0]["repeated"] and rewrite_scores(rows)["correct"] == 0


# ------------------------------------------------------------- order and the gate


def report(stage, stopped=None) -> RunReport:
    r = RunReport(stage)
    r.stopped = stopped
    return r


def test_run_sequence_runs_cases_in_order_then_the_demo_on_a_passing_gate() -> None:
    order = []
    steps = [(n, lambda n=n: order.append(n) or report(n)) for n in ("isrel", "split", "rewrite")]
    out = run_sequence(
        steps, gate_ok=lambda: True, demo=lambda: order.append("demo") or report("demo")
    )
    assert order == ["isrel", "split", "rewrite", "demo"] and out.demo_ran


def test_the_demo_is_skipped_on_a_failed_gate() -> None:
    order = []
    steps = [(n, lambda n=n: order.append(n) or report(n)) for n in ("isrel", "split", "rewrite")]
    out = run_sequence(steps, gate_ok=lambda: False, demo=lambda: order.append("demo"))
    assert order == ["isrel", "split", "rewrite"] and not out.demo_ran


def test_a_failure_stop_ends_the_sequence() -> None:  # D-043
    order = []
    steps = [
        ("isrel", lambda: order.append("isrel") or report("isrel", "failures_in_a_row")),
        ("split", lambda: order.append("split") or report("split")),
    ]
    out = run_sequence(steps, gate_ok=lambda: True, demo=lambda: order.append("demo"))
    assert order == ["isrel"] and not out.demo_ran and out.failed


# ------------------------------------------------------------ read-only summaries


def test_sqlite_summaries_read_done_summaries_only(tmp_path) -> None:
    from app.retrieval.overview import sqlite_summaries

    con = sqlite3.connect(tmp_path / "x.sqlite")
    con.row_factory = sqlite3.Row
    con.executescript(
        "CREATE TABLE documents (id TEXT, owner_id TEXT, collection_id TEXT, file_name TEXT,"
        " status TEXT, summary_status TEXT, created_at REAL);"
        "CREATE TABLE summary_sentences (document_id TEXT, owner_id TEXT, collection_id TEXT,"
        " idx INTEGER, text TEXT, locators TEXT);"
        "INSERT INTO documents VALUES ('d1','u1','c1','a.pdf','ready','done',1),"
        " ('d2','u1','c1','b.pdf','ready','pending',2), ('d3','u2','c1','c.pdf','ready','done',3);"
        "INSERT INTO summary_sentences VALUES ('d1','u1','c1',0,'A.','[{\"page\": 1}]'),"
        " ('d3','u2','c1',0,'C.','[]');"
    )
    load = sqlite_summaries(con)
    docs = load("u1", "c1", None)
    assert [d.document_id for d in docs] == ["d1"] and docs[0].sentences == [
        (0, "A.", [{"page": 1}])
    ]
    assert load("u1", "c1", ["d2"]) == [] and [d.owner_id for d in load("u2", "c1", None)] == ["u2"]


def test_group3_deps_take_every_setting(answer_llm, settings) -> None:
    from eval.group3_demo import group3_deps

    llm, _ = answer_llm()
    s = settings.model_copy(update={"isrel_prompt": 2, "comparison_k": 3})
    deps = group3_deps(s, llm=llm, retriever=object(), list_documents=lambda o, c: [],
                       overview=None)  # fmt: skip
    assert deps.isrel_prompt == 2 and deps.grading_mode == s.grading_mode
    assert (deps.max_revisions, deps.max_rewrites, deps.max_llm_calls) == (2, 2, 20)
    assert (deps.comparison_k, deps.max_comparison_targets, deps.k) == (3, 4, s.rerank_keep)


def test_a_case_may_list_alternative_target_names() -> None:  # SP07, owner 2026-11-28
    from eval.group3_demo import SplitCase, case_split_ok

    case = SplitCase(id="X", question="q?", targets=["first survey day", "second survey day"],
                     alternatives=[["Day 1", "Day 2"]])  # fmt: skip
    assert case_split_ok(case, ["Day 1", "Day 2"])
    assert case_split_ok(case, ["the first survey day", "second survey day"])
    assert not case_split_ok(case, ["Day 1", "Day 3"])
    sp07 = next(c for c in load_split_cases() if c.id == "SP07")
    assert sp07.alternatives == [["Day 1", "Day 2"]]


def test_group3_deps_pass_the_generate_prompt(answer_llm, settings) -> None:
    from eval.group3_demo import group3_deps

    llm, _ = answer_llm()
    deps = group3_deps(settings, llm=llm, retriever=object(), list_documents=lambda o, c: [],
                       overview=None)  # fmt: skip
    assert deps.generate_prompt == settings.generate_prompt


def test_group3_deps_pass_the_issup_prompt(answer_llm, settings) -> None:  # D-063
    from eval.group3_demo import group3_deps

    llm, _ = answer_llm()
    s = settings.model_copy(update={"issup_prompt": 2})
    deps = group3_deps(s, llm=llm, retriever=object(), list_documents=lambda o, c: [],
                       overview=None)  # fmt: skip
    assert deps.issup_prompt == 2
