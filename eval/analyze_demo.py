"""Stage 4.1 live work, tested offline: the 28 analyze_query grader cases and the 12-question
demo (D-048). scripts/demo_analyze.py only wires the real objects."""

from __future__ import annotations

import json
import statistics
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from app.baseline import format_locator
from app.graph.nodes import AnalyzeDecision, analyze_messages, analyze_query
from app.graph.state import initial_state
from app.llm import LLMClient
from app.prompts import ANALYZE_VERSION
from eval.baseline_run import RunReport, _check_live, _Job, _run, read_rows
from eval.holdout import HOLDOUT_PATH
from eval.schema import GoldenQuestion

ROOT = Path(__file__).resolve().parent.parent
CASES_PATH = ROOT / "tests" / "graders" / "analyze_query.jsonl"
CASES_FILE = "phase4_1_cases.jsonl"
DEMO_FILE = "phase4_1_demo.jsonl"
STAGE_MAX_REQUESTS = 40  # 28 cases + 12 demo questions, one analyze call each (owner, 4.1)


class AnalyzeCase(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    question: str
    expected_intent: Literal["chat", "lookup", "overview", "comparison"]
    note: str = ""


def load_cases(path: Path) -> list[AnalyzeCase]:
    lines = Path(path).read_text("utf-8").splitlines()
    return [AnalyzeCase.model_validate_json(line) for line in lines if line.strip()]


# ------------------------------------------------------------------------ selection


def demo_questions(golden: list[GoldenQuestion], holdout_path: Path = HOLDOUT_PATH):
    """The 12 demo questions of D-048, in the order eval/holdout.json lists them."""
    stored = json.loads(Path(holdout_path).read_text("utf-8"))
    by_id = {q.id: q for q in golden}
    return [by_id[i] for ids in stored["demo"].values() for i in ids]


def expected_intent(question_type: str) -> str:
    """Overview and comparison questions have their own intent; every other golden type is a
    question about the documents' content, so lookup."""
    return question_type if question_type in ("overview", "comparison") else "lookup"


# ----------------------------------------------------------------------------- runs


def _pending(items, out: Path, report: RunReport):
    done = {row["id"] for row in read_rows(out)}
    report.already_done = [i.id for i in items if i.id in done]
    return [i for i in items if i.id not in done]


def _go(stage: str, jobs, report, *, llm, out, max_requests, dry_run, summary_snapshot=None):
    return _run(stage, jobs, report, llm=llm, role="analyze", schema=AnalyzeDecision,
                version=ANALYZE_VERSION, out=out, max_requests=max_requests, dry_run=dry_run,
                summary_snapshot=summary_snapshot)  # fmt: skip


def run_cases(
    cases: list[AnalyzeCase],
    *,
    llm: LLMClient,
    results_dir: Path,
    max_requests: int | None,
    dry_run: bool = False,
) -> RunReport:
    """One analyze_query call per grader case; rows go to phase4_1_cases.jsonl."""
    _check_live(llm, max_requests, dry_run)
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    out, report = results_dir / CASES_FILE, RunReport("cases")
    jobs = []
    for c in _pending(cases, out, report):

        def call(c=c) -> dict:
            state = initial_state(c.question, owner_id="", collection_id="")
            update = analyze_query(state, llm=llm)
            entry = update["trace"][0]
            return {"id": c.id, "question": c.question, "expected_intent": c.expected_intent,
                    "intent": update["intent"], "correct": update["intent"] == c.expected_intent,
                    "reason": entry["reason"], "cached": entry["cached"]}  # fmt: skip

        jobs.append(_Job(c, analyze_messages(c.question), call))
    return _go("cases", jobs, report, llm=llm, out=out, max_requests=max_requests,
               dry_run=dry_run)  # fmt: skip


def _demo_row(q: GoldenQuestion, out: dict) -> dict:
    trace = out["trace"]
    docs = out.get("docs") or []
    return {
        "id": q.id,
        "type": q.type,
        "question": q.question,
        "expected_intent": expected_intent(q.type),
        "intent": out.get("intent"),
        "intent_correct": out.get("intent") == expected_intent(q.type),
        "retrieval_query": out.get("retrieval_query"),
        "question_unchanged": out.get("question") == q.question == out.get("retrieval_query"),
        "path": [e["node"] for e in trace],
        "chunk_ids": [c.chunk_id for c in docs],
        "locators": [format_locator(c) for c in docs],
        "answer": out.get("answer"),
        "llm_calls": out.get("llm_calls", 0),
        "trace": trace,
        "cached": bool(trace and trace[0].get("cached")),
    }


def run_demo(
    questions: list[GoldenQuestion],
    *,
    graph,
    llm: LLMClient,
    owner_id: str,
    collection_id: str,
    results_dir: Path,
    max_requests: int | None,
    dry_run: bool = False,
    summary_snapshot: Callable[[], object] | None = None,
) -> RunReport:
    """The compiled graph on each demo question; in 4.1 its only LLM call is analyze_query,
    so the cache check on that call predicts the requests exactly."""
    _check_live(llm, max_requests, dry_run)
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    out, report = results_dir / DEMO_FILE, RunReport("demo")
    jobs = []
    for q in _pending(questions, out, report):

        def call(q=q) -> dict:
            # Phase 4 ran without history (D-051, D-055); passing it now would add the
            # Phase 5 condense call (D-064), so the closed stage keeps its exact state.
            state = initial_state(q.question, owner_id=owner_id, collection_id=collection_id)
            return _demo_row(q, graph.invoke(state))

        jobs.append(_Job(q, analyze_messages(q.question), call))
    return _go("demo", jobs, report, llm=llm, out=out, max_requests=max_requests,
               dry_run=dry_run, summary_snapshot=summary_snapshot)  # fmt: skip


# -------------------------------------------------------------------------- reports


def case_scores(rows: list[dict]) -> dict:
    by: dict[str, list[int]] = {}
    for r in rows:
        tally = by.setdefault(r["expected_intent"], [0, 0])
        tally[0] += r["correct"]
        tally[1] += 1
    correct = sum(r["correct"] for r in rows)
    chat_ids = [r["id"] for r in rows if r["expected_intent"] != "chat" and r["intent"] == "chat"]
    return {
        "n": len(rows),
        "correct": correct,
        "accuracy": correct / len(rows) if rows else None,
        "by_intent": {k: tuple(v) for k, v in by.items()},
        "wrong": [(r["id"], r["expected_intent"], r["intent"]) for r in rows if not r["correct"]],
        # the harmful error: a document question labelled chat skips retrieval entirely
        "labelled_chat": len(chat_ids),
        "labelled_chat_ids": chat_ids,
        "labelled_chat_target": 0,
        "confusion": dict(Counter((r["expected_intent"], r["intent"]) for r in rows)),
    }


def demo_scores(rows: list[dict]) -> dict:
    calls = [r["llm_calls"] for r in rows]
    return {
        "n": len(rows),
        "intent_correct": sum(r["intent_correct"] for r in rows),
        "question_unchanged": sum(r["question_unchanged"] for r in rows),
        "llm_calls_median": statistics.median(calls) if calls else None,
        "llm_calls_max": max(calls) if calls else None,
    }


def format_cases_table(cases: list[AnalyzeCase]) -> str:
    lines = ["| id | question | expected intent |", "|---|---|---|"]
    lines += [f"| {c.id} | {c.question} | {c.expected_intent} |" for c in cases]
    return "\n".join(lines)
