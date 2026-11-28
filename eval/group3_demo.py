"""Group 3 live work, tested offline (D-060): IsREL v2 cases (25 + 3 premise), splitter
cases (20), rewrite cases (10), the gate before the demo, and the 12-question demo through
the full graph. scripts/demo_group3.py only wires the real objects.

The report summary retry (1 request) is a separate command run first
(scripts/retry_summaries.py), so it is not counted here.
"""

from __future__ import annotations

import statistics
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from app.graph.nodes import (
    AnalyzeDecision,
    BatchRelevance,
    ComparisonSplit,
    GeneratedAnswer,
    RewriteDecision,
    analyze_messages,
    grade_batched,
    isrel_batch_messages,
    isrel_version,
    missing_tokens,
    rewrite_messages,
    split_comparison,
    split_messages,
)
from app.graph.state import initial_state
from app.llm import LLMClient
from app.prompts import ANALYZE_VERSION, GENERATE_VERSION, REWRITE_VERSION, SPLIT_VERSION
from app.retrieval.naive import ChunkRecord
from app.textnorm import normalize_for_match
from eval.analyze_demo import _pending
from eval.baseline_run import CallSpec, RunReport, _check_live, _Job, _run
from eval.isrel_demo import CaseGroup, IsRelCase, group_cases, load_cases
from eval.schema import GoldenQuestion

ROOT = Path(__file__).resolve().parent.parent
GRADERS = ROOT / "tests" / "graders"
PREMISE_CASES = GRADERS / "is_relevant_premise.jsonl"
SPLIT_CASES = GRADERS / "split_comparison.jsonl"
REWRITE_CASES = GRADERS / "rewrite_question.jsonl"
ISREL_FILE = "phase4_7_isrel_cases.jsonl"
SPLIT_FILE = "phase4_8_split_cases.jsonl"
REWRITE_FILE = "phase4_7_rewrite_cases.jsonl"
DEMO_FILE = "phase4_8_demo.jsonl"

DEMO_CAP = 100  # the demo never sends more (D-060)
STAGE_MAX_FLASH = 137  # 7 IsREL + 20 split + 10 rewrite + 100 demo (D-060)
# Gate, fixed before any result (D-060)
GATE_ISREL_OLD = 23  # of the 25 v1 cases
GATE_ISREL_FP = 1  # at most, over all 28: labelled not relevant, judged relevant
GATE_PREMISE = 2  # of 3
GATE_SPLIT = 16  # of 20
GATE_REWRITE = 8  # of 10
FAILED = {"failure", "failures_in_a_row", "failures_per_run", "failure_limit", "summary_changed"}


class SplitCase(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    question: str
    targets: list[str]
    asked_targets: int | None = None
    alternatives: list[list[str]] = []  # other accepted target names (SP07, owner 2026-11-28)


class RewriteCase(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    question: str
    queries_tried: list[str]
    trigger: Literal["zero_relevant", "no_support", "not_useful"]
    answer_phrases: list[str]


def _load(path: Path, model: type[BaseModel]) -> list:
    return [model.model_validate_json(x) for x in Path(path).read_text("utf-8").splitlines()
            if x.strip()]  # fmt: skip


def premise_cases(path: Path = PREMISE_CASES) -> list[IsRelCase]:
    return load_cases(path)


def load_split_cases(path: Path = SPLIT_CASES) -> list[SplitCase]:
    return _load(path, SplitCase)


def load_rewrite_cases(path: Path | str = REWRITE_CASES) -> list[RewriteCase]:
    return _load(path, RewriteCase)


def check_cap(max_flash: int | None) -> None:
    if max_flash is None or not 0 <= max_flash <= STAGE_MAX_FLASH:
        raise ValueError(
            f"flash-lite cap must be between 0 and {STAGE_MAX_FLASH} (got {max_flash})"
        )


def _prepare(results_dir: Path, name: str, stage: str) -> tuple[Path, RunReport]:
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    return results_dir / name, RunReport(stage)


# ---------------------------------------------------------------------- IsREL cases


def run_isrel_cases(
    cases: list[IsRelCase],
    by_id: dict[str, ChunkRecord],
    *,
    llm: LLMClient,
    results_dir: Path,
    max_requests: int | None,
    dry_run: bool = False,
    prompt: Literal[1, 2] = 2,
) -> RunReport:
    """One batched call per question group, on the v2 prompt (owner decision 2)."""
    _check_live(llm, max_requests, dry_run)
    out, report = _prepare(results_dir, ISREL_FILE, "isrel_cases")
    premise = {c.id for c in premise_cases()}
    jobs = []
    for g in _pending(group_cases(cases), out, report):
        chunks = [by_id[c.chunk_id] for c in g.cases]
        messages = isrel_batch_messages(g.question, chunks, prompt)

        def call(g: CaseGroup = g, chunks=chunks) -> dict:
            grade = grade_batched(g.question, chunks, llm, prompt)
            return {
                "id": g.id,
                "question": g.question,
                "cases": [
                    {
                        "id": c.id,
                        "expected": c.is_relevant,
                        "predicted": flag,
                        "premise": c.id in premise,
                    }
                    for c, flag in zip(g.cases, grade.flags, strict=True)
                ],  # fmt: skip
                "parse_ok": grade.parse_ok,
                "cached": grade.info.cached,
                "input_tokens": grade.info.input_tokens,
                "output_tokens": grade.info.output_tokens,
            }

        jobs.append(_Job(g, messages, call))
    return _run(
        "isrel_cases", jobs, report, llm=llm, role="isrel", schema=BatchRelevance,
        version=isrel_version("batched", prompt), out=out, max_requests=max_requests,
        dry_run=dry_run, summary_snapshot=None,
    )  # fmt: skip


def isrel_scores(rows: list[dict]) -> dict:
    cases = [c for r in rows for c in r["cases"]]
    old = [c for c in cases if not c["premise"]]
    prem = [c for c in cases if c["premise"]]
    ok = lambda c: c["expected"] == c["predicted"]  # noqa: E731
    return {
        "old_n": len(old),
        "old_correct": sum(map(ok, old)),
        "false_positives": sum(not c["expected"] and c["predicted"] for c in cases),
        "premise_n": len(prem),
        "premise_correct": sum(map(ok, prem)),
        "wrong": [c["id"] for c in cases if not ok(c)],
    }


# ---------------------------------------------------------------------- split cases


def _plain(text: str) -> str:
    return normalize_for_match(text).strip(" .?")


def split_ok(expected: Sequence[str], predicted: Sequence[str]) -> bool:
    """Same number of targets, and every expected name found in a predicted one (or the
    other way round), after normalizing (D-060)."""
    if len(expected) != len(predicted):
        return False
    got = [_plain(p) for p in predicted]
    return all(any(_plain(e) in g or g in _plain(e) for g in got) for e in expected)


def case_split_ok(case: SplitCase, predicted: Sequence[str]) -> bool:
    return any(split_ok(t, predicted) for t in [case.targets, *case.alternatives])


def run_split_cases(
    cases: list[SplitCase],
    *,
    llm: LLMClient,
    results_dir: Path,
    max_requests: int | None,
    dry_run: bool = False,
    max_targets: int = 4,
) -> RunReport:
    _check_live(llm, max_requests, dry_run)
    out, report = _prepare(results_dir, SPLIT_FILE, "split_cases")
    jobs = []
    for case in _pending(cases, out, report):

        def call(case=case) -> dict:
            update = split_comparison(
                {"question": case.question, "llm_calls": 0}, llm=llm, max_targets=max_targets
            )
            predicted = update["comparison_targets"]
            entry = update["trace"][0]
            return {
                "id": case.id,
                "question": case.question,
                "expected": case.targets,
                "predicted": predicted,
                "sub_questions": update["sub_questions"],
                "correct": case_split_ok(case, predicted),
                "cached": bool(entry.get("cached")),
            }

        jobs.append(_Job(case, split_messages(case.question), call))
    return _run(
        "split_cases", jobs, report, llm=llm, role="splitter", schema=ComparisonSplit,
        version=SPLIT_VERSION, out=out, max_requests=max_requests, dry_run=dry_run,
        summary_snapshot=None,
    )  # fmt: skip


def split_scores(rows: list[dict]) -> dict:
    return {
        "n": len(rows),
        "correct": sum(r["correct"] for r in rows),
        "wrong": [r["id"] for r in rows if not r["correct"]],
    }


# -------------------------------------------------------------------- rewrite cases


def rewrite_ok(row: dict) -> bool:
    return not row["missing"] and not row["repeated"] and not row["answered"]


def run_rewrite_cases(
    cases: list[RewriteCase],
    *,
    llm: LLMClient,
    results_dir: Path,
    max_requests: int | None,
    dry_run: bool = False,
    out_name: str = REWRITE_FILE,
) -> RunReport:
    """The model's own query, scored before the code repair: protected tokens kept, not an
    earlier query, and no answer phrase in it."""
    _check_live(llm, max_requests, dry_run)
    out, report = _prepare(results_dir, out_name, "rewrite_cases")
    jobs = []
    for case in _pending(cases, out, report):
        messages = rewrite_messages(case.question, case.queries_tried, case.trigger)

        def call(case=case, messages=messages) -> dict:
            decision, info = llm.structured(
                "rewrite", RewriteDecision, messages, REWRITE_VERSION, label="rewrite case"
            )
            query = decision.retrieval_query
            row = {
                "id": case.id,
                "question": case.question,
                "trigger": case.trigger,
                "query": query,
                "reason": decision.reason,
                "missing": missing_tokens(case.question, query),
                "repeated": _plain(query) in {_plain(q) for q in case.queries_tried},
                "answered": any(p.casefold() in query.casefold() for p in case.answer_phrases),
                "cached": info.cached,
            }
            return {**row, "correct": rewrite_ok(row)}

        jobs.append(_Job(case, messages, call))
    return _run(
        "rewrite_cases", jobs, report, llm=llm, role="rewrite", schema=RewriteDecision,
        version=REWRITE_VERSION, out=out, max_requests=max_requests, dry_run=dry_run,
        summary_snapshot=None,
    )  # fmt: skip


def rewrite_scores(rows: list[dict]) -> dict:
    return {
        "n": len(rows),
        "correct": sum(r["correct"] for r in rows),
        "wrong": [r["id"] for r in rows if not r["correct"]],
    }


# ----------------------------------------------------------------------------- gate


def gate(isrel: dict, split: dict, rewrite: dict) -> bool:
    """D-060, fixed before any result: every case ran, and each part meets its threshold."""
    return (
        isrel.get("old_n") == 25
        and isrel.get("premise_n") == 3
        and isrel.get("old_correct", 0) >= GATE_ISREL_OLD
        and isrel.get("false_positives", 99) <= GATE_ISREL_FP
        and isrel.get("premise_correct", 0) >= GATE_PREMISE
        and split.get("n") == 20
        and split.get("correct", 0) >= GATE_SPLIT
        and rewrite.get("n") == 10
        and rewrite.get("correct", 0) >= GATE_REWRITE
    )


@dataclass
class Sequence3:
    reports: list[RunReport] = field(default_factory=list)
    demo_ran: bool = False
    failed: bool = False


def run_sequence(
    steps: list[tuple[str, Callable[[], RunReport]]],
    *,
    gate_ok: Callable[[], bool],
    demo: Callable[[], RunReport | None],
) -> Sequence3:
    """Cases in order; any failure stop ends the run (D-043); the demo runs only after a
    passing gate."""
    out = Sequence3()
    for _, step in steps:
        r = step()
        out.reports.append(r)
        if r.stopped in FAILED:
            out.failed = True
            return out
    if gate_ok():
        r = demo()
        if r is not None:
            out.reports.append(r)
            out.failed = r.stopped in FAILED
        out.demo_ran = True
    return out


# ------------------------------------------------------------------------------ demo

LLM_NODES = {"analyze_query", "split_comparison", "is_relevant", "generate_from_context",
             "is_sup", "revise_answer", "is_use", "rewrite_question"}  # fmt: skip


def _demo_row(q: GoldenQuestion, out: dict) -> dict:
    trace = out["trace"]
    retrieve_reasons = [e["reason"] for e in trace if e["node"] == "retrieve"]
    return {
        "id": q.id,
        "type": q.type,
        "question": q.question,
        "intent": out.get("intent"),
        "answer_kind": out.get("answer_kind"),
        "confidence": out.get("confidence"),
        "answer": out.get("answer"),
        "issup": out.get("issup"),
        "verified_outcome": out.get("verified_outcome"),
        "n_verified": len(out.get("verified_statements") or []),
        "isuse": out.get("isuse"),
        "use_reason": out.get("use_reason"),
        "rewrite_tries": out.get("rewrite_tries", 0),
        "revise_tries": out.get("revise_tries", 0),
        "queries_tried": out.get("queries_tried") or [],
        "comparison_targets": out.get("comparison_targets") or [],
        "retrieve_reasons": retrieve_reasons,
        "llm_calls": out.get("llm_calls", 0),
        "path": [e["node"] for e in trace],
        "trace": trace,
        "cached": sum(bool(e.get("cached")) for e in trace if e["node"] in LLM_NODES),
    }


def run_group3_demo(
    questions: list[GoldenQuestion],
    *,
    graph,
    llm: LLMClient,
    owner_id: str,
    collection_id: str,
    results_dir: Path,
    max_requests: int | None,
    max_llm_calls: int,
    dry_run: bool = False,
    summary_snapshot: Callable[[], object] | None = None,
    out_name: str = DEMO_FILE,
) -> RunReport:
    """The full graph on each demo question. Only the analyze call is known in advance (it
    is cached from 4.1); the rest of a question is reserved as its worst case, so the cap
    is never passed (rule 13)."""
    _check_live(llm, max_requests, dry_run)
    out, report = _prepare(results_dir, out_name, "group3_demo")
    jobs = []
    for q in _pending(questions, out, report):
        messages = analyze_messages(q.question)
        needs = [CallSpec("analyze", AnalyzeDecision, messages, ANALYZE_VERSION)]

        def call(q=q) -> dict:
            state = initial_state(q.question, owner_id=owner_id, collection_id=collection_id)
            return _demo_row(q, graph.invoke(state, {"recursion_limit": 50}))

        jobs.append(_Job(q, messages, call, needs=needs, worst_extra=max_llm_calls - 1))
    return _run(
        "group3_demo", jobs, report, llm=llm, role="generator", schema=GeneratedAnswer,
        version=GENERATE_VERSION, out=out, max_requests=max_requests, dry_run=dry_run,
        summary_snapshot=summary_snapshot,
    )  # fmt: skip


def demo_scores(rows: list[dict]) -> dict:
    calls = [r["llm_calls"] for r in rows]
    return {
        "n": len(rows),
        "llm_calls_median": statistics.median(calls) if calls else None,
        "llm_calls_max": max(calls) if calls else None,
        "llm_calls_total": sum(calls),
        "intent": dict(Counter(r["intent"] for r in rows)),
        "answer_kind": dict(Counter(r["answer_kind"] for r in rows)),
        "confidence": dict(Counter(r["confidence"] for r in rows if r["confidence"])),
        "rewritten": [r["id"] for r in rows if r["rewrite_tries"]],
        "revised": [r["id"] for r in rows if r["revise_tries"]],
        "not_found": [r["id"] for r in rows if r["answer_kind"] == "not_found"],
    }


def group3_deps(settings, *, llm: LLMClient, retriever, list_documents, overview):
    """The full graph's dependencies, every value from settings (IsREL v2 by default)."""
    from app.graph.build import GraphDeps

    return GraphDeps(
        llm=llm,
        retriever=retriever,
        list_documents=list_documents,
        k=settings.rerank_keep,
        grading_mode=settings.grading_mode,
        grading_workers=settings.max_llm_concurrency,
        isrel_prompt=settings.isrel_prompt,
        generate_prompt=settings.generate_prompt,
        issup_prompt=settings.issup_prompt,
        max_revisions=settings.max_revisions,
        max_rewrites=settings.max_rewrites,
        max_llm_calls=settings.max_llm_calls_per_question,
        overview=overview,
        comparison_k=settings.comparison_k,
        max_comparison_targets=settings.max_comparison_targets,
    )
