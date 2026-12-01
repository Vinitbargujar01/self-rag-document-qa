"""Phase 2 baseline runner (D-039). All the logic lives here so it is tested offline;
scripts/run_baseline.py only parses flags and wires the real objects.

Safety rules:
- a live stage needs max_requests and max_llm_retries = 0;
- the cap counts requests sent (failed attempts too); cache hits are free;
- every failure is recorded. A 503 skips its question (not re-sent in this run), waits
  circuit_cooldown_seconds so the breaker is closed, and the run goes on (D-043). Any other
  error, baseline_max_consecutive_failures in a row or baseline_max_failures_per_run in one
  run end it. A run won't start when more than baseline_max_failures_per_day failures are
  recorded for the current Pacific day;
- resume order: the results file first (no call at all), the cache second;
- the summary guard stops the run if any document's summary_* fields change.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel

from app.baseline import (
    BaselineAnswer,
    BaselineResult,
    Retriever,
    answer_from_hits,
    build_messages,
    format_locator,
)
from app.config import Settings
from app.llm import (
    LLMClient,
    Messages,
    Role,
    StructuredOutputError,
    UsageStore,
    cache_key,
    provider_error,
    provider_status,
)
from app.prompts import BASELINE_GEN_VERSION, JUDGE_VERSION
from eval.judge import JudgeVerdict, judge_messages
from eval.metrics import (
    all_facts_covered,
    hit_at_k,
    latency_summary,
    question_passes,
    reciprocal_rank,
    refusal_scores,
    unanswerable_judge_conflicts,
    verdict_counts,
)
from eval.schema import Fact, GoldenQuestion

ANSWERS_FILE = "baseline_answers.jsonl"
JUDGED_FILE = "baseline_judged.jsonl"
FAILURES_FILE = "baseline_failures.jsonl"
RETRIEVAL_FILE = "baseline_retrieval.jsonl"
SCORES_FILE = "baseline_scores.json"
RETRIEVAL_DEPTH = 10  # ranks kept per question; hit@1/3/5 and MRR are read from them
# The Phase 2 baseline is vector-only top-5 (D-037), whatever the Phase 3 defaults are.
BASELINE_RETRIEVAL: dict = {
    "retrieval_mode": "vector",
    "neighbor_expansion": False,
    "context_budget": False,
    "reranker": "none",
}


def baseline_settings(settings: Settings) -> Settings:
    return settings.model_copy(update=BASELINE_RETRIEVAL)


SUMMARY_FIELDS = ("summary_status", "summary_error", "summary_attempts", "summary_next_at")


@dataclass
class RunReport:
    stage: str
    done: list[str] = field(default_factory=list)  # completed in this run (sent or cached)
    already_done: list[str] = field(default_factory=list)  # found in the results file
    skipped: list[str] = field(default_factory=list)  # judge: no answer to grade yet
    failed: list[str] = field(default_factory=list)  # failed in this run (in the ledger)
    parse_failed: list[str] = field(default_factory=list)  # 4.2: recorded as rows (D-052)
    sent: int = 0  # requests sent in this run, failed attempts included
    cached: int = 0  # answered from the LLM cache (no request)
    would_send: int = 0  # dry run only
    # cap | failure | failures_in_a_row | failures_per_run | failure_limit | summary_changed
    # | parse_failures (4.2, D-052)
    stopped: str | None = None
    error: str | None = None  # the last failure's provider text


def format_plan(report: RunReport) -> str:
    """The dry-run summary printed before a live run."""
    return (
        f"{report.stage}: already answered: {len(report.already_done)}, "
        f"cached: {report.cached}, to send: {report.would_send}"
    )


# ------------------------------------------------------------------ files and guards


def read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]


def _append(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


class FailureLedger:
    """Every failure of every run, so the daily total survives reruns (D-039)."""

    def __init__(self, results_dir: Path, path: Path | None = None) -> None:
        # D-069: Phase 7 keeps one ledger for all arms, so the daily limits are per phase
        self.path = Path(path) if path is not None else Path(results_dir) / FAILURES_FILE

    def record(self, stage: str, question_id: str, error: str) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        _append(
            self.path,
            {
                "day_pt": UsageStore.today(),
                "ts_utc": datetime.now(UTC).isoformat(timespec="seconds"),
                "stage": stage,
                "id": question_id,
                "error": error,
            },
        )

    def total_today(self) -> int:
        today = UsageStore.today()
        return sum(1 for row in read_rows(self.path) if row["day_pt"] == today)


def storage_fingerprint(root: Path) -> dict[str, str]:
    """sha256 of every file under storage except the LLM store, which every call writes."""
    root = Path(root)
    return {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file() and not p.name.startswith("llm.sqlite")
    }


class StorageChangedError(RuntimeError):
    """A file in the original storage changed during a run (D-037)."""


def assert_storage_unchanged(root: Path, before: dict[str, str]) -> None:
    after = storage_fingerprint(root)
    changed = sorted(k for k in before.keys() | after.keys() if before.get(k) != after.get(k))
    if changed:
        raise StorageChangedError(f"storage changed: {', '.join(changed)}")


def summary_snapshot(con: sqlite3.Connection, owner_id: str, collection_id: str) -> dict:
    rows = con.execute(
        f"SELECT id, {', '.join(SUMMARY_FIELDS)} FROM documents"
        " WHERE owner_id = ? AND collection_id = ? ORDER BY id",
        (owner_id, collection_id),
    ).fetchall()
    return {r[0]: dict(zip(SUMMARY_FIELDS, tuple(r)[1:], strict=True)) for r in rows}


# ---------------------------------------------------------------------- the loop


def _check_live(llm: LLMClient, max_requests: int | None, dry_run: bool) -> None:
    if dry_run:
        return
    if max_requests is None:
        raise ValueError("a live run needs --max-requests")
    if llm.settings.max_llm_retries != 0:
        raise ValueError("a live run needs SELFRAG_MAX_LLM_RETRIES=0 (no retries)")


def _is_cached(llm: LLMClient, role: Role, schema: type[BaseModel], messages, version) -> bool:
    if not llm.settings.llm_cache_enabled:
        return False
    key = cache_key(llm.model_for(role), messages, llm.settings.temperature, schema, version)
    return llm.cache_get(key) is not None


def _stop_reason(exc: Exception, in_a_row: int, in_run: int, settings) -> str | None:
    """Why a failure ends the run, or None to skip the question and go on (D-043)."""
    if provider_status(exc) != 503:
        return "failure"
    if in_a_row >= settings.baseline_max_consecutive_failures:
        return "failures_in_a_row"
    if in_run >= settings.baseline_max_failures_per_run:
        return "failures_per_run"
    return None


@dataclass
class CallSpec:
    """One LLM call a job may send: what its cache key is made of."""

    role: Role
    schema: type[BaseModel]
    messages: Messages
    version: str


@dataclass
class _Job:
    question: GoldenQuestion
    messages: Messages
    call: Callable[[], dict]  # sends (or reads from cache) and returns the result row
    # Every call the job may send (4.2 demo: analyze + IsREL); None = one call with the run's
    # role, schema and version on `messages`.
    needs: list[CallSpec] | None = None
    # 4.2 Gemma runs only (D-052): the result row for a parse failure, if rows are wanted.
    on_parse_failure: Callable[[Exception], dict] | None = None
    # Group 2 (D-058): calls that depend on earlier results (revise, IsUSE) and can't be
    # listed in advance; the dry run and the cap count them as a worst case.
    worst_extra: int = 0


def _run(
    stage: str,
    jobs: list[_Job],
    report: RunReport,
    *,
    llm: LLMClient,
    role: Role,
    schema: type[BaseModel],
    version: str,
    out: Path,
    max_requests: int | None,
    dry_run: bool,
    summary_snapshot: Callable[[], object] | None,
    parse_failure_limit: int | None = None,
    failures_path: Path | None = None,
) -> RunReport:
    """parse_failure_limit (4.2 Gemma runs, D-052): a parse failure becomes the job's result
    row, and the run stops when this many have happened. None keeps D-043: it ends the run."""
    ledger = FailureLedger(out.parent, failures_path)
    limit = llm.settings.baseline_max_failures_per_day
    if not dry_run and ledger.total_today() > limit:
        report.stopped = "failure_limit"
        report.error = f"{ledger.total_today()} failures recorded today (limit {limit})"
        return report
    guard = summary_snapshot() if summary_snapshot else None
    start = llm.requests_sent
    in_a_row = 0
    for job in jobs:
        specs = (
            job.needs if job.needs is not None else [CallSpec(role, schema, job.messages, version)]
        )
        uncached = sum(not _is_cached(llm, s.role, s.schema, s.messages, s.version) for s in specs)
        pending = uncached + job.worst_extra
        if dry_run:
            report.cached += len(specs) - uncached
            report.would_send += pending
            continue
        if pending and llm.requests_sent - start + pending > max_requests:
            report.stopped = "cap"
            break
        try:
            row = job.call()
        except Exception as exc:  # noqa: BLE001 - every failure is recorded (D-039, D-043)
            if (isinstance(exc, StructuredOutputError) and parse_failure_limit is not None
                    and job.on_parse_failure is not None):  # fmt: skip
                report.error = f"parse failure: {exc}"[:300]
                ledger.record(stage, job.question.id, report.error)
                _append(out, job.on_parse_failure(exc))
                report.parse_failed.append(job.question.id)
                in_a_row = 0  # the provider answered: not an outage
                if len(report.parse_failed) >= parse_failure_limit:
                    report.stopped = "parse_failures"
                    break
                continue
            report.error = getattr(exc, "provider_error", None) or provider_error(exc)
            ledger.record(stage, job.question.id, report.error)
            report.failed.append(job.question.id)
            in_a_row += 1
            report.stopped = _stop_reason(exc, in_a_row, len(report.failed), llm.settings)
            if report.stopped:
                break
            llm.clock.sleep(llm.settings.circuit_cooldown_seconds)  # let the breaker close
            continue
        in_a_row = 0
        _append(out, row)
        report.done.append(job.question.id)
        report.cached += row["cached"]
        if summary_snapshot and summary_snapshot() != guard:
            report.stopped = "summary_changed"
            break
    report.sent = llm.requests_sent - start
    return report


def _answer_row(q: GoldenQuestion, result: BaselineResult, llm: LLMClient) -> dict:
    return {
        "id": q.id,
        "type": q.type,
        "should_refuse": q.should_refuse,
        "question": q.question,
        "retrieval_query": result.retrieval_query,
        "history_turns": len(q.history),
        "chunk_ids": result.chunk_ids,
        "scores": result.scores,
        "locators": result.locators,
        "answer": result.answer,
        "not_found": result.not_found,
        "citations": [asdict(c) for c in result.citations],
        "cached": result.cached,
        "latency_ms": result.latency_ms,
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "model": llm.model_for("generator"),
        "prompt_version": result.prompt_version,
    }


def run_generate(
    questions: list[GoldenQuestion],
    *,
    retriever: Retriever,
    llm: LLMClient,
    owner_id: str,
    collection_id: str,
    results_dir: Path,
    max_requests: int | None,
    dry_run: bool = False,
    summary_snapshot: Callable[[], object] | None = None,
    k: int | None = None,
) -> RunReport:
    _check_live(llm, max_requests, dry_run)
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    out = results_dir / ANSWERS_FILE
    k = llm.settings.baseline_top_k if k is None else k
    report = RunReport("generate")
    answered = {row["id"] for row in read_rows(out)}
    jobs: list[_Job] = []
    for q in questions:
        if q.id in answered:
            report.already_done.append(q.id)
            continue
        history = [(t.role, t.content) for t in q.history]
        hits = retriever.search(owner_id, collection_id, q.question, k)
        messages = build_messages(q.question, history, [c for c, _ in hits])

        def call(q=q, history=history, hits=hits) -> dict:
            return _answer_row(q, answer_from_hits(q.question, history, hits, llm), llm)

        jobs.append(_Job(q, messages, call))
    return _run(
        "generate",
        jobs,
        report,
        llm=llm,
        role="generator",
        schema=BaselineAnswer,
        version=BASELINE_GEN_VERSION,
        out=out,
        max_requests=max_requests,
        dry_run=dry_run,
        summary_snapshot=summary_snapshot,
    )


def run_judge(
    questions: list[GoldenQuestion],
    *,
    llm: LLMClient,
    results_dir: Path,
    max_requests: int | None,
    dry_run: bool = False,
    summary_snapshot: Callable[[], object] | None = None,
    answers_file: str = ANSWERS_FILE,
    judged_file: str = JUDGED_FILE,
    failures_path: Path | None = None,
    stage: str = "judge",
    judge_for: Callable[[GoldenQuestion], tuple[Callable[..., Messages], str]] | None = None,
) -> RunReport:
    """`judge_for(question)` returns (message builder, prompt version); the default is judge-1
    for every question (Phase 2). Phase 7 passes judge-3 for traps (D-071)."""
    _check_live(llm, max_requests, dry_run)
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    out = results_dir / judged_file
    report = RunReport(stage)
    answers = {row["id"]: row for row in read_rows(results_dir / answers_file)}
    judged = {row["id"] for row in read_rows(out)}
    self_judged = llm.model_for("judge") == llm.model_for("generator")
    jobs: list[_Job] = []
    for q in questions:
        if q.id in judged:
            report.already_done.append(q.id)
            continue
        if q.id not in answers:
            report.skipped.append(q.id)
            continue
        answer = answers[q.id]
        build, version = judge_for(q) if judge_for else (judge_messages, JUDGE_VERSION)
        messages = build(q, answer["answer"])

        def call(q=q, answer=answer, messages=messages, version=version) -> dict:
            verdict, info = llm.structured(
                "judge", JudgeVerdict, messages, version, label="baseline judge"
            )
            return {
                "id": q.id,
                "type": q.type,
                "should_refuse": q.should_refuse,
                "not_found": answer["not_found"],
                "verdict": verdict.verdict,
                "premise_rejected": verdict.premise_rejected,
                "reason": verdict.reason,
                "self_judged": self_judged,
                "judge_model": llm.model_for("judge"),
                "cached": info.cached,
                "latency_ms": None if info.cached else info.duration_ms,
                "prompt_version": version,
            }

        jobs.append(
            _Job(q, messages, call, needs=[CallSpec("judge", JudgeVerdict, messages, version)])
        )
    return _run(
        stage,
        jobs,
        report,
        llm=llm,
        role="judge",
        schema=JudgeVerdict,
        version=JUDGE_VERSION,
        out=out,
        max_requests=max_requests,
        dry_run=dry_run,
        summary_snapshot=summary_snapshot,
        failures_path=failures_path,
    )


# --------------------------------------------------------------- retrieval (0 requests)


def _retrieval_row(q, hits, facts, retriever, owner_id, collection_id) -> dict:
    ranked = [c for c, _ in hits]
    row = {
        "id": q.id,
        "type": q.type,
        "retrieval_query": q.question,
        "fact_ids": q.fact_ids,
        "chunk_ids": [c.chunk_id for c in ranked],
        "scores": [s for _, s in hits],
        "ranked": [format_locator(c) for c in ranked],
        "hit_at_1": hit_at_k(ranked, facts, 1),
        "hit_at_3": hit_at_k(ranked, facts, 3),
        "hit_at_5": hit_at_k(ranked, facts, 5),
        "reciprocal_rank": reciprocal_rank(ranked, facts),
        "all_facts_at_5": all_facts_covered(ranked, facts, 5),
    }
    previous = [t.content for t in q.history if t.role == "user"]
    if q.type == "follow_up" and previous:
        # Diagnostic only (D-037): what a naive "previous turn + question" query would find.
        query = f"{previous[-1]} {q.question}"
        diag = [c for c, _ in retriever.search(owner_id, collection_id, query, 5)]
        row["diagnostic_query"] = query
        row["diagnostic_hit_at_5"] = hit_at_k(diag, facts, 5)
    return row


def run_retrieval(
    questions: list[GoldenQuestion],
    *,
    retriever: Retriever,
    owner_id: str,
    collection_id: str,
    facts_by_id: dict[str, Fact],
    results_dir: Path,
    out_file: str = RETRIEVAL_FILE,
) -> list[dict]:
    """hit@1/3/5, MRR and all-facts@5 for every question with source facts; no LLM call.
    The results file is rewritten on every run (retrieval is free to repeat)."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for q in questions:
        if not q.fact_ids:
            continue
        facts = [facts_by_id[f] for f in q.fact_ids]
        hits = retriever.search(owner_id, collection_id, q.question, RETRIEVAL_DEPTH)
        rows.append(_retrieval_row(q, hits, facts, retriever, owner_id, collection_id))
    (results_dir / out_file).write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8"
    )
    return rows


# ------------------------------------------------------------------ scoring (0 requests)


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _group_scores(answers: list[dict], judged: dict, retrieval: dict) -> dict:
    passes = []
    for a in answers:
        j = judged.get(a["id"])
        passes.append(
            question_passes(
                a["type"],
                a["not_found"],
                j["verdict"] if j else None,
                j["premise_rejected"] if j else None,
            )
        )
    known = [p for p in passes if p is not None]
    ret = [retrieval[a["id"]] for a in answers if a["id"] in retrieval]
    cites = [c for a in answers for c in a["citations"]]
    return {
        "n": len(answers),
        "judged": len(known),
        "passed": sum(known),
        "pass_rate": _mean([float(p) for p in known]),
        "hit_at_5": _mean([float(r["hit_at_5"]) for r in ret]),
        "mrr": _mean([float(r["reciprocal_rank"]) for r in ret]),
        "refusal_accuracy": _mean([float(a["not_found"] == a["should_refuse"]) for a in answers]),
        "citation_validity": _mean([float(c["in_context"] and c["quote_found"]) for c in cites]),
        "citation_validity_n": len(cites),
    }


def score_baseline(answers: list[dict], judged: list[dict], retrieval: list[dict]) -> dict:
    """The D-038 table by question type plus overall, from the three results files."""
    by_judged = {r["id"]: r for r in judged}
    by_retrieval = {r["id"]: r for r in retrieval}
    types = list(dict.fromkeys(a["type"] for a in answers))
    passed_but_missed = [
        a["id"]
        for a in answers
        if a["should_refuse"]
        and not a["not_found"]
        and a["id"] in by_judged
        and question_passes(
            a["type"],
            a["not_found"],
            by_judged[a["id"]]["verdict"],
            by_judged[a["id"]]["premise_rejected"],
        )
    ]
    answer_ids = {a["id"] for a in answers}
    return {
        "by_type": {
            t: _group_scores([a for a in answers if a["type"] == t], by_judged, by_retrieval)
            for t in types
        },
        "overall": _group_scores(answers, by_judged, by_retrieval),
        "refusal": refusal_scores((a["should_refuse"], a["not_found"]) for a in answers),
        "latency": latency_summary([a["latency_ms"] for a in answers]),
        "verdicts": verdict_counts(judged),
        "unanswerable_judge_conflicts": unanswerable_judge_conflicts(judged),
        "passed_but_missed_refusal": passed_but_missed,
        "missing": {
            "answers": sorted({r["id"] for r in judged} - answer_ids),
            "judged": [a["id"] for a in answers if a["id"] not in by_judged],
        },
    }


def format_scores(scores: dict) -> str:
    """A Markdown table for the phase report."""

    def cell(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.2f}"

    lines = [
        "| type | n | hit@5 | MRR | pass | refusal acc. | citation validity |",
        "|---|---|---|---|---|---|---|",
    ]
    rows = [*scores["by_type"].items(), ("overall", scores["overall"])]
    for qtype, s in rows:
        lines.append(
            f"| {qtype} | {s['n']} | {cell(s['hit_at_5'])} | {cell(s['mrr'])} "
            f"| {s['passed']}/{s['judged']} | {cell(s['refusal_accuracy'])} "
            f"| {cell(s['citation_validity'])} ({s['citation_validity_n']}) |"
        )
    lat = scores["latency"]
    lines.append("")
    lines.append(
        f"Latency p50 {cell(lat['p50'])} ms, p95 {cell(lat['p95'])} ms "
        f"({lat['used']} used, {lat['left_out']} unknown left out)."
    )
    return "\n".join(lines)


def retrieval_summary(rows: list[dict]) -> dict[str, dict]:
    """Mean of each retrieval metric per question type."""
    keys = ("hit_at_1", "hit_at_3", "hit_at_5", "reciprocal_rank", "all_facts_at_5")
    out: dict[str, dict] = {}
    for qtype in dict.fromkeys(r["type"] for r in rows):
        group = [r for r in rows if r["type"] == qtype]
        stats = {"n": len(group)}
        for key in keys:
            name = "mrr" if key == "reciprocal_rank" else key
            stats[name] = sum(float(r[key]) for r in group) / len(group)
        diag = [r["diagnostic_hit_at_5"] for r in group if "diagnostic_hit_at_5" in r]
        if diag:
            stats["diagnostic_hit_at_5"] = sum(map(float, diag)) / len(diag)
        out[qtype] = stats
    return out
