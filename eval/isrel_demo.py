"""Stage 4.2 live work, tested offline (D-052): the 25 IsREL grader cases in both modes (the
D-023 experiment) and the 12-question demo (D-048). scripts/demo_isrel.py only wires the real
objects.

- (a) batched, flash-lite: one call per question group (6 requests);
- (b) per chunk, gemma-4-26b-a4b-it, no thinking setting: one call per case (25 requests);
  a parse failure is a result row, and the run stops at the 2nd one (owner decision 3);
- demo: the compiled 4.2 graph, batched; analyze calls come from the 4.1 cache.
"""

from __future__ import annotations

import statistics
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from app.baseline import Retriever
from app.graph.nodes import (
    AnalyzeDecision,
    BatchRelevance,
    ChunkRelevance,
    analyze_messages,
    grade_batched,
    grade_chunk,
    isrel_batch_messages,
    isrel_chunk_messages,
)
from app.graph.state import initial_state
from app.llm import LLMClient, Messages, estimate_tokens
from app.prompts import ANALYZE_VERSION, ISREL_BATCH_VERSION, ISREL_CHUNK_VERSION
from app.retrieval.naive import ChunkRecord
from eval.analyze_demo import _pending
from eval.baseline_run import CallSpec, RunReport, _check_live, _Job, _run
from eval.metrics import locator_matches
from eval.schema import Fact, GoldenQuestion

ROOT = Path(__file__).resolve().parent.parent
CASES_PATH = ROOT / "tests" / "graders" / "is_relevant.jsonl"
BATCHED_FILE = "phase4_2_isrel_batched.jsonl"
PER_CHUNK_FILE = "phase4_2_isrel_per_chunk.jsonl"
DEMO_FILE = "phase4_2_demo.jsonl"

# Owner-approved stage maxima (D-052): 30 flash-lite, 45 Gemma (25 IsREL + 20 judge).
STAGE_MAX_FLASH = 30
STAGE_MAX_GEMMA = 45
D023_GEMMA_MODEL = "gemma-4-26b-a4b-it"
PER_CHUNK_PARSE_LIMIT = 2  # the 2nd parse failure already fails the 24-of-25 rule
N_CASES = 25


class IsRelCase(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    group: str
    question: str
    chunk_id: str
    is_relevant: bool
    reason: str


@dataclass
class CaseGroup:
    id: str
    question: str
    cases: list[IsRelCase]


def load_cases(path: Path = CASES_PATH) -> list[IsRelCase]:
    lines = Path(path).read_text("utf-8").splitlines()
    return [IsRelCase.model_validate_json(line) for line in lines if line.strip()]


def group_cases(cases: list[IsRelCase]) -> list[CaseGroup]:
    groups: dict[str, CaseGroup] = {}
    for c in cases:
        groups.setdefault(c.group, CaseGroup(c.group, c.question, [])).cases.append(c)
    return list(groups.values())


def check_chunks(cases: list[IsRelCase], chunks_by_id: dict[str, ChunkRecord]) -> None:
    missing = [c.id for c in cases if c.chunk_id not in chunks_by_id]
    if missing:
        raise KeyError(f"cases whose chunk is not in the index: {', '.join(missing)}")


def check_caps(max_flash: int | None, max_gemma: int | None) -> None:
    """A live 4.2 run needs both caps, each at most the approved stage maximum."""
    for name, cap, top in (
        ("flash-lite", max_flash, STAGE_MAX_FLASH),
        ("Gemma", max_gemma, STAGE_MAX_GEMMA),
    ):
        if cap is None or not 0 <= cap <= top:
            raise ValueError(f"{name} cap must be between 0 and {top} (got {cap})")


def _prepare(results_dir: Path, name: str, stage: str) -> tuple[Path, RunReport]:
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    return results_dir / name, RunReport(stage)


def _call_fields(info) -> dict:
    return {
        "cached": info.cached,
        "input_tokens": info.input_tokens,
        "output_tokens": info.output_tokens,
        "latency_ms": None if info.cached else round(info.duration_ms),
    }


# ---------------------------------------------------------------- (a) batched cases


def run_cases_batched(
    cases: list[IsRelCase],
    chunks_by_id: dict[str, ChunkRecord],
    *,
    llm: LLMClient,
    results_dir: Path,
    max_requests: int | None,
    dry_run: bool = False,
) -> RunReport:
    """One batched call per question group; one row per group with a decision per pair."""
    _check_live(llm, max_requests, dry_run)
    check_chunks(cases, chunks_by_id)
    out, report = _prepare(results_dir, BATCHED_FILE, "isrel_batched")
    jobs = []
    for g in _pending(group_cases(cases), out, report):
        chunks = [chunks_by_id[c.chunk_id] for c in g.cases]

        def call(g=g, chunks=chunks) -> dict:
            grade = grade_batched(g.question, chunks, llm)
            tags = [f"C{i}" for i in range(1, len(g.cases) + 1)]
            bad = set(grade.missing) | set(grade.duplicate)
            pairs = [
                {
                    "case": c.id,
                    "chunk_id": c.chunk_id,
                    "label": c.is_relevant,
                    "predicted": flag,
                    "parse_ok": tag not in bad,
                }
                for c, flag, tag in zip(g.cases, grade.flags, tags, strict=True)
            ]
            by_tag = dict(zip(tags, (c.id for c in g.cases), strict=True))
            return {
                "id": g.id,
                "mode": "batched",
                "model": llm.model_for("isrel"),
                "question": g.question,
                "pairs": pairs,
                "missing": [by_tag[t] for t in grade.missing],
                "unknown": grade.unknown,
                "duplicate": [by_tag[t] for t in grade.duplicate],
                "parse_ok": grade.parse_ok,
                **_call_fields(grade.info),
            }

        jobs.append(_Job(g, isrel_batch_messages(g.question, chunks), call))
    return _run(
        "isrel_batched",
        jobs,
        report,
        llm=llm,
        role="isrel",
        schema=BatchRelevance,
        version=ISREL_BATCH_VERSION,
        out=out,
        max_requests=max_requests,
        dry_run=dry_run,
        summary_snapshot=None,
    )


# -------------------------------------------------------------- (b) per-chunk cases


def run_cases_per_chunk(
    cases: list[IsRelCase],
    chunks_by_id: dict[str, ChunkRecord],
    *,
    llm: LLMClient,
    results_dir: Path,
    max_requests: int | None,
    dry_run: bool = False,
) -> RunReport:
    """One per-chunk call per case. A parse failure is a result row (predicted None); the
    run stops at the PER_CHUNK_PARSE_LIMIT-th one (owner decision 3, D-052)."""
    _check_live(llm, max_requests, dry_run)
    check_chunks(cases, chunks_by_id)
    out, report = _prepare(results_dir, PER_CHUNK_FILE, "isrel_per_chunk")
    jobs = []
    for c in _pending(cases, out, report):
        chunk = chunks_by_id[c.chunk_id]
        base = {
            "id": c.id,
            "mode": "per_chunk",
            "model": llm.model_for("isrel"),
            "group": c.group,
            "chunk_id": c.chunk_id,
            "label": c.is_relevant,
        }

        def call(c=c, chunk=chunk, base=base) -> dict:
            flag, info = grade_chunk(c.question, chunk, llm)
            return {**base, "predicted": flag, "parse_ok": True, **_call_fields(info)}

        def failed(exc, base=base) -> dict:
            return {
                **base,
                "predicted": None,
                "parse_ok": False,
                "error": str(exc)[:300],
                "cached": False,
            }

        jobs.append(_Job(c, isrel_chunk_messages(c.question, chunk), call, on_parse_failure=failed))
    return _run(
        "isrel_per_chunk",
        jobs,
        report,
        llm=llm,
        role="isrel",
        schema=ChunkRelevance,
        version=ISREL_CHUNK_VERSION,
        out=out,
        max_requests=max_requests,
        dry_run=dry_run,
        summary_snapshot=None,
        parse_failure_limit=PER_CHUNK_PARSE_LIMIT,
    )


# ------------------------------------------------------------------------- scores


def flat_pairs(rows: list[dict]) -> list[dict]:
    """One {case, label, predicted, parse_ok} per graded pair, for either mode."""
    out: list[dict] = []
    for r in rows:
        if r["mode"] == "batched":
            out += [
                {k: p[k] for k in ("case", "label", "predicted", "parse_ok")} for p in r["pairs"]
            ]
        else:
            out.append(
                {
                    "case": r["id"],
                    "label": r["label"],
                    "predicted": r["predicted"],
                    "parse_ok": r["parse_ok"],
                }
            )
    return out


def isrel_scores(pairs: list[dict]) -> dict:
    """An unparsed per-chunk pair (predicted None) counts as wrong. A batched pair left out
    is predicted relevant (D-052) and counted as a parse failure."""
    n = len(pairs)
    correct = sum(p["predicted"] is not None and p["predicted"] == p["label"] for p in pairs)
    relevant = sum(p["label"] for p in pairs)
    found = sum(p["label"] and p["predicted"] is True for p in pairs)
    return {
        "n": n,
        "parsed": sum(p["parse_ok"] for p in pairs),
        "parse_rate": sum(p["parse_ok"] for p in pairs) / n if n else None,
        "correct": correct,
        "accuracy": correct / n if n else None,
        "relevant": relevant,
        "relevant_found": found,
        "recall": found / relevant if relevant else None,
        "false_positives": sum(not p["label"] and p["predicted"] is True for p in pairs),
        "wrong": [
            p["case"] for p in pairs if p["predicted"] is None or p["predicted"] != p["label"]
        ],
    }


def d023_decision(a: dict, b: dict) -> dict:
    """D-023 as approved (D-052): per-chunk Gemma (b) replaces batched flash-lite (a) only if
    both ran all 25 cases, (b) parsed at least 24 of 25, its accuracy is strictly higher, and
    its recall of relevant chunks is not lower."""
    checks = {
        "both_complete": a["n"] == N_CASES and b["n"] == N_CASES,
        "b_parses_24_of_25": b["parsed"] >= 24,
        "b_more_accurate": (b["accuracy"] or 0) > (a["accuracy"] or 0),
        "b_recall_not_lower": (b["recall"] or 0) >= (a["recall"] or 0),
    }
    return {"adopt_per_chunk_gemma": all(checks.values()), "checks": checks}


def tpm_plan(message_lists: list[Messages], rpm: int, tpm: int) -> dict:
    """What the rate limiter will charge (app/llm.py estimate_tokens) for these calls, and the
    largest total of any `rpm` calls in a row: the most that can land in one 60 s window.
    Above `tpm`, the limiter waits instead of sending (D-021)."""
    est = [estimate_tokens(m) for m in message_lists]
    w = max(1, min(rpm, len(est)))
    peak = max((sum(est[i : i + w]) for i in range(len(est) - w + 1)), default=0)
    return {
        "calls": len(est),
        "max_call_tokens": max(est, default=0),
        "total_tokens": sum(est),
        "peak_window_tokens": peak,
        "rpm": rpm,
        "limit": tpm,
        "limiter_waits": peak > tpm,
    }


# --------------------------------------------------------------------------- demo


def _demo_row(q: GoldenQuestion, out: dict, facts: list[Fact]) -> dict:
    trace = out["trace"]
    docs, relevant = out.get("docs") or [], out.get("relevant_docs") or []
    fact_ids = [c.chunk_id for c in docs if any(locator_matches(c, f) for f in facts)]
    kept = [c.chunk_id for c in relevant if c.chunk_id in fact_ids]
    graded = next((e for e in trace if e["node"] == "is_relevant"), None)
    return {
        "id": q.id,
        "type": q.type,
        "question": q.question,
        "intent": out.get("intent"),
        "chunk_ids": [c.chunk_id for c in docs],
        "relevant_ids": [c.chunk_id for c in relevant],
        "n_relevant": len(relevant) if graded else None,
        "fact_chunk_ids": fact_ids,
        "evidence_retrieved": bool(fact_ids),
        "fact_kept": bool(kept) if fact_ids else None,
        "isrel_parse_ok": graded is not None and "parse failure" not in graded["reason"],
        "llm_calls": out.get("llm_calls", 0),
        "path": [e["node"] for e in trace],
        "trace": trace,
        "cached": sum(
            bool(e.get("cached")) for e in trace if e["node"] in ("analyze_query", "is_relevant")
        ),
    }


def run_demo(
    questions: list[GoldenQuestion],
    *,
    graph,
    llm: LLMClient,
    retriever: Retriever,
    k: int,
    facts_by_id: dict[str, Fact],
    owner_id: str,
    collection_id: str,
    results_dir: Path,
    max_requests: int | None,
    dry_run: bool = False,
    summary_snapshot: Callable[[], object] | None = None,
) -> RunReport:
    """The compiled 4.2 graph (batched grading) on each demo question. Retrieval is local and
    deterministic, so it is run first to know the IsREL prompt: the dry run and the cap then
    count both calls of every question (analyze + IsREL) exactly."""
    _check_live(llm, max_requests, dry_run)
    out, report = _prepare(results_dir, DEMO_FILE, "isrel_demo")
    jobs = []
    for q in _pending(questions, out, report):
        chunks = [c for c, _ in retriever.search(owner_id, collection_id, q.question, k)]
        needs = [
            CallSpec("analyze", AnalyzeDecision, analyze_messages(q.question), ANALYZE_VERSION),
            CallSpec(
                "isrel",
                BatchRelevance,
                isrel_batch_messages(q.question, chunks),
                ISREL_BATCH_VERSION,
            ),
        ]
        facts = [facts_by_id[f] for f in q.fact_ids if f in facts_by_id]

        def call(q=q, facts=facts) -> dict:
            # Phase 4 ran without history (D-051, D-055); passing it now would add the
            # Phase 5 condense call (D-064), so the closed stage keeps its exact state.
            state = initial_state(q.question, owner_id=owner_id, collection_id=collection_id)
            return _demo_row(q, graph.invoke(state), facts)

        jobs.append(_Job(q, needs[0].messages, call, needs=needs))
    return _run(
        "isrel_demo",
        jobs,
        report,
        llm=llm,
        role="isrel",
        schema=BatchRelevance,
        version=ISREL_BATCH_VERSION,
        out=out,
        max_requests=max_requests,
        dry_run=dry_run,
        summary_snapshot=summary_snapshot,
    )


def demo_scores(rows: list[dict]) -> dict:
    calls = [r["llm_calls"] for r in rows]
    graded = [r for r in rows if r["n_relevant"] is not None]
    return {
        "n": len(rows),
        "llm_calls_median": statistics.median(calls) if calls else None,
        "llm_calls_max": max(calls) if calls else None,
        "zero_relevant": sum(r["n_relevant"] == 0 for r in graded),
        "mean_relevant": statistics.mean(r["n_relevant"] for r in graded) if graded else None,
        "evidence_retrieved": sum(r["evidence_retrieved"] for r in rows),
        "evidence_kept": sum(r["fact_kept"] is True for r in rows),
        "evidence_dropped": [r["id"] for r in rows if r["fact_kept"] is False],
        "isrel_parse_failures": [r["id"] for r in graded if not r["isrel_parse_ok"]],
        "relevant_on_unanswerable": {
            r["id"]: r["n_relevant"] for r in graded if r["type"] == "unanswerable"
        },
    }
