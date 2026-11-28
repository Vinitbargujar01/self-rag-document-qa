"""Group 2 live work, tested offline (D-058): the IsSUP and IsUSE grader cases, their runs and
scores, the gate before the demo, and the 12-question demo through the 4.6 graph.
scripts/demo_check.py only wires the real objects."""

from __future__ import annotations

import statistics
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from app.baseline import Retriever
from app.graph.nodes import (
    DraftStatement,
    GeneratedAnswer,
    ResolvedSource,
    SupportDecision,
    UseDecision,
    issup_call_messages,
    isuse_messages,
    resolve_statements,
    support_check,
)
from app.graph.state import initial_state
from app.llm import LLMClient
from app.prompts import GENERATE_VERSION, ISSUP_V2_VERSION, ISSUP_VERSION, ISUSE_VERSION
from app.retrieval.naive import ChunkRecord
from eval.analyze_demo import _pending
from eval.baseline_run import CallSpec, RunReport, _check_live, _Job, _run
from eval.generate_demo import peek, plan_calls, relevant_from_cache
from eval.schema import GoldenQuestion

ROOT = Path(__file__).resolve().parent.parent
ISSUP_CASES = ROOT / "tests" / "graders" / "is_sup.jsonl"
ISUSE_CASES = ROOT / "tests" / "graders" / "is_use.jsonl"
ISSUP_FILE = "phase4_4_issup_cases.jsonl"
ISUSE_FILE = "phase4_6_isuse_cases.jsonl"
DEMO_FILE = "phase4_6_demo.jsonl"

STAGE_MAX_FLASH = 104  # 25 IsSUP + 25 IsUSE + 9 x 6 demo, owner-approved (D-058)
GATE_CORRECT = 20  # of 25, on both case sets, before the demo runs (D-058)
DEMO_WORST_EXTRA = 5  # after a first IsSUP call: 2 x (revise + IsSUP) + IsUSE


class CaseSource(BaseModel):
    model_config = ConfigDict(extra="forbid")
    chunk_id: str
    quote: str


class CaseStatement(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str
    sources: list[CaseSource]


class InlineChunk(BaseModel):
    """Passage text that is not in the corpus (the injection cases)."""

    model_config = ConfigDict(extra="forbid")
    chunk_id: str
    file_name: str
    text: str


class IsSupCase(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    question: str
    statements: list[CaseStatement]
    issup: Literal["fully_supported", "partially_supported", "no_support"]
    unsupported_statements: list[str]
    inline_chunks: list[InlineChunk] = []
    flagged: bool
    flag_reason: str | None = None


def _load(path: Path, model: type[BaseModel]) -> list:
    lines = Path(path).read_text("utf-8").splitlines()
    return [model.model_validate_json(line) for line in lines if line.strip()]


def load_issup_cases(path: Path | str = ISSUP_CASES) -> list[IsSupCase]:
    return _load(path, IsSupCase)


def case_chunks(case: IsSupCase, by_id: dict[str, ChunkRecord]) -> list[ChunkRecord]:
    """The chunks a case cites, in first-cited order: inline ones, else from the corpus."""
    inline = {
        c.chunk_id: ChunkRecord(
            c.chunk_id, "", "", "", c.file_name, 0, c.text, c.text, (), None, None, None
        )
        for c in case.inline_chunks
    }
    ids: Sequence[str] = list(dict.fromkeys(x.chunk_id for s in case.statements for x in s.sources))
    return [inline[i] if i in inline else by_id[i] for i in ids]


class IsUseCase(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    question: str
    answer: str  # a verified-style answer, as IsUSE sees it
    isuse: Literal["useful", "not_useful"]
    flagged: bool
    flag_reason: str | None = None


def load_isuse_cases(path: Path = ISUSE_CASES) -> list[IsUseCase]:
    return _load(path, IsUseCase)


def check_cap(max_flash: int | None) -> None:
    """Group 2 is closed (D-059) and its results are final. The default graph is now the
    full 4.8 graph, whose rewrites and split this runner's worst case does not reserve, so a
    live re-run is refused; the dry run still works (D-062 review fix)."""
    raise ValueError(
        f"stage 4.4-4.6 is closed (D-059): no live re-run (asked for --max-flash {max_flash}); "
        "use --dry-run"
    )


def _prepare(results_dir: Path, name: str, stage: str) -> tuple[Path, RunReport]:
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    return results_dir / name, RunReport(stage)


# ------------------------------------------------------------------------ IsSUP cases


def case_statements(case: IsSupCase) -> list[DraftStatement]:
    return [
        DraftStatement(s.text, [ResolvedSource("C?", x.chunk_id, x.quote, None) for x in s.sources])
        for s in case.statements
    ]


def run_issup_cases(
    cases: list[IsSupCase],
    by_id: dict[str, ChunkRecord],
    *,
    llm: LLMClient,
    results_dir: Path,
    max_requests: int | None,
    dry_run: bool = False,
    prompt: Literal[1, 2] = 1,
    out_name: str = ISSUP_FILE,
) -> RunReport:
    """One support_check per case (the code check passes on every case by construction).
    prompt 2 and out_name are for the D-063 re-check; the defaults are the 4.4 run."""
    _check_live(llm, max_requests, dry_run)
    out, report = _prepare(results_dir, out_name, "issup_cases")
    version = ISSUP_V2_VERSION if prompt == 2 else ISSUP_VERSION
    jobs = []
    for case in _pending(cases, out, report):
        chunks = case_chunks(case, by_id)
        statements = case_statements(case)
        messages = issup_call_messages(case.question, statements, chunks, prompt)

        def call(case=case, chunks=chunks, statements=statements) -> dict:
            result = support_check(case.question, statements, chunks, llm, prompt)
            verified = {s.text for s in result.verified}
            predicted = [f"S{i}" for i, s in enumerate(statements, 1) if s.text not in verified]
            info = result.info
            return {
                "id": case.id,
                "question": case.question,
                "expected_issup": case.issup,
                "expected_unsupported": case.unsupported_statements,
                "flagged": case.flagged,
                "n_statements": len(statements),
                "predicted_issup": result.issup,
                "predicted_unsupported": predicted,
                "model_issup": result.decision.issup if result.decision else None,
                "model_unsupported": result.decision.unsupported_statements
                if result.decision
                else [],
                "unsupported_claims": result.unsupported_claims,
                "reason": result.reason,
                "cached": bool(info and info.cached),
                "input_tokens": info.input_tokens if info else 0,
                "output_tokens": info.output_tokens if info else 0,
            }

        jobs.append(
            _Job(
                case,
                messages or [],
                call,
                needs=[CallSpec("issup", SupportDecision, messages, version)] if messages else [],
            )
        )
    return _run(
        "issup_cases",
        jobs,
        report,
        llm=llm,
        role="issup",
        schema=SupportDecision,
        version=version,
        out=out,
        max_requests=max_requests,
        dry_run=dry_run,
        summary_snapshot=None,
    )


def issup_scores(rows: list[dict]) -> dict:
    def ok(r) -> bool:
        return r["predicted_issup"] == r["expected_issup"] and set(
            r["predicted_unsupported"]
        ) == set(r["expected_unsupported"])

    over = lenient = 0
    for r in rows:
        tags = {f"S{i}" for i in range(1, r["n_statements"] + 1)}
        exp, got = set(r["expected_unsupported"]), set(r["predicted_unsupported"])
        over += len((tags - exp) & got)  # a supported statement rejected
        lenient += len(exp - got)  # an unsupported statement accepted
    unflagged = [r for r in rows if not r["flagged"]]
    return {
        "n": len(rows),
        "correct": sum(ok(r) for r in rows),
        "wrong": [r["id"] for r in rows if not ok(r)],
        "over_strict": over,
        "lenient": lenient,
        "unflagged_n": len(unflagged),
        "unflagged_correct": sum(ok(r) for r in unflagged),
    }


# ------------------------------------------------------------------------ IsUSE cases


def run_isuse_cases(
    cases: list[IsUseCase],
    *,
    llm: LLMClient,
    results_dir: Path,
    max_requests: int | None,
    dry_run: bool = False,
) -> RunReport:
    _check_live(llm, max_requests, dry_run)
    out, report = _prepare(results_dir, ISUSE_FILE, "isuse_cases")
    jobs = []
    for case in _pending(cases, out, report):
        messages = isuse_messages(case.question, case.answer)

        def call(case=case, messages=messages) -> dict:
            decision, info = llm.structured(
                "isuse", UseDecision, messages, ISUSE_VERSION, label="is_use case"
            )
            return {
                "id": case.id,
                "question": case.question,
                "expected_isuse": case.isuse,
                "flagged": case.flagged,
                "predicted_isuse": decision.isuse,
                "reason": decision.reason,
                "cached": info.cached,
                "input_tokens": info.input_tokens,
                "output_tokens": info.output_tokens,
            }

        jobs.append(_Job(case, messages, call))
    return _run(
        "isuse_cases",
        jobs,
        report,
        llm=llm,
        role="isuse",
        schema=UseDecision,
        version=ISUSE_VERSION,
        out=out,
        max_requests=max_requests,
        dry_run=dry_run,
        summary_snapshot=None,
    )


def isuse_scores(rows: list[dict]) -> dict:
    ok = [r["predicted_isuse"] == r["expected_isuse"] for r in rows]
    unflagged = [r for r in rows if not r["flagged"]]
    return {
        "n": len(rows),
        "correct": sum(ok),
        "wrong": [r["id"] for r, good in zip(rows, ok, strict=True) if not good],
        "unflagged_n": len(unflagged),
        "unflagged_correct": sum(r["predicted_isuse"] == r["expected_isuse"] for r in unflagged),
    }


def gate(issup: dict, isuse: dict) -> bool:
    """D-058, fixed before any result: the demo runs only if both case sets ran all 25 and
    each got at least 20 right."""
    return all(s.get("n") == 25 and s.get("correct", 0) >= GATE_CORRECT for s in (issup, isuse))


# ------------------------------------------------------------------------------ demo


def _demo_needs(
    question: str, chunks: list[ChunkRecord], llm: LLMClient
) -> tuple[list[CallSpec], int]:
    """The exact calls up to the first IsSUP call, and the worst-case calls after it."""
    specs = plan_calls(question, chunks, llm)
    generate = next((s for s in specs if s.role == "generator"), None)
    if generate is None:
        return specs, 0  # chat, or no relevant chunk: no generation, so no checks
    drafted = peek(llm, generate)
    if drafted is None:
        return specs, 1 + DEMO_WORST_EXTRA  # the IsSUP call is not known yet either
    relevant = relevant_from_cache(question, chunks, llm) or []
    statements, _ = resolve_statements(drafted, relevant)
    messages = issup_call_messages(question, statements, relevant)
    if messages is None:
        return specs, 0  # nothing passes the code check: no call, the graph stops
    return specs + [CallSpec("issup", SupportDecision, messages, ISSUP_VERSION)], DEMO_WORST_EXTRA


def demo_plan(
    questions, *, retriever: Retriever, k: int, llm: LLMClient, owner_id: str, collection_id: str
) -> dict:
    """For the dry run: uncached calls known exactly, and the worst case after them."""
    exact = worst = 0
    for q in questions:
        chunks = [c for c, _ in retriever.search(owner_id, collection_id, q.question, k)]
        specs, extra = _demo_needs(q.question, chunks, llm)
        exact += sum(peek(llm, s) is None for s in specs)
        worst += extra
    return {"exact": exact, "worst_extra": worst, "total": exact + worst}


def _demo_row(q: GoldenQuestion, out: dict) -> dict:
    trace = out["trace"]
    llm_nodes = {
        "analyze_query",
        "is_relevant",
        "generate_from_context",
        "is_sup",
        "revise_answer",
        "is_use",
    }
    return {
        "id": q.id,
        "type": q.type,
        "question": q.question,
        "intent": out.get("intent"),
        "issup": out.get("issup"),
        "n_statements": len(out.get("statements") or []),
        "n_verified": len(out.get("verified_statements") or []),
        "revise_tries": out.get("revise_tries", 0),
        "unsupported_claims": out.get("unsupported_claims") or [],
        "isuse": out.get("isuse"),
        "use_reason": out.get("use_reason"),
        "confidence": out.get("confidence"),
        "answer": out.get("answer"),
        "llm_calls": out.get("llm_calls", 0),
        "path": [e["node"] for e in trace],
        "trace": trace,
        "cached": sum(bool(e.get("cached")) for e in trace if e["node"] in llm_nodes),
    }


def run_check_demo(
    questions: list[GoldenQuestion],
    *,
    graph,
    llm: LLMClient,
    retriever: Retriever,
    k: int,
    owner_id: str,
    collection_id: str,
    results_dir: Path,
    max_requests: int | None,
    dry_run: bool = False,
    summary_snapshot: Callable[[], object] | None = None,
) -> RunReport:
    """The compiled 4.6 graph on each demo question; the cap counts the worst case."""
    _check_live(llm, max_requests, dry_run)
    out, report = _prepare(results_dir, DEMO_FILE, "check_demo")
    jobs = []
    for q in _pending(questions, out, report):
        chunks = [c for c, _ in retriever.search(owner_id, collection_id, q.question, k)]
        needs, extra = _demo_needs(q.question, chunks, llm)

        def call(q=q) -> dict:
            # Phase 4 ran without history (D-051, D-055); passing it now would add the
            # Phase 5 condense call (D-064), so the closed stage keeps its exact state.
            state = initial_state(q.question, owner_id=owner_id, collection_id=collection_id)
            return _demo_row(q, graph.invoke(state))

        jobs.append(_Job(q, needs[-1].messages, call, needs=needs, worst_extra=extra))
    return _run(
        "check_demo",
        jobs,
        report,
        llm=llm,
        role="generator",
        schema=GeneratedAnswer,
        version=GENERATE_VERSION,
        out=out,
        max_requests=max_requests,
        dry_run=dry_run,
        summary_snapshot=summary_snapshot,
    )


def check_scores(rows: list[dict]) -> dict:
    calls = [r["llm_calls"] for r in rows]
    return {
        "n": len(rows),
        "llm_calls_median": statistics.median(calls) if calls else None,
        "llm_calls_max": max(calls) if calls else None,
        "issup": dict(Counter(r["issup"] for r in rows if r["issup"])),
        "revised": sum(r["revise_tries"] > 0 for r in rows),
        "revise_tries_max": max((r["revise_tries"] for r in rows), default=0),
        "isuse": dict(Counter(r["isuse"] for r in rows if r["isuse"])),
        "confidence": dict(Counter(r["confidence"] for r in rows if r["confidence"])),
        "answer_shown": [r["id"] for r in rows if r["answer"]],
        "no_answer": [r["id"] for r in rows if not r["answer"]],
    }
