"""Phase 4 follow-up live checks (D-062), tested offline: generate-2 on 6 premise and 2
regular cases, the revision loop on 3 prepared answers, 10 fresh rewrite cases, then T04 and
T07 through the full graph. scripts/demo_followup.py only wires the real objects.

Adoption rule, fixed before any result: generate-2 stays the default (setting
generate_prompt = 2) only if at least 5 of 6 premise cases and both regular cases are right
and T04 is still a verified answer; otherwise the setting goes back to 1.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict

from app.baseline import format_locator
from app.graph.nodes import (
    DraftStatement,
    GeneratedAnswer,
    ResolvedSource,
    SupportDecision,
    code_check,
    generate_messages,
    is_sup,
    issup_call_messages,
    resolve_statements,
    revise_answer,
)
from app.graph.state import initial_state
from app.llm import LLMClient
from app.prompts import GENERATE_V2_VERSION, ISSUP_VERSION
from app.retrieval.naive import ChunkRecord
from eval.analyze_demo import _pending
from eval.baseline_run import CallSpec, RunReport, _check_live, _Job, _run

ROOT = Path(__file__).resolve().parent.parent
GRADERS = ROOT / "tests" / "graders"
GEN_CASES = GRADERS / "generate_premise.jsonl"
REVISE_CASES = GRADERS / "revise_live.jsonl"
FRESH_REWRITE_CASES = GRADERS / "rewrite_question_fresh.jsonl"
GEN_FILE = "followup_gen_cases.jsonl"
REVISE_FILE = "followup_revise_cases.jsonl"
REWRITE_FILE = "followup_rewrite_cases.jsonl"
DEMO_FILE = "followup_demo.jsonl"
DEMO_IDS = ("T04", "T07")  # T04 first: it is cheap, so T07 still fits the cap's reservation

STAGE_MAX_FLASH = 60  # 8 generate + 15 revise worst + 10 rewrite + demo (D-062)
REVISE_WORST_EXTRA = 4  # after the first IsSUP: 2 x (revise + IsSUP)


class GenCase(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    kind: str  # premise | regular
    question: str
    chunk_ids: list[str]
    expect_any: list[str]


class CaseSource(BaseModel):
    model_config = ConfigDict(extra="forbid")
    chunk_id: str
    quote: str


class CaseStatement(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str
    sources: list[CaseSource]


class ReviseCase(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    question: str
    chunk_ids: list[str]
    statements: list[CaseStatement]
    keep: str  # a fact the final answer must still contain
    forbidden: str  # the unsupported claim that must be gone


def _load(path: Path, model: type[BaseModel]) -> list:
    return [model.model_validate_json(x) for x in Path(path).read_text("utf-8").splitlines()
            if x.strip()]  # fmt: skip


def load_gen_cases(path: Path = GEN_CASES) -> list[GenCase]:
    return _load(path, GenCase)


def load_revise_cases(path: Path = REVISE_CASES) -> list[ReviseCase]:
    return _load(path, ReviseCase)


def check_cap(max_flash: int | None) -> None:
    if max_flash is None or not 0 <= max_flash <= STAGE_MAX_FLASH:
        raise ValueError(
            f"flash-lite cap must be between 0 and {STAGE_MAX_FLASH} (got {max_flash})"
        )


def _prepare(results_dir: Path, name: str, stage: str) -> tuple[Path, RunReport]:
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    return results_dir / name, RunReport(stage)


def adopt_generate_v2(
    *, premise_correct: int, premise_n: int, regular_correct: int, regular_n: int,
    t04_verified: bool,
) -> bool:  # fmt: skip
    """D-062, fixed before any result."""
    return (
        premise_n == 6
        and premise_correct >= 5
        and regular_n == 2
        and regular_correct == regular_n
        and t04_verified
    )


# ----------------------------------------------------------------- generate-2 cases


def gen_ok(passing_texts: list[str], expect_any: list[str]) -> bool:
    """At least one statement that passed the code check states an expected phrase."""
    return any(p.casefold() in t.casefold() for t in passing_texts for p in expect_any)


def run_gen_cases(
    cases: list[GenCase],
    by_id: dict[str, ChunkRecord],
    *,
    llm: LLMClient,
    results_dir: Path,
    max_requests: int | None,
    dry_run: bool = False,
) -> RunReport:
    """One generate-2 call per case; the answer is checked in code (rule 17)."""
    _check_live(llm, max_requests, dry_run)
    out, report = _prepare(results_dir, GEN_FILE, "gen_cases")
    jobs = []
    for case in _pending(cases, out, report):
        chunks = [by_id[c] for c in case.chunk_ids]
        messages = generate_messages(case.question, chunks, 2)

        def call(case=case, chunks=chunks, messages=messages) -> dict:
            drafted, info = llm.structured(
                "generator", GeneratedAnswer, messages, GENERATE_V2_VERSION,
                label="generate case",
            )  # fmt: skip
            statements, _ = resolve_statements(drafted, chunks)
            passing = [s.text for s in code_check(statements, chunks) if s is not None]
            return {
                "id": case.id,
                "kind": case.kind,
                "question": case.question,
                "statements": [s.text for s in statements],
                "passing": passing,
                "not_covered": drafted.not_covered,
                "correct": gen_ok(passing, case.expect_any),
                "cached": info.cached,
            }

        jobs.append(_Job(case, messages, call))
    return _run(
        "gen_cases", jobs, report, llm=llm, role="generator", schema=GeneratedAnswer,
        version=GENERATE_V2_VERSION, out=out, max_requests=max_requests, dry_run=dry_run,
        summary_snapshot=None,
    )  # fmt: skip


def gen_scores(rows: list[dict]) -> dict:
    out = {}
    for kind in ("premise", "regular"):
        part = [r for r in rows if r["kind"] == kind]
        out[kind] = {"n": len(part), "correct": sum(r["correct"] for r in part),
                     "wrong": [r["id"] for r in part if not r["correct"]]}  # fmt: skip
    return out


# --------------------------------------------------------------- revision loop live


def case_statements(case: ReviseCase, by_id: dict[str, ChunkRecord]) -> list[DraftStatement]:
    return [
        DraftStatement(s.text, [
            ResolvedSource(f"C{case.chunk_ids.index(x.chunk_id) + 1}", x.chunk_id, x.quote,
                           format_locator(by_id[x.chunk_id]))
            for x in s.sources
        ])
        for s in case.statements
    ]  # fmt: skip


def revise_ok(row: dict) -> bool:
    answer = row.get("answer") or ""
    return (
        row["revise_tries"] >= 1
        and row["keep"].casefold() in answer.casefold()
        and row["forbidden"].casefold() not in answer.casefold()
    )


def _merge(state: dict, update: dict) -> dict:
    trace = state.get("trace", []) + update.get("trace", [])
    return {**state, **update, "trace": trace}


def run_revise_cases(
    cases: list[ReviseCase],
    by_id: dict[str, ChunkRecord],
    *,
    llm: LLMClient,
    results_dir: Path,
    max_requests: int | None,
    dry_run: bool = False,
    max_revisions: int = 2,
) -> RunReport:
    """is_sup -> revise_answer -> is_sup, as the graph runs them (rule 5, D-058)."""
    _check_live(llm, max_requests, dry_run)
    out, report = _prepare(results_dir, REVISE_FILE, "revise_cases")
    jobs = []
    for case in _pending(cases, out, report):
        chunks = [by_id[c] for c in case.chunk_ids]
        statements = case_statements(case, by_id)
        messages = issup_call_messages(case.question, statements, chunks) or []

        def call(case=case, chunks=chunks, statements=statements) -> dict:
            state = {**initial_state(case.question, owner_id="local", collection_id="case"),
                     "docs": chunks, "relevant_docs": chunks, "statements": statements,
                     "not_covered": [], "llm_calls": 0}  # fmt: skip
            state = _merge(state, is_sup(state, llm=llm))
            while (state["issup"] == "partially_supported"
                   and state.get("revise_tries", 0) < max_revisions):  # fmt: skip
                state = _merge(state, revise_answer(state, llm=llm))
                state = _merge(state, is_sup(state, llm=llm))
            trace = state["trace"]
            row = {
                "id": case.id,
                "question": case.question,
                "issup": state["issup"],
                "revise_tries": state.get("revise_tries", 0),
                "answer": state.get("answer"),
                "unsupported_claims": state.get("unsupported_claims") or [],
                "keep": case.keep,
                "forbidden": case.forbidden,
                "path": [e["node"] for e in trace],
                "llm_calls": state["llm_calls"],
                "cached": sum(bool(e.get("cached")) for e in trace),
            }
            return {**row, "correct": revise_ok(row)}

        needs = [CallSpec("issup", SupportDecision, messages, ISSUP_VERSION)] if messages else []
        jobs.append(_Job(case, messages, call, needs=needs, worst_extra=REVISE_WORST_EXTRA))
    return _run(
        "revise_cases", jobs, report, llm=llm, role="issup", schema=SupportDecision,
        version=ISSUP_VERSION, out=out, max_requests=max_requests, dry_run=dry_run,
        summary_snapshot=None,
    )  # fmt: skip


def revise_scores(rows: list[dict]) -> dict:
    return {
        "n": len(rows),
        "correct": sum(r["correct"] for r in rows),
        "revised": sum(r["revise_tries"] > 0 for r in rows),
        "wrong": [r["id"] for r in rows if not r["correct"]],
    }
