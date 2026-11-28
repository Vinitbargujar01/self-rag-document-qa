"""Phase 5 live check (D-064), tested offline: 25 condense cases and their gate, then F01-F04
through the full graph with their golden histories, then a 3-turn conversation through the
chat service (history from our own verified answers). scripts/demo_memory.py only wires the
real objects.

Gate, fixed before any result: at least 23 of 25 cases correct and no leak (a history word
that must not appear in the standalone question). If it fails, the demo does not run.
F05, F06 and F07 are held back (D-048) and never run here (owner, 2026-11-28).
Every graph here is built with condense_on_error="raise": an outage stops the run (D-043).
"""

from __future__ import annotations

import dataclasses
import re
import sqlite3
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from app.graph.nodes import (
    AnalyzeDecision,
    CondenseDecision,
    analyze_messages,
    condense,
    condense_messages,
    missing_tokens,
)
from app.graph.state import initial_state
from app.llm import LLMClient
from app.prompts import ANALYZE_VERSION, CONDENSE_VERSION
from app.storage.db import Database
from eval.baseline_run import CallSpec, RunReport, _check_live, _is_cached, _Job, _run
from eval.group3_demo import LLM_NODES, _demo_row, _pending, _prepare, group3_deps
from eval.metrics import hit_at_k
from eval.schema import Fact, GoldenQuestion

ROOT = Path(__file__).resolve().parent.parent
CASES = ROOT / "tests" / "graders" / "condense.jsonl"
CASES_FILE = "phase5_condense_cases.jsonl"
FOLLOWUP_FILE = "phase5_followups.jsonl"
CONVERSATION_FILE = "phase5_conversation.jsonl"
STAGE_MAX_FLASH = 120  # 25 cases + F01-F04 + 3-turn conversation (D-064)
GATE_CORRECT = 23
FOLLOWUP_IDS = ("F01", "F02", "F03", "F04")  # not the held-back F05-F07 (D-048, D-064)
CALL_NODES = LLM_NODES | {"condense"}

# Our own conversation: the history of M02 and M03 is built from the stored answers.
CONVERSATION = [
    GoldenQuestion(id="M01", type="answerable", question="Who is the CEO of Velmora Dynamics?",
                   expected_answer="Idris Calloway.", fact_ids=[], should_refuse=False),
    GoldenQuestion(id="M02", type="follow_up",
                   question="How many employees did he thank in his letter?",
                   expected_answer="312 employees.", fact_ids=["R-THANKS"], should_refuse=False),
    GoldenQuestion(id="M03", type="follow_up", question="Since when has he been in that role?",
                   expected_answer="Since 2021.", fact_ids=[], should_refuse=False),
]  # fmt: skip


class CondenseCase(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    kind: str
    history: list[tuple[str, str]]
    question: str
    expected_terms: list[str]  # each must appear; "a|b" accepts either (substring, any case)
    forbidden_terms: list[str] = []  # none may appear (whole word, any case): a leak
    flagged: bool = False  # a label a reasonable reader could dispute (owner reviews)
    note: str = ""


def load_condense_cases(path: Path = CASES) -> list[CondenseCase]:
    lines = Path(path).read_text("utf-8").splitlines()
    return [CondenseCase.model_validate_json(line) for line in lines if line.strip()]


def check_cap(max_flash: int | None) -> None:
    if max_flash is None or not 0 <= max_flash <= STAGE_MAX_FLASH:
        raise ValueError(
            f"flash-lite cap must be between 0 and {STAGE_MAX_FLASH} (got {max_flash})"
        )


# ----------------------------------------------------------------- scorer and gate


def _word(term: str, text: str) -> bool:
    return re.search(rf"(?<![\w-]){re.escape(term)}(?![\w-])", text, re.IGNORECASE) is not None


def leaked(case: CondenseCase, standalone: str) -> list[str]:
    return [t for t in case.forbidden_terms if _word(t, standalone)]


def condense_ok(case: CondenseCase, standalone: str | None, max_chars: int) -> bool:
    """Right when every expected term is there, nothing leaked, every name, number and code
    of the question is kept, and the result fits max_chars. None (traced failed) is wrong."""
    if not standalone or len(standalone) > max_chars:
        return False
    low = standalone.casefold()
    expected = all(
        any(alt.casefold() in low for alt in term.split("|")) for term in case.expected_terms
    )
    return (
        expected and not leaked(case, standalone) and not missing_tokens(case.question, standalone)
    )


def condense_scores(rows: list[dict]) -> dict:
    return {
        "n": len(rows),
        "correct": sum(r["correct"] for r in rows),
        "wrong": [r["id"] for r in rows if not r["correct"]],
        "leaks": [r["id"] for r in rows if r["leaked"]],
        "by_kind": dict(Counter(r["kind"] for r in rows if r["correct"])),
    }


def rescore(rows: list[dict], cases: list[CondenseCase], max_chars: int) -> list[dict]:
    """The saved rows scored again against the current labels (0 requests)."""
    by_id = {c.id: c for c in cases}
    out = []
    for r in rows:
        case, standalone = by_id[r["id"]], r.get("standalone")
        out.append({**r, "correct": condense_ok(case, standalone, max_chars),
                    "leaked": leaked(case, standalone or "")})  # fmt: skip
    return out


def gate(scores: dict) -> bool:
    """Fixed before any result (D-064)."""
    return (
        scores.get("n") == 25
        and scores.get("correct", 0) >= GATE_CORRECT
        and not scores.get("leaks")
    )


def run_condense_cases(
    cases: list[CondenseCase],
    *,
    llm: LLMClient,
    results_dir: Path,
    max_requests: int | None,
    dry_run: bool = False,
    max_chars: int = 500,
) -> RunReport:
    """One condense call per case through the node's own step (whitespace, code repair,
    length limit), scored in code."""
    _check_live(llm, max_requests, dry_run)
    out, report = _prepare(results_dir, CASES_FILE, "condense_cases")
    jobs = []
    for case in _pending(cases, out, report):
        messages = condense_messages(case.question, case.history)

        def call(case=case) -> dict:
            state = initial_state(case.question, owner_id="cases", collection_id="cases",
                                  chat_history=list(case.history))  # fmt: skip
            update, entry = condense(state, llm, "raise", max_chars)
            standalone = update.get("standalone_question")
            return {
                "id": case.id, "kind": case.kind, "flagged": case.flagged,
                "question": case.question, "standalone": standalone,
                "decision": entry["decision"], "reason": entry["reason"],
                "correct": condense_ok(case, standalone, max_chars),
                "leaked": leaked(case, standalone or ""), "cached": int(entry["cached"]),
            }  # fmt: skip

        spec = CallSpec("condense", CondenseDecision, messages, CONDENSE_VERSION)
        jobs.append(_Job(case, messages, call, needs=[spec]))
    return _run(
        "condense_cases", jobs, report, llm=llm, role="condense", schema=CondenseDecision,
        version=CONDENSE_VERSION, out=out, max_requests=max_requests, dry_run=dry_run,
        summary_snapshot=None,
    )  # fmt: skip


# -------------------------------------------------------------------------- the demo


def memory_deps(settings, *, llm: LLMClient, retriever, list_documents, overview):
    """The full graph's dependencies, every value from settings; condensing raises on any
    error, so an outage stops the run under D-043."""
    deps = group3_deps(settings, llm=llm, retriever=retriever,
                       list_documents=list_documents, overview=overview)  # fmt: skip
    return dataclasses.replace(
        deps, condense_on_error="raise", condense_max_chars=settings.condense_max_chars
    )


def _history(q: GoldenQuestion) -> list[tuple[str, str]]:
    return [(t.role, t.content) for t in q.history]


def _condense_spec(q: GoldenQuestion) -> CallSpec:
    return CallSpec(
        "condense", CondenseDecision, condense_messages(q.question, _history(q)), CONDENSE_VERSION
    )


def _analyze_spec(q: GoldenQuestion) -> CallSpec:
    return CallSpec("analyze", AnalyzeDecision, analyze_messages(q.question), ANALYZE_VERSION)


def _calls_row(row: dict, trace: list[dict]) -> dict:
    condense_entry = next((e for e in trace if e["node"] == "condense"), None)
    return {
        **row,
        "condense": condense_entry and {k: condense_entry[k] for k in ("decision", "reason")},
        "cached": sum(bool(e.get("cached")) for e in trace if e["node"] in CALL_NODES),
    }


def run_followups(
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
) -> RunReport:
    """F01-F04 with their golden histories. Only the condense call is known in advance; the
    rest of each question is reserved as its worst case (the cap is never passed)."""
    _check_live(llm, max_requests, dry_run)
    out, report = _prepare(results_dir, FOLLOWUP_FILE, "followups")
    jobs = []
    for q in _pending(questions, out, report):
        spec = _condense_spec(q)

        def call(q=q) -> dict:
            state = initial_state(q.question, owner_id=owner_id, collection_id=collection_id,
                                  chat_history=_history(q))  # fmt: skip
            result = graph.invoke(state, {"recursion_limit": 50})
            row = {**_demo_row(q, result), "standalone_question": result.get("standalone_question")}
            return _calls_row(row, result["trace"])

        jobs.append(_Job(q, spec.messages, call, needs=[spec], worst_extra=max_llm_calls - 1))
    return _run(
        "followups", jobs, report, llm=llm, role="condense", schema=CondenseDecision,
        version=CONDENSE_VERSION, out=out, max_requests=max_requests, dry_run=dry_run,
        summary_snapshot=summary_snapshot,
    )  # fmt: skip


def run_conversation(
    turns: list[GoldenQuestion],
    *,
    chats,
    llm: LLMClient,
    owner_id: str,
    collection_id: str,
    results_dir: Path,
    max_requests: int | None,
    max_llm_calls: int,
    dry_run: bool = False,
    summary_snapshot: Callable[[], object] | None = None,
) -> RunReport:
    """One conversation through the chat service. The first turn has no history (its analyze
    call is known); later turns depend on earlier answers, so nothing of them is known in
    advance: each reserves the whole call limit."""
    _check_live(llm, max_requests, dry_run)
    out, report = _prepare(results_dir, CONVERSATION_FILE, "conversation")
    pending = _pending(turns, out, report)
    if report.already_done and pending:  # the history was in a throwaway database
        report.skipped = [q.id for q in pending]
        report.error = (
            f"the conversation cannot resume (its history is gone with the temporary chat "
            f"database); move {CONVERSATION_FILE} aside to run all {len(turns)} turns again"
        )
        return report
    conv: list[str] = []
    jobs = []
    for i, q in enumerate(pending):
        needs = [_analyze_spec(q)] if i == 0 else []

        def call(q=q) -> dict:
            if not conv:
                conv.append(chats.start(owner_id, collection_id, q.question))
            reply = chats.ask(owner_id, conv[0], q.question)
            row = {"id": q.id, "question": q.question, "expected_answer": q.expected_answer,
                   "standalone_question": reply.standalone_question,
                   "answer_kind": reply.answer_kind, "confidence": reply.confidence,
                   "answer": reply.answer, "citations": reply.citations,
                   "llm_calls": reply.llm_calls, "path": [e["node"] for e in reply.trace],
                   "trace": reply.trace}  # fmt: skip
            return _calls_row(row, reply.trace)

        extra = max_llm_calls - len(needs)
        messages = needs[0].messages if needs else []
        jobs.append(_Job(q, messages, call, needs=needs, worst_extra=extra))
    return _run(
        "conversation", jobs, report, llm=llm, role="analyze", schema=AnalyzeDecision,
        version=ANALYZE_VERSION, out=out, max_requests=max_requests, dry_run=dry_run,
        summary_snapshot=summary_snapshot,
    )  # fmt: skip


# ------------------------------------------------------------------------ dry run


def plan_counts(
    cases: list[CondenseCase],
    followups: list[GoldenQuestion],
    conversation: list[GoldenQuestion],
    *,
    llm: LLMClient,
    max_llm_calls: int,
) -> dict:
    """minimum: uncached calls known in advance (each case's condense call, each follow-up's
    condense call, the first conversation turn's analyze call). reservation: the minimum
    plus every job's worst-case extra (what the cap check reserves)."""
    known = [CallSpec("condense", CondenseDecision, condense_messages(c.question, c.history),
                      CONDENSE_VERSION) for c in cases]  # fmt: skip
    known += [_condense_spec(q) for q in followups]
    known += [_analyze_spec(q) for q in conversation[:1]]
    minimum = sum(not _is_cached(llm, s.role, s.schema, s.messages, s.version) for s in known)
    extra = (max_llm_calls - 1) * (len(followups) + min(1, len(conversation)))
    extra += max_llm_calls * max(0, len(conversation) - 1)
    return {"minimum": minimum, "reservation": minimum + extra}


def dry_run_verdict(*, minimum: int, reservation: int, cap: int) -> tuple[list[str], int]:
    """Both numbers are information (owner, 2026-11-28); only a minimum above the cap stops."""
    lines = [
        f"flash-lite: minimum known calls {minimum}, reservation (worst case) {reservation}, "
        f"cap {cap}",
        "the reservation may be above the cap: a live run stops before any job whose "
        "reservation does not fit",
    ]
    if minimum > cap:
        lines.append("STOP: minimum known calls above the cap")
        return lines, 1
    return lines, 0


# ------------------------------------------------------------------------- results


def followup_hits(
    rows: list[dict],
    *,
    search: Callable[[str], Sequence],
    facts_for: Callable[[str], list[Fact]],
    k: int = 5,
) -> dict:
    """hit@k of each follow-up searched with its stored standalone question and with the
    typed question, on the same retriever (0 requests)."""
    standalone_hits, typed_hits, ids = 0, 0, []
    for r in rows:
        facts = facts_for(r["id"])
        standalone = r.get("standalone_question") or r["question"]
        if hit_at_k(list(search(standalone)), facts, k):
            standalone_hits += 1
            ids.append(r["id"])
        typed_hits += hit_at_k(list(search(r["question"])), facts, k)
    return {"n": len(rows), "standalone_hits": standalone_hits, "typed_hits": typed_hits,
            "hit_ids": ids}  # fmt: skip


def chat_database(folder: Path, source: sqlite3.Connection, owner_id: str, cid: str) -> Database:
    """A throwaway chat database holding a copy of the demo collection's row (foreign keys
    are on, D-064); the real storage is only read."""
    row = source.execute(
        "SELECT * FROM collections WHERE id = ? AND owner_id = ?", (cid, owner_id)
    ).fetchone()
    if row is None:
        raise LookupError(f"no collection {cid!r} for owner {owner_id!r}")
    db = Database(Path(folder) / "chats.sqlite")
    cols = list(row.keys())
    with db.tx() as con:
        con.execute(
            f"INSERT INTO collections ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
            tuple(row),
        )
    return db
