"""Phase 7 (D-069): the evaluation. Arms are graph setups over the read-only benchmark
storage; each arm has an answer stage (Gemini), a judge stage (judge-1, Gemini) and a
retrieval stage (0 requests). Naive RAG is the stored Phase 2 baseline.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from app.graph.build import GraphDeps
from app.retrieval.build import build_retriever
from app.retrieval.context import make_context_builder
from app.retrieval.naive import ChunkRecord
from eval.group3_demo import group3_deps
from eval.schema import GoldenQuestion

ROOT = Path(__file__).resolve().parent.parent
HOLDOUT = ROOT / "eval" / "holdout.json"
RESULTS = ROOT / "eval" / "results" / "phase7"


@dataclass(frozen=True)
class Arm:
    name: str
    retrieval_mode: Literal["vector", "hybrid"]
    context: bool  # neighbor expansion + context budget (D-046, D-068)
    max_revisions: int
    max_rewrites: int
    subset: bool  # True: the 30 subset questions only


ARMS: dict[str, Arm] = {
    a.name: a
    for a in (
        Arm("selfrag_vector", "vector", False, 2, 2, False),
        Arm("selfrag_full", "hybrid", True, 2, 2, False),
        Arm("abl_no_context", "hybrid", False, 2, 2, True),
        Arm("abl_no_revision", "hybrid", True, 0, 2, True),
        Arm("abl_no_rewrite", "hybrid", True, 2, 0, True),
    )
}


def _subset_ids(path: Path = HOLDOUT) -> tuple[str, ...]:
    stored = json.loads(path.read_text("utf-8"))
    return tuple(i for part in ("holdout", "demo") for ids in stored[part].values() for i in ids)


def held_back_ids(path: Path = HOLDOUT) -> set[str]:
    stored = json.loads(path.read_text("utf-8"))
    return {i for ids in stored["holdout"].values() for i in ids}


def _golden_order(ids: Sequence[str]) -> tuple[str, ...]:
    from app.config import get_settings
    from eval.schema import load_golden

    wanted = set(ids)
    return tuple(q.id for q in load_golden(get_settings().golden_path) if q.id in wanted)


SUBSET_IDS: tuple[str, ...] = _golden_order(_subset_ids())


def arm_questions(arm: Arm, golden: list[GoldenQuestion]) -> list[GoldenQuestion]:
    return [q for q in golden if q.id in SUBSET_IDS] if arm.subset else list(golden)


def arm_config(deps: GraphDeps) -> dict:
    """What distinguishes the arms (the ablation test compares these, not the objects)."""
    return {
        "retriever": type(deps.retriever).__name__,
        "context": deps.context is not None,
        "max_revisions": deps.max_revisions,
        "max_rewrites": deps.max_rewrites,
    }


def arm_deps(
    arm: Arm,
    settings,
    *,
    llm,
    vector,
    keyword,
    records: Sequence[ChunkRecord],
    list_documents,
    overview,
    count_tokens: Callable[[str], int],
) -> GraphDeps:
    """group3_deps with the arm's retrieval mode, caps and context. The context builder is
    D-068's make_context_builder over records loaded read-only (never storage/ writes)."""
    retriever = build_retriever(
        settings.model_copy(update={"retrieval_mode": arm.retrieval_mode}), vector, keyword
    )
    deps = group3_deps(settings, llm=llm, retriever=retriever,
                       list_documents=list_documents, overview=overview)  # fmt: skip
    context = None
    if arm.context:
        chunks = list(records)
        context = make_context_builder(
            neighbor_expansion=settings.neighbor_expansion,
            window=settings.neighbor_window,
            context_budget=settings.context_budget,
            budget_tokens=settings.context_budget_tokens,
            load_chunks=lambda owner_id, collection_id: [
                c for c in chunks if c.owner_id == owner_id and c.collection_id == collection_id
            ],
            count_tokens=count_tokens,
        )
    return dataclasses.replace(
        deps, max_revisions=arm.max_revisions, max_rewrites=arm.max_rewrites, context=context
    )


# ------------------------------------------------------------------ the answer stage

ANSWERS = "answers.jsonl"
JUDGED = "judged.jsonl"
JUDGED_REPLACED_TRAPS = "judged_replaced_traps.jsonl"
RETRIEVAL = "retrieval.jsonl"
FAILURES = "failures.jsonl"


def pass_union(states: Sequence[dict]) -> set[str]:
    """Every chunk any pass of the question was given (D-060: the shown pass may be an
    earlier one than the last)."""
    return {c.chunk_id for st in states for c in st.get("relevant_docs") or []}


def citation_rows(verified, lookup, owner_id: str, context_ids: set[str]) -> list[dict]:
    """One row per (chunk, quote) of the shown statements: quote in the chunk's text, chunk
    in the question's context. A chunk the lookup can't find is a failed citation."""
    from app.textnorm import quote_in_text

    sources = [s for st in verified for s in st.sources]
    found = lookup(owner_id, list(dict.fromkeys(s.chunk_id for s in sources if s.chunk_id)))
    rows, seen = [], set()
    for s in sources:
        if (s.chunk_id, s.quote) in seen:
            continue
        seen.add((s.chunk_id, s.quote))
        chunk = found.get(s.chunk_id or "")
        rows.append({
            "chunk_id": s.chunk_id, "quote": s.quote, "locator": s.locator,
            "file_name": chunk.file_name if chunk else None,
            "in_context": s.chunk_id in context_ids,
            "quote_found": chunk is not None and quote_in_text(s.quote, chunk.text),
        })  # fmt: skip
    return rows


def timing(latency_ms: float, trace: Sequence[dict]) -> dict:
    """D-040: processing time excludes the rate limiter's wait, which is kept apart."""
    waited = sum(float(e.get("waited_s") or 0) for e in trace)
    return {"latency_ms": latency_ms, "waited_s": waited,
            "processing_ms": latency_ms - 1000 * waited}  # fmt: skip


def _first_spec(q: GoldenQuestion):
    from eval.memory_demo import _analyze_spec, _condense_spec

    return _condense_spec(q) if q.history else _analyze_spec(q)


def run_arm_answers(
    questions: list[GoldenQuestion],
    *,
    arm: Arm,
    graph,
    llm,
    lookup,
    owner_id: str,
    collection_id: str,
    results_dir: Path,
    max_requests: int | None,
    max_llm_calls: int,
    dry_run: bool = False,
    summary_snapshot: Callable[[], object] | None = None,
):
    """The graph on each question of the arm. Only the first call is known in advance
    (condense for a follow-up, analyze otherwise); the rest of each question is reserved as
    its worst case, so the cap is never passed (rule 13)."""
    import time

    from app.graph.nodes import AnalyzeDecision
    from app.graph.state import initial_state
    from app.prompts import ANALYZE_VERSION
    from eval.analyze_demo import _pending
    from eval.baseline_run import RunReport, _check_live, _Job, _run
    from eval.group3_demo import _demo_row
    from eval.memory_demo import CALL_NODES, _history

    _check_live(llm, max_requests, dry_run)
    results_dir = Path(results_dir)
    out = results_dir / arm.name / ANSWERS
    out.parent.mkdir(parents=True, exist_ok=True)
    report = RunReport(f"{arm.name} answers")
    jobs = []
    for q in _pending(questions, out, report):
        spec = _first_spec(q)

        def call(q=q) -> dict:
            state = initial_state(q.question, owner_id=owner_id, collection_id=collection_id,
                                  chat_history=_history(q))  # fmt: skip
            start = time.perf_counter()
            passes, final = [], state
            for st in graph.stream(state, {"recursion_limit": 50}, stream_mode="values"):
                passes.append({"relevant_docs": st.get("relevant_docs")})
                final = st
            elapsed = (time.perf_counter() - start) * 1000
            trace = final["trace"]
            row = _demo_row(q, final)
            return {
                **row,
                "standalone_question": final.get("standalone_question") or q.question,
                "history_turns": len(q.history),
                "not_found": final.get("answer_kind") == "not_found",
                "should_refuse": q.should_refuse,
                "cached": sum(bool(e.get("cached")) for e in trace if e["node"] in CALL_NODES),
                "cost": sum(float(e.get("cost") or 0) for e in trace),
                "citations": citation_rows(final.get("verified_statements") or [], lookup,
                                           owner_id, pass_union(passes))
                if final.get("answer_kind") in ("verified", "partial") else [],
                **timing(elapsed, trace),
            }  # fmt: skip

        jobs.append(_Job(q, spec.messages, call, needs=[spec], worst_extra=max_llm_calls - 1))
    # every job lists its own first call (needs), so the run's role/schema/version are unused
    return _run(
        f"{arm.name} answers", jobs, report, llm=llm, role="analyze", schema=AnalyzeDecision,
        version=ANALYZE_VERSION, out=out, max_requests=max_requests, dry_run=dry_run,
        summary_snapshot=summary_snapshot, failures_path=results_dir / FAILURES,
    )  # fmt: skip


# ---------------------------------------------------------- judge and retrieval stages


def trap_judge_version(qtype: str, should_refuse: bool) -> str:
    """The judge prompt a question gets (D-071): judge-3 for a trap whose right answer is not a
    refusal; judge-1 for everything else. T02 (a refusal) stays on judge-1 because judge-3
    graded its correct refusal as incorrect."""
    return "judge-3" if qtype == "trap" and not should_refuse else "judge-1"


def run_arm_judge(
    questions: list[GoldenQuestion],
    *,
    arm: Arm,
    llm,
    results_dir: Path,
    max_requests: int | None,
    dry_run: bool = False,
    summary_snapshot: Callable[[], object] | None = None,
):
    """judge-1 (the naive baseline's judge, D-038) on the arm's answers; judge-3 for trap
    questions that are not refusals (D-071)."""
    from app.prompts import JUDGE3_VERSION, JUDGE_VERSION
    from eval.baseline_run import run_judge
    from eval.judge import judge3_messages, judge_messages

    def judge_for(q: GoldenQuestion):
        if trap_judge_version(q.type, q.should_refuse) == JUDGE3_VERSION:
            return judge3_messages, JUDGE3_VERSION
        return judge_messages, JUDGE_VERSION

    results_dir = Path(results_dir)
    return run_judge(
        questions, llm=llm, results_dir=results_dir / arm.name, max_requests=max_requests,
        dry_run=dry_run, summary_snapshot=summary_snapshot, answers_file=ANSWERS,
        judged_file=JUDGED, failures_path=results_dir / FAILURES, stage=f"{arm.name} judge",
        judge_for=judge_for,
    )  # fmt: skip


def reset_trap_verdicts(results_dir: Path, arm: Arm, *, dry_run: bool = False) -> list[str]:
    """0 requests (D-071): move trap verdicts made with the wrong judge prompt into
    `judged_replaced_traps.jsonl`, so the next judge stage re-judges them with the right one
    (see `trap_judge_version`). The old rows are kept, never deleted. Returns the ids moved;
    a second call moves nothing."""
    from eval.baseline_run import read_rows

    folder = Path(results_dir) / arm.name
    rows = read_rows(folder / JUDGED)
    old = [
        r
        for r in rows
        if r["type"] == "trap"
        and r["prompt_version"] != trap_judge_version(r["type"], r["should_refuse"])
    ]
    if not old or dry_run:
        return [r["id"] for r in old]
    aside = folder / JUDGED_REPLACED_TRAPS
    have = {(r["id"], r["prompt_version"]) for r in read_rows(aside)}
    with aside.open("a") as fh:
        for r in old:
            if (r["id"], r["prompt_version"]) not in have:
                fh.write(json.dumps(r) + "\n")
    keep = [r for r in rows if r not in old]
    (folder / JUDGED).write_text("".join(json.dumps(r) + "\n" for r in keep))
    return [r["id"] for r in old]


def run_arm_retrieval(
    questions: list[GoldenQuestion],
    answers: list[dict],
    *,
    arm: Arm,
    retriever,
    owner_id: str,
    collection_id: str,
    facts_by_id: dict,
    results_dir: Path,
) -> list[dict]:
    """The arm's first search on each question, 0 requests. A follow-up is searched with
    the standalone question the arm's condense step wrote (D-040 follow-up hit@5)."""
    from eval.baseline_run import run_retrieval

    standalone = {r["id"]: r.get("standalone_question") for r in answers}
    # review finding 2: only answered questions, so a follow-up is never scored on its raw
    # words because the retrieval stage ran before its answer existed
    questions = [q for q in questions if q.id in standalone]
    asked = [
        q.model_copy(update={"question": standalone[q.id]})
        if q.type == "follow_up" and standalone.get(q.id)
        else q
        for q in questions
    ]
    return run_retrieval(
        asked, retriever=retriever, owner_id=owner_id, collection_id=collection_id,
        facts_by_id=facts_by_id, results_dir=Path(results_dir) / arm.name, out_file=RETRIEVAL,
    )  # fmt: skip


# ----------------------------------------------------------------- scoring (0 requests)

NOISE = 2  # D-069: a difference of 2 questions or fewer is not called a change

# D-040 baselines and targets (owner-approved 2026-11-27)
TARGETS = [
    # metric, baseline text, target text, how to read the value, test
    ("hit@5", "0.91", ">= 0.95", lambda s: s["overall"]["hit_at_5"], lambda v: v >= 0.95),
    ("MRR", "0.81", ">= 0.85", lambda s: s["overall"]["mrr"], lambda v: v >= 0.85),
    ("follow-up hit@5", "0.57", ">= 0.85",
     lambda s: s["by_type"].get("follow_up", {}).get("hit_at_5"), lambda v: v >= 0.85),
    ("pass overall", "69/83", ">= 75/83", lambda s: s["overall"]["passed"], lambda v: v >= 75),
]  # fmt: skip
TYPES = ("answerable", "unanswerable", "trap", "overview", "comparison", "follow_up")


def score_arm(
    answers: list[dict],
    judged: list[dict],
    retrieval: list[dict],
    expected_ids: Sequence[str] | None = None,
) -> dict:
    """D-038 scores (score_baseline) plus the Phase 7 extras. Rows that failed or were
    skipped are absent and never count as refusals; unjudged rows are listed as missing, and
    with expected_ids so are questions that never got an answer (review finding 1)."""
    import statistics

    from eval.baseline_run import score_baseline
    from eval.metrics import latency_summary, percentile, question_passes

    scores = score_baseline(answers, judged, retrieval)
    by_judged = {r["id"]: r for r in judged}
    calls = [r["llm_calls"] for r in answers if r.get("llm_calls") is not None]
    costs = [float(r.get("cost") or 0) for r in answers]
    fresh = [r.get("processing_ms") for r in answers if r.get("cached", 0) == 0]
    waits = [float(r.get("waited_s") or 0) for r in answers]
    accuracy: dict[str, dict[str, int]] = {}
    for r in answers:
        j, label = by_judged.get(r["id"]), r.get("confidence")
        if j is None or label is None:
            continue
        ok = question_passes(r["type"], r["not_found"], j["verdict"], j.get("premise_rejected"))
        slot = accuracy.setdefault(label, {"passed": 0, "n": 0})
        slot["passed"] += bool(ok)
        slot["n"] += 1
    held = held_back_ids()
    held_answers = [r for r in answers if r["id"] in held]
    held_scores = (
        score_baseline(
            held_answers,
            [j for j in judged if j["id"] in held],
            [x for x in retrieval if x["id"] in held],
        )
        if held_answers
        else {}
    )
    if expected_ids is not None:
        answered = {r["id"] for r in answers}
        no_answer = [i for i in expected_ids if i not in answered]
        scores["missing"] = {**scores["missing"], "no_answer": no_answer}
    return {
        **scores,
        "llm_calls": {"median": statistics.median(calls), "max": max(calls)} if calls else None,
        "cost": {"mean": sum(costs) / len(costs), "total": sum(costs)} if costs else None,
        "processing_latency": latency_summary(fresh),
        "waited_s": {"total": sum(waits), "p95": percentile(waits, 95)},
        "confidence_accuracy": accuracy,
        "overview_modes": {
            r["id"]: next((e["reason"] for e in r.get("trace") or [] if e["node"] == "retrieve"),
                          None)
            for r in answers if r["type"] == "overview"
        },
        "held_back": {k: held_scores[k] for k in ("overall", "by_type", "refusal")}
        if held_scores else None,
    }  # fmt: skip


def targets_table(scores: dict, agreement: float | None = None) -> list[dict]:
    """One row per D-040 target: metric, baseline, target, value, met (None: not measured)."""
    overall, refusal = scores["overall"], scores["refusal"]
    latency = (scores.get("processing_latency") or {}).get("p95")
    calls = (scores.get("llm_calls") or {}).get("median")
    complete = incomplete_count(scores) == 0  # review finding 1: never "met" on a part run
    rows = [(m, b, t, read(scores), test) for m, b, t, read, test in TARGETS]
    rows += [
        (f"pass {t}", "overview 0.40 (lowest)" if t == "overview" else "", ">= 0.70",
         scores["by_type"].get(t, {}).get("pass_rate"), lambda v: v >= 0.70)
        for t in TYPES
    ]  # fmt: skip
    rows += [
        ("should-refuse refused", "8/9", "9/9", refusal["refused_correctly"],
         lambda v, n=refusal["should_refuse"]: v == n),
        ("false refusals", "9/74", "<= 3/74", refusal["false_refusals"], lambda v: v <= 3),
        ("citation validity", "1.00", "1.00", overall["citation_validity"], lambda v: v == 1.0),
        ("latency p95 (s)", "9.3 (incl. waits)", "<= 30",
         None if latency is None else latency / 1000, lambda v: v <= 30),
        ("LLM calls median", "1 (naive)", "<= 6", calls, lambda v: v <= 6),
        ("judge agreement", "13/15", ">= 0.85", agreement, lambda v: v >= 0.85),
    ]  # fmt: skip
    return [
        {"metric": m, "baseline": b, "target": t, "value": v,
         "met": None if v is None or not complete else bool(test(v))}
        for m, b, t, v, test in rows
    ]  # fmt: skip


def incomplete_count(scores: dict) -> int:
    """Questions of the arm with no answer or no judgment."""
    missing = scores.get("missing") or {}
    return len(missing.get("no_answer") or []) + len(missing.get("judged") or [])


def _paired(base: dict, other: dict) -> str:
    """The noise-ruled pass difference, only when both cover the same complete questions."""
    k = incomplete_count(base) + incomplete_count(other)
    if k:
        return f"incomplete ({k} missing)"
    if base["overall"]["n"] != other["overall"]["n"]:
        return "different question sets"
    return delta_label(base["overall"]["passed"], other["overall"]["passed"])


def delta_label(base: int, other: int) -> str:
    d = other - base
    return f"within noise ({d:+d})" if abs(d) <= NOISE else f"{d:+d}"


def _cell(scores: dict | None, read) -> str:
    if not scores:
        return "-"
    try:
        value = read(scores)
    except (KeyError, TypeError):
        return "-"
    if value is None:
        return "-"
    return value if isinstance(value, str) else f"{value:.2f}"


def compare(scores_by_arm: dict[str, dict]) -> str:
    """Markdown: the arms side by side (passes with counts), then each ablation against
    `selfrag_full` on the same 30 questions (key `selfrag_full@30` when given)."""
    arms = list(scores_by_arm)
    lines = ["| metric | " + " | ".join(arms) + " |", "|---|" + "---|" * len(arms)]
    metrics = [
        ("pass", lambda s: f"{s['overall']['passed']}/{s['overall']['n']}"),
        ("hit@5", lambda s: s["overall"]["hit_at_5"]),
        ("MRR", lambda s: s["overall"]["mrr"]),
        ("refusal accuracy", lambda s: s["overall"]["refusal_accuracy"]),
        ("citation validity", lambda s: s["overall"]["citation_validity"]),
        ("LLM calls median", lambda s: s["llm_calls"]["median"]),
        ("latency p95 (s)", lambda s: s["processing_latency"]["p95"] / 1000),
    ]
    for name, read in metrics:
        lines.append(
            f"| {name} | " + " | ".join(_cell(scores_by_arm[a], read) for a in arms) + " |"
        )
    full = scores_by_arm.get("selfrag_full")
    if full:  # review finding 6: the noise rule on the main comparison too
        lines.append("| pass vs selfrag_full | " + " | ".join(
            "-" if a == "selfrag_full" or a.startswith("abl_") or "@" in a
            else _paired(full, scores_by_arm[a]) for a in arms) + " |")  # fmt: skip
    base = scores_by_arm.get("selfrag_full@30") or scores_by_arm.get("selfrag_full")
    abl = [a for a in arms if a.startswith("abl_")]
    if base and abl:
        lines += ["", "| ablation (30 questions) | passed | vs selfrag_full |", "|---|---|---|"]
        for a in abl:
            o = scores_by_arm[a]["overall"]
            lines.append(f"| {a} | {o['passed']}/{o['n']} | "
                         f"{_paired(base, scores_by_arm[a])} |")  # fmt: skip
    return "\n".join(lines)


def collect_scores(results_dir: Path = RESULTS, baseline_dir: Path | None = None) -> dict:
    """Scores for every arm with answers on disk, naive from the stored Phase 2 files, and
    `selfrag_full@30` (the full arm on the ablation subset) for the ablation deltas."""
    from eval.baseline_run import ANSWERS_FILE, JUDGED_FILE, RETRIEVAL_FILE, read_rows

    results_dir = Path(results_dir)
    baseline_dir = Path(baseline_dir) if baseline_dir else results_dir.parent
    out: dict[str, dict] = {}
    from app.config import get_settings
    from eval.schema import load_golden

    golden = load_golden(get_settings().golden_path)
    if (baseline_dir / ANSWERS_FILE).exists():
        files = (ANSWERS_FILE, JUDGED_FILE, RETRIEVAL_FILE)
        out["naive"] = score_arm(*(read_rows(baseline_dir / n) for n in files),
                                 expected_ids=[q.id for q in golden])  # fmt: skip
    for name, arm in ARMS.items():
        folder = results_dir / name
        if not (folder / ANSWERS).exists():
            continue
        rows = [read_rows(folder / n) for n in (ANSWERS, JUDGED, RETRIEVAL)]
        out[name] = score_arm(*rows, expected_ids=[q.id for q in arm_questions(arm, golden)])
        if name == "selfrag_full":
            sub = set(SUBSET_IDS)
            out["selfrag_full@30"] = score_arm(*([r for r in part if r["id"] in sub]
                                                 for part in rows),
                                               expected_ids=list(SUBSET_IDS))  # fmt: skip
    return out


# ------------------------------------------------------------------------ hand check

HANDCHECK_SEED = 20261129
VERDICTS = ("correct", "partial", "incorrect")


def handcheck_sample(answers: list[dict], seed: int = HANDCHECK_SEED, n: int = 20) -> list[str]:
    """n answered ids, at least 2 of every type, the rest drawn from what is left; one seeded
    shuffle per type, so the same files give the same sample."""
    import random

    rnd = random.Random(seed)
    pools = {}
    for t in TYPES:
        ids = [r["id"] for r in answers if r["type"] == t]
        rnd.shuffle(ids)
        pools[t] = ids
    picked = [i for t in TYPES for i in pools[t][:2]]
    rest = [i for t in TYPES for i in pools[t][2:]]
    rnd.shuffle(rest)
    picked += rest[: max(0, n - len(picked))]
    return picked[:n]


def write_blind(path: Path, ids: list[str], answers: list[dict], golden) -> None:
    """The owner's sheet: question, reference, the system's answer, a blank verdict. The
    judge's verdict is not in it."""
    by_q = {q.id: q for q in golden}
    by_a = {r["id"]: r for r in answers}
    parts = [
        "# Phase 7 hand check (blind)\n",
        "For each answer write one of: correct / partial / incorrect after `verdict:`.\n",
    ]
    for i in ids:
        q, a = by_q[i], by_a[i]
        history = "".join(f"> {t.role}: {t.content}\n" for t in q.history)
        parts.append(f"\n## {i} ({q.type})\n\n{history}**Question:** {q.question}\n\n"
                     f"**Reference:** {q.expected_answer}\n\n"
                     f"**System answer:** {a.get('answer') or ''}\n\nverdict: \n")  # fmt: skip
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("".join(parts), "utf-8")


def read_filled(path: Path) -> dict[str, str]:
    """{id: verdict} for every section whose verdict line is filled with a known verdict."""
    import re

    out, current = {}, None
    for line in Path(path).read_text("utf-8").splitlines():
        if m := re.match(r"## (\S+) ", line):
            current = m.group(1)
        elif current and line.startswith("verdict:"):
            value = line.removeprefix("verdict:").strip().lower()
            if value in VERDICTS:
                out[current] = value
    return out


def agreement(filled: dict[str, str], judged: list[dict]) -> float | None:
    """Share of the owner's verdicts that equal the judge's (D-040 target >= 0.85)."""
    by_j = {r["id"]: r["verdict"] for r in judged}
    both = [i for i in filled if i in by_j]
    return sum(filled[i] == by_j[i] for i in both) / len(both) if both else None


# ------------------------------------------------------------------- CLI guards (D-069)

PHASE_MAX = 2000  # hard stop for all Phase 7 live runs together
SENT_LOG = "sent.jsonl"


def record_sent(results_dir: Path, stage: str, sent: int) -> None:
    from eval.baseline_run import UsageStore, _append

    Path(results_dir).mkdir(parents=True, exist_ok=True)
    _append(Path(results_dir) / SENT_LOG, {"day_pt": UsageStore.today(), "stage": stage,
                                           "sent": sent})  # fmt: skip


def phase_sent(results_dir: Path) -> int:
    from eval.baseline_run import read_rows

    return sum(r["sent"] for r in read_rows(Path(results_dir) / SENT_LOG))


def check_live_run(
    settings, max_requests: int | None, *, requests_today: int, budget: int, results_dir: Path
) -> None:
    """Refuses a live run without retries 0 and a cap, or whose cap would pass today's
    budget or the phase's 2,000 stop."""
    if settings.max_llm_retries != 0:
        raise ValueError("a live run needs SELFRAG_MAX_LLM_RETRIES=0 (no retries)")
    if max_requests is None:
        raise ValueError("a live run needs --max-requests")
    left_today = budget - requests_today
    if max_requests > left_today:
        raise ValueError(f"--max-requests {max_requests} is above the {left_today} "
                         f"remaining today ({requests_today} of {budget} used)")  # fmt: skip
    left_phase = PHASE_MAX - phase_sent(results_dir)
    if max_requests > left_phase:
        raise ValueError(f"--max-requests {max_requests} would pass the Phase 7 stop of "
                         f"{PHASE_MAX} ({left_phase} left)")  # fmt: skip


def dry_run_lines(report, *, jobs: int, cap: int) -> tuple[list[str], int]:
    """What the owner approves before a live run (D-042): done, cached, the minimum known
    calls and the worst-case reservation against the cap."""
    from eval.memory_demo import dry_run_verdict

    minimum = max(0, jobs - report.cached)
    lines, code = dry_run_verdict(minimum=minimum, reservation=report.would_send, cap=cap)
    head = (f"{report.stage}: already answered {len(report.already_done)}, to run {jobs}, "
            f"cached {report.cached}")  # fmt: skip
    return [head, *lines], code


# ------------------------------------------------- run bookkeeping (7.1 review fixes)


def recorded_run(results_dir: Path, stage: str, llm, fn):
    """Runs a live stage and records its requests in sent.jsonl however it ends, Ctrl-C
    included, so the 2,000 phase stop never undercounts (review finding 3)."""
    start = llm.requests_sent
    try:
        return fn()
    finally:
        record_sent(results_dir, stage, llm.requests_sent - start)


def exit_code(report) -> int:
    """D-043: 1 when any question failed or the run stopped on a failure; a cap stop is 0."""
    return 1 if report.failed or (report.stopped and report.stopped != "cap") else 0


def report_lines(scores: dict, agreement: float | None = None) -> list[str]:
    """What scripts/phase7_report.py prints (plan, Group 7.3)."""
    lines = [compare(scores)]
    main = scores.get("selfrag_full")
    if not main:
        return lines
    lines.append("\nD-040 targets (selfrag_full):")
    for r in targets_table(main, agreement):
        met = {True: "met", False: "NOT met", None: "- (incomplete or not measured)"}[r["met"]]
        lines.append(f"  {r['metric']}: {r['value']} (baseline {r['baseline']}, "
                     f"target {r['target']}) {met}")  # fmt: skip
    missing = main.get("missing") or {}
    lines.append(f"missing: no answer {missing.get('no_answer')}, unjudged {missing.get('judged')}")
    held = main.get("held_back") or {}
    per_type = ", ".join(f"{t} {v['passed']}/{v['n']}"
                         for t, v in (held.get("by_type") or {}).items())  # fmt: skip
    o = held.get("overall") or {}
    lines.append(f"held-back (unseen): {o.get('passed')}/{o.get('n')}; {per_type}")
    w = main.get("waited_s") or {}
    lines.append(f"rate-limit wait: total {w.get('total', 0):.1f} s, p95 {w.get('p95')} s")
    lines.append(
        "latency is compared for selfrag_full only: the other arms reuse its cached "
        "analyze/condense calls, so their uncached rows are few (review finding 4)"
    )
    lines.append(f"confidence vs pass: {main['confidence_accuracy']}")
    lines.append(f"overview modes: {main['overview_modes']}")
    return lines
