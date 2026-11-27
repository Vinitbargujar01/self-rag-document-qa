"""Phase 3 retrieval eval (D-044), offline, 0 requests.

- hit@1/3/5 and MRR@5 are read on the final ranked 5 (before neighbor expansion); MRR@10
  is also reported, because Phase 2's "MRR 0.81" was MRR@10 (RETRIEVAL_DEPTH = 10).
- The hit definition is Phase 2's: a chunk's locator matches a source fact (D-019).
- Context size: the chunks passed on and their BGE token count (not Gemini tokens), counted
  on each chunk's block as the generator is sent it (`format_document`).
- The baseline is the stored Phase 2 file `baseline_retrieval.jsonl`, never rewritten here.
- Every run is wrapped in the D-037 storage fingerprint check (`guarded`).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, ConfigDict

from app.baseline import Retriever, format_document, format_locator
from app.config import Settings
from app.retrieval.context import apply_budget, order_strong_ends
from app.retrieval.expand import expand_groups, flatten
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.naive import ChunkRecord
from app.retrieval.rerank import RerankingRetriever, Scorer
from eval.baseline_run import assert_storage_unchanged, storage_fingerprint
from eval.metrics import all_facts_covered, hit_at_k, locator_matches, percentile
from eval.schema import Fact, GoldenQuestion

FINAL_K = 5  # every compared system ends with the same k (owner, Phase 3 plan)
DEPTH = 10  # ranks kept per question, for MRR@10
GATE_MIN_HITS = 69  # D-044, modified option A
D040_HIT_AT_5 = 0.95
D040_MRR = 0.85
D040_HITS_NEEDED = 72  # 72/75 = 0.96 is the first count >= 0.95
WATCHED = ("A13", "P10")  # the two retrieval-ranking misses (D-044)
MRR_TOLERANCE = 1e-9

T = TypeVar("T")

# Every switch a config does not name gets this value, so defaults never change what is measured.
_BASE: dict[str, Any] = {
    "reranker_text": "text",
    "neighbor_expansion": False,
    "context_budget": False,
    "fts_candidates": 25,  # the Phase 3 pool (D-044 to D-046)
}

CONFIGS: dict[str, dict[str, Any]] = {
    "vector": {"retrieval_mode": "vector", "reranker": "none"},
    "keyword": {"retrieval_mode": "keyword", "reranker": "none"},
    "hybrid": {"retrieval_mode": "hybrid", "reranker": "none"},
    "vector_rerank": {"retrieval_mode": "vector", "reranker": "cross_encoder"},
    "hybrid_rerank": {"retrieval_mode": "hybrid", "reranker": "cross_encoder"},
    # tuning variant 1 (owner-approved): the reranker reads title + section + body
    "hybrid_rerank_ctx": {
        "retrieval_mode": "hybrid",
        "reranker": "cross_encoder",
        "reranker_text": "embed_text",
    },
    # step 6, on the owner's base (D-046)
    "hybrid_expand": {"retrieval_mode": "hybrid", "reranker": "none", "neighbor_expansion": True},
    # step 7
    "hybrid_expand_budget": {
        "retrieval_mode": "hybrid",
        "reranker": "none",
        "neighbor_expansion": True,
        "context_budget": True,
    },
    # Phase 4 step 0a, tuning variant 2 (owner-approved): keyword pool = final k - 1 (D-047)
    "hybrid_kw4_expand_budget": {
        "retrieval_mode": "hybrid",
        "reranker": "none",
        "neighbor_expansion": True,
        "context_budget": True,
        "fts_candidates": FINAL_K - 1,
    },
}


def config_settings(settings: Settings, config: str) -> Settings:
    return settings.model_copy(update={**_BASE, **CONFIGS[config]})


def context_builder(
    settings: Settings, chunks: Sequence[ChunkRecord], count_tokens: Callable[[str], int]
) -> Callable[[list[ChunkRecord]], list[ChunkRecord]]:
    """The context passed on after the final 5: optional neighbor expansion, then the
    optional budget, counted on the block the generator is sent (BGE tokens)."""

    def build(final: list[ChunkRecord]) -> list[ChunkRecord]:
        if settings.neighbor_expansion:
            groups = expand_groups(final, chunks, settings.neighbor_window)
        else:
            groups = [[c] for c in final]
        if settings.context_budget:
            groups = apply_budget(
                groups,
                lambda c: count_tokens(format_document(c)),
                settings.context_budget_tokens,
                [c.chunk_id for c in final],
            )
            groups = order_strong_ends(groups)
        return flatten(groups)

    return build


def build_retriever(
    settings: Settings, vector: Retriever, keyword: Retriever, scorer: Scorer | None = None
) -> Retriever:
    if settings.retrieval_mode == "vector":
        base = vector
    elif settings.retrieval_mode == "keyword":
        base = keyword
    else:
        base = HybridRetriever(
            vector,
            keyword,
            settings.hybrid_candidates,
            settings.rrf_k,
            keyword_candidates=settings.fts_candidates,
        )
    if settings.reranker == "none":
        return base
    if scorer is None:
        raise ValueError("reranker 'cross_encoder' needs a scorer")
    return RerankingRetriever(base, scorer, settings.hybrid_candidates, settings.reranker_text)


def _first_rank(ranked: Sequence[Any], facts: Sequence[Fact]) -> int | None:
    for i, c in enumerate(ranked, start=1):
        if any(locator_matches(c, f) for f in facts):
            return i
    return None


def _rr(rank: int | None, k: int) -> float:
    return 1.0 / rank if rank is not None and rank <= k else 0.0


def eval_rows(
    questions: list[GoldenQuestion],
    *,
    retriever: Retriever,
    owner_id: str,
    collection_id: str,
    facts_by_id: dict[str, Fact],
    count_tokens: Callable[[str], int],
    clock: Callable[[], float] = time.perf_counter,
    build_context: Callable[[list[ChunkRecord]], list[ChunkRecord]] = list,
) -> list[dict]:
    """One row per question with source facts; `seconds` is the retrieval time."""
    rows = []
    for q in questions:
        if not q.fact_ids:
            continue
        facts = [facts_by_id[f] for f in q.fact_ids]
        start = clock()
        hits = retriever.search(owner_id, collection_id, q.question, DEPTH)
        seconds = clock() - start
        ranked = [c for c, _ in hits]
        context = build_context(ranked[:FINAL_K])  # hit@k and MRR never read it
        rank = _first_rank(ranked, facts)
        rows.append(
            {
                "id": q.id,
                "type": q.type,
                "retrieval_query": q.question,
                "fact_ids": q.fact_ids,
                "chunk_ids": [c.chunk_id for c in ranked],
                "scores": [s for _, s in hits],
                "ranked": [format_locator(c) for c in ranked],
                "first_rank": rank,
                "hit_at_1": hit_at_k(ranked, facts, 1),
                "hit_at_3": hit_at_k(ranked, facts, 3),
                "hit_at_5": hit_at_k(ranked, facts, FINAL_K),
                "rr_at_5": _rr(rank, FINAL_K),
                "rr_at_10": _rr(rank, DEPTH),
                "all_facts_at_5": all_facts_covered(ranked, facts, FINAL_K),
                "context_chunk_ids": [c.chunk_id for c in context],
                "context_chunks": len(context),
                "context_tokens": sum(count_tokens(format_document(c)) for c in context),
                "all_facts_context": all_facts_covered(context, facts, len(context)),
                "seconds": seconds,
            }
        )
    return rows


def baseline_from_phase2(stored: list[dict]) -> list[dict]:
    """Phase 2 rows in this module's terms; the rank is recovered from the stored 1/rank."""
    out = []
    for r in stored:
        rr = r["reciprocal_rank"]
        rank = round(1 / rr) if rr > 0 else None
        out.append(
            {
                "id": r["id"],
                "type": r["type"],
                "first_rank": rank,
                "hit_at_5": r["hit_at_5"],
                "rr_at_5": rr if rank is not None and rank <= FINAL_K else 0.0,
                "rr_at_10": rr,
            }
        )
    return out


def _stats(group: list[dict]) -> dict:
    n = len(group)
    out: dict[str, Any] = {"n": n}
    for key in ("hit_at_1", "hit_at_3", "hit_at_5"):
        if all(key in r for r in group):
            out["hits" + key[3:]] = sum(bool(r[key]) for r in group)
    out["hit_at_5"] = out["hits_at_5"] / n
    out["rr5_sum"] = sum(r["rr_at_5"] for r in group)
    out["mrr_at_5"] = out["rr5_sum"] / n
    out["mrr_at_10"] = sum(r["rr_at_10"] for r in group) / n
    for key in ("all_facts_at_5", "all_facts_context"):
        if all(key in r for r in group):
            out[key] = sum(bool(r[key]) for r in group)
    if all("context_tokens" in r for r in group):
        tokens = [r["context_tokens"] for r in group]
        out["context_tokens_mean"] = sum(tokens) / n
        out["context_tokens_max"] = max(tokens)
        out["context_chunks_mean"] = sum(r["context_chunks"] for r in group) / n
    if all("seconds" in r for r in group):
        seconds = [r["seconds"] for r in group]
        out["seconds_p50"] = percentile(seconds, 50)
        out["seconds_p95"] = percentile(seconds, 95)
    return out


def summarize(rows: list[dict]) -> dict:
    types = dict.fromkeys(r["type"] for r in rows)
    return {
        "overall": _stats(rows),
        "by_type": {t: _stats([r for r in rows if r["type"] == t]) for t in types},
    }


def compare(rows: list[dict], baseline: list[dict]) -> dict:
    base = {r["id"]: r for r in baseline}
    gained, lost, changes, drops = [], [], [], []
    for r in rows:
        b = base[r["id"]]
        old, new = b["first_rank"], r["first_rank"]
        if r["hit_at_5"] and not b["hit_at_5"]:
            gained.append(r["id"])
        if b["hit_at_5"] and not r["hit_at_5"]:
            lost.append(r["id"])
        if new != old:
            changes.append((r["id"], old, new))
            if b["hit_at_5"] and (new is None or new > old):
                drops.append((r["id"], old, new))  # a baseline hit now ranked lower
    return {"gained": gained, "lost": lost, "rank_changes": changes, "rank_drops": drops}


def gate(summary: dict, baseline: dict, watched_hits: dict[str, bool]) -> dict:
    """D-044 (modified option A). The D-040 numbers are reported, not gated."""
    new, old = summary["overall"], baseline["overall"]
    drops = {
        t: (b["hits_at_5"], summary["by_type"].get(t, {"hits_at_5": 0})["hits_at_5"])
        for t, b in baseline["by_type"].items()
        if summary["by_type"].get(t, {"hits_at_5": 0})["hits_at_5"] < b["hits_at_5"]
    }
    checks = {
        "hits_at_5_min_69": new["hits_at_5"] >= GATE_MIN_HITS,
        "no_type_drops": not drops,
        "mrr_at_5_not_lower": new["rr5_sum"] >= old["rr5_sum"] - MRR_TOLERANCE,
    }
    hit_rate = new["hits_at_5"] / new["n"]
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "type_drops": drops,
        "watched_hits": watched_hits,
        "fixes_still_needed_for_72": max(0, D040_HITS_NEEDED - new["hits_at_5"]),
        "d040": {
            "hit_at_5": hit_rate,
            "hit_at_5_target_met": hit_rate >= D040_HIT_AT_5,
            "mrr_at_5": new["mrr_at_5"],
            "mrr_at_5_target_met": new["mrr_at_5"] >= D040_MRR - MRR_TOLERANCE,
        },
    }


def write_rows(results_dir: Path, config: str, rows: list[dict]) -> Path:
    """Rewritten on every run; never the Phase 2 baseline file."""
    path = Path(results_dir) / f"phase3_{config}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8")
    return path


def guarded(storage: Path, fn: Callable[[], T]) -> T:
    """Run fn and prove the original storage is unchanged (D-037); raises otherwise."""
    before = storage_fingerprint(storage)
    result = fn()
    assert_storage_unchanged(storage, before)
    return result


def format_report(config: str, summary: dict, diff: dict, verdict: dict) -> str:
    o = summary["overall"]
    lines = [
        f"config: {config}",
        f"overall: hit@5 {o['hits_at_5']}/{o['n']} ({o['hit_at_5']:.3f})"
        f"  hit@1 {o['hits_at_1']}  hit@3 {o['hits_at_3']}"
        f"  MRR@5 {o['mrr_at_5']:.4f}  MRR@10 {o['mrr_at_10']:.4f}"
        f"  all-facts@5 {o['all_facts_at_5']}/{o['n']}",
        f"context: chunks mean {o['context_chunks_mean']:.2f}  BGE tokens mean"
        f" {o['context_tokens_mean']:.0f} max {o['context_tokens_max']}"
        f"  all-facts in context {o['all_facts_context']}/{o['n']}",
        f"seconds per question (retrieval): p50 {o['seconds_p50']:.3f}  p95 {o['seconds_p95']:.3f}",
        "by type:",
    ]
    for t, s in summary["by_type"].items():
        lines.append(
            f"  {t:<11} n={s['n']:<3} hit@5 {s['hits_at_5']}/{s['n']}"
            f"  MRR@5 {s['mrr_at_5']:.4f}  MRR@10 {s['mrr_at_10']:.4f}"
            f"  all-facts@5 {s['all_facts_at_5']}/{s['n']}"
            f"  | context: all-facts {s['all_facts_context']}/{s['n']}"
            f"  chunks {s['context_chunks_mean']:.2f}"
            f"  tokens mean {s['context_tokens_mean']:.0f} max {s['context_tokens_max']}"
        )
    lines += [
        f"vs baseline: gained {diff['gained']}  lost {diff['lost']}",
        f"  rank changes (id, baseline, now): {diff['rank_changes']}",
        f"  rank drops of baseline hits: {diff['rank_drops']}",
        f"gate (D-044): {'PASS' if verdict['passed'] else 'FAIL'}  {verdict['checks']}",
        f"  type drops: {verdict['type_drops']}  watched: {verdict['watched_hits']}",
        f"  fixes still needed for 72/75: {verdict['fixes_still_needed_for_72']}",
        f"  D-040 (reported): {verdict['d040']}",
    ]
    return "\n".join(lines)


# ------------------------------------------- paraphrase probes (Phase 4 step 0a, D-047)
PROBE_DEPTH = 25  # ranks searched per probe: the Phase 3 pool, as in phase-3.md "Open items"
PROBE_CONFIGS = ("keyword", "vector", "hybrid", "hybrid_kw4_expand_budget")


class Probe(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    question: str
    fact_id: str


def load_probes(path: Path) -> list[Probe]:
    lines = Path(path).read_text("utf-8").splitlines()
    return [Probe.model_validate_json(line) for line in lines if line.strip()]


def probe_rows(
    probes: Sequence[Probe],
    retrievers: dict[str, Retriever],
    facts_by_id: dict[str, Fact],
    *,
    owner_id: str,
    collection_id: str,
) -> list[dict]:
    """Per probe: the rank of the first chunk matching its fact, per retriever (None = not in
    the first PROBE_DEPTH)."""
    out = []
    for p in probes:
        facts = [facts_by_id[p.fact_id]]
        ranks = {
            name: _first_rank(
                [c for c, _ in r.search(owner_id, collection_id, p.question, PROBE_DEPTH)], facts
            )
            for name, r in retrievers.items()
        }
        out.append({"id": p.id, "question": p.question, "fact_id": p.fact_id, "ranks": ranks})
    return out


def probe_top5(rows: list[dict]) -> dict[str, int]:
    names = rows[0]["ranks"] if rows else {}
    return {
        n: sum(1 for r in rows if r["ranks"][n] is not None and r["ranks"][n] <= FINAL_K)
        for n in names
    }


def format_probe_report(rows: list[dict]) -> str:
    names = list(rows[0]["ranks"]) if rows else []
    lines = [" | ".join(["id", "fact", *names, "question"])]
    for r in rows:
        cells = ["-" if r["ranks"][n] is None else str(r["ranks"][n]) for n in names]
        lines.append(" | ".join([r["id"], r["fact_id"], *cells, r["question"]]) + " ")
    counts = probe_top5(rows)
    lines.append("top 5: " + "  ".join(f"{n} {counts[n]}/{len(rows)}" for n in names))
    return "\n".join(lines)


TYPES = ("answerable", "trap", "overview", "comparison", "follow_up")


def format_table(results: list[tuple[str, dict, dict]]) -> str:
    """One row per config: (name, summary, gate verdict). all-facts per type is reported,
    not gated (D-046)."""
    head = (
        f"{'config':<26} {'hit@5':>6} {'MRR@5':>7} {'MRR@10':>7} {'facts@5':>8} {'facts ctx':>9}"
        f" {'chunks':>6} {'tok mean':>8} {'tok max':>7} {'s/q p50':>7}  gate"
    )
    lines = [head]
    for name, s, v in results:
        o = s["overall"]
        p50 = o.get("seconds_p50")
        lines.append(
            f"{name:<26} {o['hits_at_5']:>3}/{o['n']:<2}"
            f" {o['mrr_at_5']:>7.4f} {o['mrr_at_10']:>7.4f}"
            f" {o['all_facts_at_5']:>5}/{o['n']:<2} {o['all_facts_context']:>6}/{o['n']:<2}"
            f" {o['context_chunks_mean']:>6.2f} {o['context_tokens_mean']:>8.0f}"
            f" {o['context_tokens_max']:>7} {'' if p50 is None else f'{p50:.3f}':>7}"
            f"  {'PASS' if v['passed'] else 'FAIL'}"
        )
    for key, title in (("all_facts_at_5", "all-facts@5 by type"),
                       ("all_facts_context", "all-facts in context by type")):  # fmt: skip
        lines += ["", f"{title} (reported, not gated):",
                  f"{'config':<26}" + "".join(f" {t:>11}" for t in TYPES)]  # fmt: skip
        for name, s, _ in results:
            cells = []
            for t in TYPES:
                g = s["by_type"].get(t)
                cell = "-" if g is None else f"{g[key]}/{g['n']}"
                cells.append(f" {cell:>11}")
            lines.append(f"{name:<26}" + "".join(cells))
    return "\n".join(lines)
