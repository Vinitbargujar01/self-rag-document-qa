"""Stage 4.3 live work, tested offline (D-056): the 12-question demo (D-048) through the 4.3
graph. scripts/demo_generate.py only wires the real objects.

The analyze and IsREL calls of these 12 questions are cached from 4.1 and 4.2, so the dry run
reads those cached answers to build each generation prompt exactly: a question whose chunks
were all graded not relevant makes no generate call. Where IsREL is not cached, the dry run
assumes every chunk is relevant (one generate call: the worst case).
"""

from __future__ import annotations

import statistics
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

from pydantic import BaseModel

from app.baseline import Retriever
from app.graph.nodes import (
    AnalyzeDecision,
    BatchRelevance,
    GeneratedAnswer,
    analyze_messages,
    batch_grade,
    generate_messages,
    isrel_batch_messages,
)
from app.graph.routing import route_after_analyze
from app.graph.state import initial_state
from app.llm import CallInfo, LLMClient, cache_key
from app.prompts import ANALYZE_VERSION, GENERATE_VERSION, ISREL_BATCH_VERSION
from app.retrieval.naive import ChunkRecord
from app.textnorm import quote_in_text
from eval.analyze_demo import _pending
from eval.baseline_run import CallSpec, RunReport, _check_live, _Job, _run
from eval.metrics import locator_matches
from eval.schema import Fact, GoldenQuestion

DEMO_FILE = "phase4_3_demo.jsonl"
STAGE_MAX_FLASH = 12  # one generate call per demo question at most (D-055)
LLM_NODES = ("analyze_query", "is_relevant", "generate_from_context")


def check_cap(max_flash: int | None) -> None:
    if max_flash is None or not 0 <= max_flash <= STAGE_MAX_FLASH:
        raise ValueError(
            f"flash-lite cap must be between 0 and {STAGE_MAX_FLASH} (got {max_flash})"
        )


def peek(llm: LLMClient, spec: CallSpec) -> BaseModel | None:
    """The cached answer to a call, if any. Reads the cache only: sends nothing and records
    no cache hit."""
    if not llm.settings.llm_cache_enabled:
        return None
    key = cache_key(
        llm.model_for(spec.role), spec.messages, llm.settings.temperature, spec.schema,
        spec.version,
    )  # fmt: skip
    hit = llm.usage.cache_get(key)
    return spec.schema.model_validate_json(hit[0]) if hit else None


def relevant_from_cache(
    question: str, chunks: list[ChunkRecord], llm: LLMClient
) -> list[ChunkRecord] | None:
    """The chunks batched IsREL kept, read from its cached answer; None when not cached."""
    isrel = CallSpec(
        "isrel", BatchRelevance, isrel_batch_messages(question, chunks), ISREL_BATCH_VERSION
    )
    graded = peek(llm, isrel)
    if graded is None:
        return None
    flags = batch_grade(graded, len(chunks), CallInfo(model="", cached=True)).flags
    return [c for c, keep in zip(chunks, flags, strict=True) if keep]


def plan_calls(question: str, chunks: list[ChunkRecord], llm: LLMClient) -> list[CallSpec]:
    """Every call the 4.3 graph (batched grading) makes for one question, built the way the
    graph builds them."""
    analyze = CallSpec("analyze", AnalyzeDecision, analyze_messages(question), ANALYZE_VERSION)
    decided = peek(llm, analyze)
    if decided is not None and route_after_analyze({"intent": decided.intent}) == "chat":
        return [analyze]
    if not chunks:
        return [analyze]  # is_relevant and generation make no call without chunks
    isrel = CallSpec(
        "isrel", BatchRelevance, isrel_batch_messages(question, chunks), ISREL_BATCH_VERSION
    )
    relevant = relevant_from_cache(question, chunks, llm)
    if relevant is None:
        relevant = list(chunks)  # not known yet: the worst case
    specs = [analyze, isrel]
    if relevant:
        specs.append(
            CallSpec(
                "generator",
                GeneratedAnswer,
                generate_messages(question, relevant),
                GENERATE_VERSION,
            )  # fmt: skip
        )
    return specs


def _generate_row(q: GoldenQuestion, out: dict, facts: list[Fact]) -> dict:
    trace = out["trace"]
    docs, relevant = out.get("docs") or [], out.get("relevant_docs") or []
    by_id = {c.chunk_id: c for c in relevant}
    statements = out.get("statements") or []

    def valid(src) -> bool:  # tag shown, and the quote is in that chunk (D-011)
        chunk = by_id.get(src.chunk_id)
        return chunk is not None and quote_in_text(src.quote, chunk.text)

    sources = [src for s in statements for src in s.sources]
    cited = {src.chunk_id for src in sources if valid(src)}
    fact_ids = [c.chunk_id for c in docs if any(locator_matches(c, f) for f in facts)]
    kept = [cid for cid in fact_ids if cid in by_id]
    gen = next((e for e in trace if e["node"] == "generate_from_context"), None)
    return {
        "id": q.id,
        "type": q.type,
        "question": q.question,
        "intent": out.get("intent"),
        "relevant_ids": [c.chunk_id for c in relevant],
        "n_relevant": len(relevant),
        "generated": gen is not None and gen["decision"] != "skipped",
        "statements": [asdict(s) for s in statements],
        "not_covered": out.get("not_covered") or [],
        "answer": out.get("answer"),
        "n_statements": len(statements),
        "n_sources": len(sources),
        "n_sources_valid": sum(valid(src) for src in sources),
        "statements_without_valid_source": sum(
            not any(valid(src) for src in s.sources) for s in statements
        ),
        "unknown_tags": sum(src.chunk_id is None for src in sources),
        "fact_chunk_ids": fact_ids,
        "fact_kept": bool(kept) if fact_ids else None,
        "fact_cited": bool(cited & set(kept)) if kept else None,
        "llm_calls": out.get("llm_calls", 0),
        "path": [e["node"] for e in trace],
        "trace": trace,
        "cached": sum(bool(e.get("cached")) for e in trace if e["node"] in LLM_NODES),
    }


def run_generate_demo(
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
    """The compiled 4.3 graph on each demo question; the cap counts every uncached call."""
    _check_live(llm, max_requests, dry_run)
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    out, report = results_dir / DEMO_FILE, RunReport("generate_demo")
    jobs = []
    for q in _pending(questions, out, report):
        chunks = [c for c, _ in retriever.search(owner_id, collection_id, q.question, k)]
        needs = plan_calls(q.question, chunks, llm)
        facts = [facts_by_id[f] for f in q.fact_ids if f in facts_by_id]

        def call(q=q, facts=facts) -> dict:
            # Phase 4 ran without history (D-051, D-055); passing it now would add the
            # Phase 5 condense call (D-064), so the closed stage keeps its exact state.
            state = initial_state(q.question, owner_id=owner_id, collection_id=collection_id)
            return _generate_row(q, graph.invoke(state), facts)

        jobs.append(_Job(q, needs[-1].messages, call, needs=needs))
    return _run(
        "generate_demo",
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


def generate_scores(rows: list[dict]) -> dict:
    calls = [r["llm_calls"] for r in rows]
    made = [r for r in rows if r["generated"]]
    n_sources = sum(r["n_sources"] for r in rows)
    return {
        "n": len(rows),
        "llm_calls_median": statistics.median(calls) if calls else None,
        "llm_calls_max": max(calls) if calls else None,
        "generated": len(made),
        "skipped_no_relevant": [
            r["id"] for r in rows if not r["generated"] and r["intent"] != "chat"
        ],
        "statements_median": statistics.median(r["n_statements"] for r in made) if made else None,
        "sources": n_sources,
        "sources_valid": sum(r["n_sources_valid"] for r in rows),
        "source_validity": (
            sum(r["n_sources_valid"] for r in rows) / n_sources if n_sources else None
        ),
        "statements_without_valid_source": sum(r["statements_without_valid_source"] for r in rows),
        "unknown_tags": sum(r["unknown_tags"] for r in rows),
        "fact_kept": sum(r["fact_kept"] is True for r in rows),
        "fact_cited": sum(r["fact_cited"] is True for r in rows),
        "fact_not_cited": [r["id"] for r in rows if r["fact_cited"] is False],
        "statements_on_unanswerable": {
            r["id"]: r["n_statements"] for r in rows if r["type"] == "unanswerable"
        },
    }
