"""Stage 4.2 CLI (D-052): the IsREL experiment (D-023), the 12-question demo (D-048) and the
judge test (D-022). A thin wrapper around eval/isrel_demo.py and eval/judge_check.py, which
are tested offline.

Parts, in order (--part all):
  batched    25 IsREL cases in 6 groups, batched flash-lite        6 flash-lite requests
  demo       12 demo questions through the 4.2 graph, batched     12 flash-lite (analyze cached)
  per_chunk  25 IsREL cases, per chunk, gemma-4-26b-a4b-it        25 Gemma requests
  judge      judge-2 then judge-1 on gemma-4-31b-it, 10 each      20 Gemma requests
Stage maxima (owner-approved): 30 flash-lite and 45 Gemma. Storage is read only (D-037).

  # 0 requests: per model, what is already done, cached, and to send; token plan for Gemma
  env -u GOOGLE_API_KEY -u GEMINI_API_KEY HF_HUB_OFFLINE=1 \\
      uv run python scripts/demo_isrel.py --dry-run
  # live, after the owner's OK: retries 0, a 503 waits 60 s (D-043)
  HF_HUB_OFFLINE=1 SELFRAG_MAX_LLM_RETRIES=0 SELFRAG_CIRCUIT_COOLDOWN_SECONDS=60 \\
      uv run --env-file .env python scripts/demo_isrel.py --max-flash 30 --max-gemma 45
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # embeddings never download anything
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings  # noqa: E402
from app.graph.build import GraphDeps, build_graph  # noqa: E402
from app.graph.nodes import isrel_chunk_messages  # noqa: E402
from app.ingestion.embed import BgeEmbedder  # noqa: E402
from app.llm import GeminiBackend, LLMClient, UsageStore  # noqa: E402
from app.retrieval.keyword import KeywordRetriever  # noqa: E402
from app.retrieval.naive import load_chunks, open_readonly, open_retriever  # noqa: E402
from eval.analyze_demo import demo_questions  # noqa: E402
from eval.baseline_run import (  # noqa: E402
    assert_storage_unchanged,
    format_plan,
    read_rows,
    storage_fingerprint,
    summary_snapshot,
)
from eval.isrel_demo import (  # noqa: E402
    BATCHED_FILE,
    D023_GEMMA_MODEL,
    DEMO_FILE,
    PER_CHUNK_FILE,
    STAGE_MAX_FLASH,
    STAGE_MAX_GEMMA,
    check_caps,
    d023_decision,
    demo_scores,
    flat_pairs,
    isrel_scores,
    load_cases,
    run_cases_batched,
    run_cases_per_chunk,
    run_demo,
    tpm_plan,
)
from eval.judge import judge2_messages, judge_messages  # noqa: E402
from eval.judge_check import (  # noqa: E402
    D022_JUDGE_MODEL,
    agreement,
    d022_decision,
    load_owner_verdicts,
    results_file,
    run_judge_test,
)
from eval.retrieval_eval import build_retriever  # noqa: E402
from eval.schema import load_facts, load_golden  # noqa: E402

FAILED = {"failure", "failures_in_a_row", "failures_per_run", "failure_limit", "summary_changed"}


def left(cap: int | None, *reports) -> int | None:
    return None if cap is None else cap - sum(r.sent for r in reports)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--part", choices=("batched", "demo", "per_chunk", "judge", "all"), default="all"
    )
    parser.add_argument("--max-flash", type=int, help=f"flash-lite cap (≤ {STAGE_MAX_FLASH})")
    parser.add_argument("--max-gemma", type=int, help=f"Gemma cap (≤ {STAGE_MAX_GEMMA})")
    parser.add_argument("--dry-run", action="store_true", help="send nothing; print the plan")
    parser.add_argument("--collection", default="benchmark")
    args = parser.parse_args()
    if not args.dry_run:
        try:
            check_caps(args.max_flash, args.max_gemma)
        except ValueError as exc:
            parser.error(str(exc))
    want = {args.part} if args.part != "all" else {"batched", "demo", "per_chunk", "judge"}

    s = get_settings()
    owner, storage = s.default_owner_id, s.storage_dir
    results = s.corpus_dir.parent / "results"
    before = storage_fingerprint(storage)
    con = open_readonly(storage / "app.sqlite")
    row = con.execute(
        "SELECT id FROM collections WHERE owner_id = ? AND name = ?", (owner, args.collection)
    ).fetchone()
    if row is None:
        parser.error(f"no collection {args.collection!r} for owner {owner!r}")
    cid = row["id"]

    def list_documents(owner_id: str, collection_id: str) -> list[dict]:
        rows = con.execute(
            "SELECT id, file_name, status FROM documents WHERE owner_id = ? AND collection_id = ?"
            " ORDER BY created_at",
            (owner_id, collection_id),
        ).fetchall()
        return [dict(r) for r in rows]

    usage = UsageStore(storage / "llm.sqlite")
    backend = GeminiBackend(s.llm_timeout_seconds)
    flash = LLMClient(s, usage, backend)
    gemma_isrel = LLMClient(s.model_copy(update={"isrel_model": D023_GEMMA_MODEL}), usage, backend)
    gemma_judge = LLMClient(s.model_copy(update={"judge_model": D022_JUDGE_MODEL}), usage, backend)
    print(
        f"models: batched + demo {flash.model_for('isrel')}; per_chunk "
        f"{gemma_isrel.model_for('isrel')}; judge {gemma_judge.model_for('judge')}"
    )

    chunks = load_chunks(con, owner, cid)
    by_id = {c.chunk_id: c for c in chunks}
    cases = load_cases()
    golden = {q.id: q for q in load_golden(s.golden_path)}
    owner_verdicts = load_owner_verdicts()
    judge_questions = [golden[i] for i in owner_verdicts]
    answers = results / "baseline_answers.jsonl"
    start_summary = summary_snapshot(con, owner, cid)
    flash_reports, gemma_reports = [], []
    code = 0

    def stopped() -> bool:
        return any(r.stopped in FAILED for r in flash_reports + gemma_reports)

    try:
        with tempfile.TemporaryDirectory(prefix="selfrag-chroma-") as tmp:
            if "batched" in want:
                flash_reports.append(
                    run_cases_batched(
                        cases,
                        by_id,
                        llm=flash,
                        results_dir=results,
                        max_requests=left(args.max_flash, *flash_reports),
                        dry_run=args.dry_run,
                    )
                )
            if "demo" in want and not stopped():
                vector = open_retriever(
                    storage, Path(tmp), owner, cid, BgeEmbedder(s.embedding_model)
                )
                retriever = build_retriever(s, vector, KeywordRetriever(con, chunks))
                deps = GraphDeps(
                    llm=flash,
                    retriever=retriever,
                    list_documents=list_documents,
                    k=s.rerank_keep,
                    grading_mode="batched",
                    grading_workers=s.max_llm_concurrency,
                )
                facts = {f.id: f for f in load_facts(s.corpus_dir / "facts.json")}
                flash_reports.append(
                    run_demo(
                        demo_questions(list(golden.values())),
                        graph=build_graph(deps),
                        llm=flash,
                        retriever=retriever,
                        k=s.rerank_keep,
                        facts_by_id=facts,
                        owner_id=owner,
                        collection_id=cid,
                        results_dir=results,
                        max_requests=left(args.max_flash, *flash_reports),
                        dry_run=args.dry_run,
                        summary_snapshot=lambda: summary_snapshot(con, owner, cid),
                    )
                )
            if "per_chunk" in want and not stopped():
                gemma_reports.append(
                    run_cases_per_chunk(
                        cases,
                        by_id,
                        llm=gemma_isrel,
                        results_dir=results,
                        max_requests=left(args.max_gemma, *gemma_reports),
                        dry_run=args.dry_run,
                    )
                )
            if "judge" in want and not stopped():
                j2 = run_judge_test(
                    judge_questions,
                    version="judge-2",
                    llm=gemma_judge,
                    answers_path=answers,
                    results_dir=results,
                    max_requests=left(args.max_gemma, *gemma_reports),
                    dry_run=args.dry_run,
                )
                gemma_reports.append(j2)
                if j2.stopped is None and not stopped():  # judge-1 only after a full judge-2
                    gemma_reports.append(
                        run_judge_test(
                            judge_questions,
                            version="judge-1",
                            llm=gemma_judge,
                            answers_path=answers,
                            results_dir=results,
                            max_requests=left(args.max_gemma, *gemma_reports),
                            dry_run=args.dry_run,
                        )
                    )

        for r in flash_reports + gemma_reports:
            print(format_plan(r) if args.dry_run else r)
            if r.failed:
                print(f"FAILED (skipped, recorded): {', '.join(r.failed)}")
            if r.parse_failed:
                print(f"PARSE FAILURES (recorded as rows): {', '.join(r.parse_failed)}")
            if r.stopped in FAILED or r.stopped == "parse_failures":
                print(f"STOPPED: {r.stopped}: {r.error}")
                code = 1
        if args.dry_run:
            totals = (
                ("flash-lite", flash_reports, STAGE_MAX_FLASH),
                ("Gemma", gemma_reports, STAGE_MAX_GEMMA),
            )
            for name, reports, top in totals:
                send = sum(r.would_send for r in reports)
                cached = sum(r.cached for r in reports)
                print(f"{name}: to send {send}, cached {cached} (stage maximum {top})")
                if send > top:
                    print(f"STOP: {name} above the stage maximum")
                    code = 1
            if "per_chunk" in want:
                rpm, tpm, _ = s.model_limits[D023_GEMMA_MODEL]
                msgs = [isrel_chunk_messages(c.question, by_id[c.chunk_id]) for c in cases]
                print("token plan per_chunk:", tpm_plan(msgs, rpm - s.rate_limit_margin, tpm))
            if "judge" in want:
                rpm, tpm, _ = s.model_limits[D022_JUDGE_MODEL]
                stored = {r["id"]: r["answer"] for r in read_rows(answers)}
                msgs = [
                    b(q, stored[q.id])
                    for b in (judge2_messages, judge_messages)
                    for q in judge_questions
                ]
                print("token plan judge:", tpm_plan(msgs, rpm - s.rate_limit_margin, tpm))
        else:
            report_results(results, owner_verdicts)
    finally:
        end_summary = summary_snapshot(con, owner, cid)
        con.close()
        print("summary fields unchanged:", end_summary == start_summary)
        assert_storage_unchanged(storage, before)
        print("original storage unchanged: True")
        if not args.dry_run:
            subprocess.run(
                [sys.executable, str(Path(__file__).with_name("usage.py")), "--attempts"]
            )
    return code


def report_results(results: Path, owner_verdicts) -> None:
    a = b = None
    if (results / BATCHED_FILE).exists():
        a = isrel_scores(flat_pairs(read_rows(results / BATCHED_FILE)))
        print("IsREL (a) batched flash-lite:", a)
    if (results / PER_CHUNK_FILE).exists():
        b = isrel_scores(flat_pairs(read_rows(results / PER_CHUNK_FILE)))
        print("IsREL (b) per-chunk Gemma:", b)
    if a and b:
        print("D-023:", d023_decision(a, b))
    if (results / DEMO_FILE).exists():
        print("demo:", demo_scores(read_rows(results / DEMO_FILE)))
    for version in ("judge-2", "judge-1"):
        path = results / results_file(version)
        if path.exists():
            score = agreement(read_rows(path), owner_verdicts)
            print(f"{version} on Gemma:", score)
            if version == "judge-2":
                print("D-022:", d022_decision(score))


if __name__ == "__main__":
    sys.exit(main())
