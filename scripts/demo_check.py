"""Group 2 CLI (D-058): the 25 IsSUP and 25 IsUSE grader cases, then the 12 demo questions
(D-048) through the 4.6 graph. A thin wrapper around eval/check_demo.py, tested offline.

Parts, in order (--part all): issup (25 cases) -> isuse (25 cases) -> demo. The demo runs
only if both case sets ran all 25 and got at least 20 right (the gate, fixed before any
result). analyze, IsREL and generate for the demo are cached from 4.1 to 4.3. Stage maximum:
104 flash-lite. Storage is read only (D-037).

  # 0 requests: per part, already done, cached, and to send (demo: exact + worst case)
  env -u GOOGLE_API_KEY -u GEMINI_API_KEY HF_HUB_OFFLINE=1 \\
      uv run python scripts/demo_check.py --dry-run
  # live, after the owner's OK: retries 0, a 503 waits 60 s (D-043)
  HF_HUB_OFFLINE=1 SELFRAG_MAX_LLM_RETRIES=0 SELFRAG_CIRCUIT_COOLDOWN_SECONDS=60 \\
      uv run --env-file .env python scripts/demo_check.py --max-flash N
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
from eval.check_demo import (  # noqa: E402
    DEMO_FILE,
    GATE_CORRECT,
    ISSUP_FILE,
    ISUSE_FILE,
    STAGE_MAX_FLASH,
    check_cap,
    check_scores,
    demo_plan,
    gate,
    issup_scores,
    isuse_scores,
    load_issup_cases,
    load_isuse_cases,
    run_check_demo,
    run_issup_cases,
    run_isuse_cases,
)
from eval.retrieval_eval import build_retriever  # noqa: E402
from eval.schema import load_golden  # noqa: E402

FAILED = {"failure", "failures_in_a_row", "failures_per_run", "failure_limit", "summary_changed"}


def left(cap: int | None, reports) -> int | None:
    return None if cap is None else cap - sum(r.sent for r in reports)


def scores(results: Path) -> tuple[dict, dict]:
    sup = results / ISSUP_FILE
    use = results / ISUSE_FILE
    return (
        issup_scores(read_rows(sup)) if sup.exists() else {},
        isuse_scores(read_rows(use)) if use.exists() else {},
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=("issup", "isuse", "demo", "all"), default="all")
    parser.add_argument("--max-flash", type=int, help=f"flash-lite cap (≤ {STAGE_MAX_FLASH})")
    parser.add_argument("--dry-run", action="store_true", help="send nothing; print the plan")
    parser.add_argument("--collection", default="benchmark")
    args = parser.parse_args()
    if not args.dry_run:
        try:
            check_cap(args.max_flash)
        except ValueError as exc:
            parser.error(str(exc))
    want = {args.part} if args.part != "all" else {"issup", "isuse", "demo"}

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

    llm = LLMClient(s, UsageStore(storage / "llm.sqlite"), GeminiBackend(s.llm_timeout_seconds))
    print(
        f"models: issup {llm.model_for('issup')}; revise {llm.model_for('generator')}; "
        f"isuse {llm.model_for('isuse')}"
    )
    chunks = load_chunks(con, owner, cid)
    by_id = {c.chunk_id: c for c in chunks}
    start_summary = summary_snapshot(con, owner, cid)
    reports, code = [], 0

    def stopped() -> bool:
        return any(r.stopped in FAILED for r in reports)

    try:
        with tempfile.TemporaryDirectory(prefix="selfrag-chroma-") as tmp:
            if "issup" in want:
                reports.append(
                    run_issup_cases(
                        load_issup_cases(),
                        by_id,
                        llm=llm,
                        results_dir=results,
                        max_requests=left(args.max_flash, reports),
                        dry_run=args.dry_run,
                    )
                )
            if "isuse" in want and not stopped():
                reports.append(
                    run_isuse_cases(
                        load_isuse_cases(),
                        llm=llm,
                        results_dir=results,
                        max_requests=left(args.max_flash, reports),
                        dry_run=args.dry_run,
                    )
                )
            if "demo" in want and not stopped():
                vector = open_retriever(
                    storage, Path(tmp), owner, cid, BgeEmbedder(s.embedding_model)
                )
                retriever = build_retriever(s, vector, KeywordRetriever(con, chunks))
                deps = GraphDeps(
                    llm=llm,
                    retriever=retriever,
                    list_documents=list_documents,
                    k=s.rerank_keep,
                    grading_mode="batched",
                    grading_workers=s.max_llm_concurrency,
                    max_revisions=s.max_revisions,
                    max_llm_calls=s.max_llm_calls_per_question,
                )
                questions = demo_questions(load_golden(s.golden_path))
                sup, use = scores(results)
                if args.dry_run:
                    plan = demo_plan(
                        questions,
                        retriever=retriever,
                        k=s.rerank_keep,
                        llm=llm,
                        owner_id=owner,
                        collection_id=cid,
                    )
                    print("demo plan (exact first calls + worst case after them):", plan)
                if not args.dry_run and not gate(sup, use):
                    print(
                        f"GATE: demo not run (needs ≥ {GATE_CORRECT}/25 on both case sets): "
                        f"IsSUP {sup.get('correct')}/{sup.get('n')}, "
                        f"IsUSE {use.get('correct')}/{use.get('n')}"
                    )
                else:
                    reports.append(
                        run_check_demo(
                            questions,
                            graph=build_graph(deps),
                            llm=llm,
                            retriever=retriever,
                            k=s.rerank_keep,
                            owner_id=owner,
                            collection_id=cid,
                            results_dir=results,
                            max_requests=left(args.max_flash, reports),
                            dry_run=args.dry_run,
                            summary_snapshot=lambda: summary_snapshot(con, owner, cid),
                        )
                    )
        for r in reports:
            print(format_plan(r) if args.dry_run else r)
            if r.failed:
                print(f"FAILED (skipped, recorded): {', '.join(r.failed)}")
            if r.stopped in FAILED:
                print(f"STOPPED: {r.stopped}: {r.error}")
                code = 1
        if args.dry_run:
            send = sum(r.would_send for r in reports)
            print(
                f"flash-lite: to send at most {send}, cached {sum(r.cached for r in reports)} "
                f"(stage maximum {STAGE_MAX_FLASH})"
            )
            if send > STAGE_MAX_FLASH:
                print("STOP: above the stage maximum")
                code = 1
        else:
            sup, use = scores(results)
            print("IsSUP cases:", sup)
            print("IsUSE cases:", use)
            print("gate:", gate(sup, use))
            if (results / DEMO_FILE).exists():
                print("demo:", check_scores(read_rows(results / DEMO_FILE)))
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


if __name__ == "__main__":
    sys.exit(main())
