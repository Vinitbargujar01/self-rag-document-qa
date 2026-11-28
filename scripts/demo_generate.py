"""Stage 4.3 CLI (D-056): the 12 demo questions (D-048) through the 4.3 graph
(analyze -> retrieve -> is_relevant -> generate_from_context). A thin wrapper around
eval/generate_demo.py, which is tested offline.

analyze and IsREL for these 12 questions are cached from 4.1 and 4.2, so only generation is
sent: at most 12 flash-lite requests (D-055); questions with no relevant chunk send nothing.
Storage is read only (D-037).

  # 0 requests: already done, cached, and to send
  env -u GOOGLE_API_KEY -u GEMINI_API_KEY HF_HUB_OFFLINE=1 \\
      uv run python scripts/demo_generate.py --dry-run
  # live, after the owner's OK: retries 0, a 503 waits 60 s (D-043); the cap is the dry
  # run's "to send"
  HF_HUB_OFFLINE=1 SELFRAG_MAX_LLM_RETRIES=0 SELFRAG_CIRCUIT_COOLDOWN_SECONDS=60 \\
      uv run --env-file .env python scripts/demo_generate.py --max-flash N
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
from eval.generate_demo import (  # noqa: E402
    DEMO_FILE,
    STAGE_MAX_FLASH,
    check_cap,
    generate_scores,
    run_generate_demo,
)
from eval.retrieval_eval import build_retriever  # noqa: E402
from eval.schema import load_facts, load_golden  # noqa: E402

FAILED = {"failure", "failures_in_a_row", "failures_per_run", "failure_limit", "summary_changed"}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-flash", type=int, help=f"flash-lite cap (≤ {STAGE_MAX_FLASH})")
    parser.add_argument("--dry-run", action="store_true", help="send nothing; print the plan")
    parser.add_argument("--collection", default="benchmark")
    args = parser.parse_args()
    if not args.dry_run:
        try:
            check_cap(args.max_flash)
        except ValueError as exc:
            parser.error(str(exc))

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
    print(f"models: analyze {llm.model_for('analyze')}; IsREL {llm.model_for('isrel')} "
          f"(batched); generator {llm.model_for('generator')}")  # fmt: skip
    chunks = load_chunks(con, owner, cid)
    golden = load_golden(s.golden_path)
    start_summary = summary_snapshot(con, owner, cid)
    code = 0
    try:
        with tempfile.TemporaryDirectory(prefix="selfrag-chroma-") as tmp:
            vector = open_retriever(storage, Path(tmp), owner, cid, BgeEmbedder(s.embedding_model))
            retriever = build_retriever(s, vector, KeywordRetriever(con, chunks))
            deps = GraphDeps(
                llm=llm,
                retriever=retriever,
                list_documents=list_documents,
                k=s.rerank_keep,
                grading_mode="batched",
                grading_workers=s.max_llm_concurrency,
            )
            facts = {f.id: f for f in load_facts(s.corpus_dir / "facts.json")}
            report = run_generate_demo(
                demo_questions(golden),
                graph=build_graph(deps, last_node="generate_from_context"),  # 4.3 graph
                llm=llm,
                retriever=retriever,
                k=s.rerank_keep,
                facts_by_id=facts,
                owner_id=owner,
                collection_id=cid,
                results_dir=results,
                max_requests=args.max_flash,
                dry_run=args.dry_run,
                summary_snapshot=lambda: summary_snapshot(con, owner, cid),
            )
        print(format_plan(report) if args.dry_run else report)
        if report.failed:
            print(f"FAILED (skipped, recorded): {', '.join(report.failed)}")
        if report.stopped in FAILED:
            print(f"STOPPED: {report.stopped}: {report.error}")
            code = 1
        if args.dry_run:
            print(f"flash-lite: to send {report.would_send}, cached {report.cached} "
                  f"(stage maximum {STAGE_MAX_FLASH})")  # fmt: skip
            if report.would_send > STAGE_MAX_FLASH:
                print("STOP: above the stage maximum")
                code = 1
        elif (results / DEMO_FILE).exists():
            print("demo:", generate_scores(read_rows(results / DEMO_FILE)))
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
