"""Stage 4.1 demo CLI: the 28 analyze_query grader cases and the 12 demo questions (D-048)
through the compiled graph. A thin wrapper around eval/analyze_demo.py, which is tested.

Storage is read only (D-037): read-only SQLite, a temporary copy of Chroma, local BGE.
At most 40 requests (one analyze_query call per case and per demo question).

  # 0 requests: what is already answered, cached, and to send
  env -u GOOGLE_API_KEY -u GEMINI_API_KEY HF_HUB_OFFLINE=1 \\
      uv run python scripts/demo_analyze.py --dry-run
  # live, after the owner's OK: at most N requests, retries 0, a 503 waits 60 s (D-043)
  HF_HUB_OFFLINE=1 SELFRAG_MAX_LLM_RETRIES=0 SELFRAG_CIRCUIT_COOLDOWN_SECONDS=60 \\
      uv run --env-file .env python scripts/demo_analyze.py --max-requests 40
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
from app.llm import get_llm_client  # noqa: E402
from app.retrieval.keyword import KeywordRetriever  # noqa: E402
from app.retrieval.naive import load_chunks, open_readonly, open_retriever  # noqa: E402
from eval.analyze_demo import (  # noqa: E402
    CASES_FILE,
    CASES_PATH,
    DEMO_FILE,
    STAGE_MAX_REQUESTS,
    case_scores,
    demo_questions,
    demo_scores,
    load_cases,
    run_cases,
    run_demo,
)
from eval.baseline_run import (  # noqa: E402
    assert_storage_unchanged,
    format_plan,
    read_rows,
    storage_fingerprint,
    summary_snapshot,
)
from eval.retrieval_eval import build_retriever  # noqa: E402
from eval.schema import load_golden  # noqa: E402

FAILED = {"failure", "failures_in_a_row", "failures_per_run", "failure_limit", "summary_changed"}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=("cases", "demo", "all"), default="all")
    parser.add_argument("--max-requests", type=int, help="hard cap for the whole run (live)")
    parser.add_argument("--dry-run", action="store_true", help="send nothing; print the plan")
    parser.add_argument("--collection", default="benchmark")
    args = parser.parse_args()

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

    start_summary = summary_snapshot(con, owner, cid)
    llm = get_llm_client()
    reports = []
    code = 0
    try:
        with tempfile.TemporaryDirectory(prefix="selfrag-chroma-") as tmp:
            if args.part in ("cases", "all"):
                reports.append(
                    run_cases(
                        load_cases(CASES_PATH),
                        llm=llm,
                        results_dir=results,
                        max_requests=args.max_requests,
                        dry_run=args.dry_run,
                    )  # fmt: skip
                )
            stopped = any(r.stopped in FAILED for r in reports)
            if args.part in ("demo", "all") and not stopped:
                embedder = BgeEmbedder(s.embedding_model)
                vector = open_retriever(storage, Path(tmp), owner, cid, embedder)
                keyword = KeywordRetriever(con, load_chunks(con, owner, cid))
                deps = GraphDeps(llm=llm, retriever=build_retriever(s, vector, keyword),
                                 list_documents=list_documents, k=s.rerank_keep)  # fmt: skip
                left = (
                    None
                    if args.max_requests is None
                    else args.max_requests - sum(r.sent for r in reports)
                )
                reports.append(
                    run_demo(
                        demo_questions(load_golden(s.golden_path)),
                        graph=build_graph(deps, last_node="retrieve"),  # the 4.1 graph
                        llm=llm,
                        owner_id=owner,
                        collection_id=cid,
                        results_dir=results,
                        max_requests=left,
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
            total = sum(r.would_send for r in reports)
            print(f"total to send: {total} (stage 4.1 maximum {STAGE_MAX_REQUESTS})")
            if total > STAGE_MAX_REQUESTS:
                print("STOP: more than the stage maximum")
                code = 1
        else:
            if (results / CASES_FILE).exists():
                print("cases:", case_scores(read_rows(results / CASES_FILE)))
            if (results / DEMO_FILE).exists():
                print("demo:", demo_scores(read_rows(results / DEMO_FILE)))
    finally:
        end_summary = summary_snapshot(con, owner, cid)
        con.close()
        print("summary fields unchanged:", end_summary == start_summary)
        assert_storage_unchanged(storage, before)
        print("original storage unchanged: True")
        if not args.dry_run:
            usage = str(Path(__file__).with_name("usage.py"))
            subprocess.run([sys.executable, usage, "--attempts"])
    return code


if __name__ == "__main__":
    sys.exit(main())
