"""Phase 2 baseline runner CLI: a thin wrapper around eval/baseline_run.py (D-037 to D-039).

It only parses flags and wires the real objects (read-only SQLite, a temp copy of Chroma,
local BGE, the Gemini client); all decisions live in eval/baseline_run.py, which is tested.

  # 0 requests: retrieval metrics with local BGE
  HF_HUB_OFFLINE=1 uv run python scripts/run_baseline.py --stage retrieval
  # 0 requests: the D-038 table from eval/results (writes baseline_scores.json)
  uv run python scripts/run_baseline.py --stage score
  # 0 requests: how many are already answered, cached, and to send
  HF_HUB_OFFLINE=1 uv run python scripts/run_baseline.py --stage generate --dry-run
  # live: at most N requests; retries must be 0; after a 503 it waits 60 s (D-043)
  HF_HUB_OFFLINE=1 SELFRAG_MAX_LLM_RETRIES=0 SELFRAG_CIRCUIT_COOLDOWN_SECONDS=60 \\
      uv run --env-file .env \\
      python scripts/run_baseline.py --stage generate --only A01,U01 --max-requests 2
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # embeddings never download anything
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings  # noqa: E402
from app.ingestion.embed import BgeEmbedder  # noqa: E402
from app.llm import get_llm_client  # noqa: E402
from app.retrieval.naive import open_readonly, open_retriever  # noqa: E402
from eval.baseline_run import (  # noqa: E402
    ANSWERS_FILE,
    JUDGED_FILE,
    RETRIEVAL_FILE,
    SCORES_FILE,
    assert_storage_unchanged,
    baseline_settings,
    format_plan,
    format_scores,
    read_rows,
    retrieval_summary,
    run_generate,
    run_judge,
    run_retrieval,
    score_baseline,
    storage_fingerprint,
    summary_snapshot,
)
from eval.schema import load_facts, load_golden  # noqa: E402

FAILED = {"failure", "failures_in_a_row", "failures_per_run", "failure_limit", "summary_changed"}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage", choices=("retrieval", "generate", "judge", "score"), required=True
    )
    parser.add_argument("--only", help="comma-separated golden ids (default: all)")
    parser.add_argument("--max-requests", type=int, help="hard cap; required for live stages")
    parser.add_argument("--dry-run", action="store_true", help="send nothing; print the plan")
    parser.add_argument("--collection", default="benchmark")
    args = parser.parse_args()

    s = baseline_settings(get_settings())  # vector, no expansion, budget or reranker
    owner, storage = s.default_owner_id, s.storage_dir
    results = s.corpus_dir.parent / "results"
    questions = load_golden(s.golden_path)
    if args.only:
        wanted = args.only.split(",")
        unknown = set(wanted) - {q.id for q in questions}
        if unknown:
            parser.error(f"unknown ids: {sorted(unknown)}")
        questions = [q for q in questions if q.id in wanted]

    if args.stage == "score":  # 0 requests: reads only eval/results, never storage
        scores = score_baseline(
            read_rows(results / ANSWERS_FILE),
            read_rows(results / JUDGED_FILE),
            read_rows(results / RETRIEVAL_FILE),
        )
        (results / SCORES_FILE).write_text(json.dumps(scores, indent=2) + "\n", "utf-8")
        print(format_scores(scores))
        for key in ("unanswerable_judge_conflicts", "passed_but_missed_refusal", "missing"):
            print(f"{key}: {scores[key]}")
        print(f"verdicts: {scores['verdicts']}")
        return 0

    before = storage_fingerprint(storage)
    con = open_readonly(storage / "app.sqlite")
    row = con.execute(
        "SELECT id FROM collections WHERE owner_id = ? AND name = ?", (owner, args.collection)
    ).fetchone()
    if row is None:
        parser.error(f"no collection {args.collection!r} for owner {owner!r}")
    cid = row["id"]
    start_summary = summary_snapshot(con, owner, cid)
    live = args.stage != "retrieval" and not args.dry_run
    code = 0
    try:
        with tempfile.TemporaryDirectory(prefix="selfrag-chroma-") as tmp:
            if args.stage == "judge":
                retriever = None
            else:
                embedder = BgeEmbedder(s.embedding_model)
                retriever = open_retriever(storage, Path(tmp), owner, cid, embedder)
            if args.stage == "retrieval":
                facts = {f.id: f for f in load_facts(s.corpus_dir / "facts.json")}
                rows = run_retrieval(
                    questions,
                    retriever=retriever,
                    owner_id=owner,
                    collection_id=cid,
                    facts_by_id=facts,
                    results_dir=results,
                )
                for qtype, stats in retrieval_summary(rows).items():
                    print(qtype, {k: round(v, 3) for k, v in stats.items()})
            else:
                llm = get_llm_client()
                common = {
                    "llm": llm,
                    "results_dir": results,
                    "max_requests": args.max_requests,
                    "dry_run": args.dry_run,
                    "summary_snapshot": lambda: summary_snapshot(con, owner, cid),
                }
                if args.stage == "generate":
                    report = run_generate(
                        questions, retriever=retriever, owner_id=owner, collection_id=cid,
                        **common,
                    )  # fmt: skip
                else:
                    report = run_judge(questions, **common)
                print(format_plan(report) if args.dry_run else report)
                if report.failed:
                    print(f"FAILED (skipped, recorded): {', '.join(report.failed)}")
                if report.stopped in FAILED:
                    print(f"STOPPED: {report.stopped}: {report.error}")
                if report.stopped in FAILED or report.failed:
                    code = 1
    finally:
        end_summary = summary_snapshot(con, owner, cid)
        con.close()
        print("summary fields unchanged:", end_summary == start_summary)
        assert_storage_unchanged(storage, before)
        print("original storage unchanged: True")
        if live:
            subprocess.run(
                [sys.executable, str(Path(__file__).with_name("usage.py")), "--attempts"]
            )
    return code


if __name__ == "__main__":
    sys.exit(main())
