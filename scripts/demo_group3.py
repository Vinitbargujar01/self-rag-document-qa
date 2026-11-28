"""Group 3 CLI (D-060): IsREL v2 cases (25 + 3 premise), splitter cases (20), rewrite cases
(10), the gate, then the 12 demo questions (D-048) through the full graph. A thin wrapper
around eval/group3_demo.py, tested offline. Storage is read only (D-037).

Run the report summary retry FIRST, as its own command (1 request, retries 0):
  HF_HUB_OFFLINE=1 SELFRAG_MAX_LLM_RETRIES=0 uv run --env-file .env \\
      python scripts/retry_summaries.py

Then:
  # 0 requests: per part, already done, cached and to send (demo: worst case, capped)
  env -u GOOGLE_API_KEY -u GEMINI_API_KEY HF_HUB_OFFLINE=1 \\
      uv run python scripts/demo_group3.py --dry-run
  # live, after the owner's OK: retries 0, a 503 waits 60 s (D-043)
  HF_HUB_OFFLINE=1 SELFRAG_MAX_LLM_RETRIES=0 SELFRAG_CIRCUIT_COOLDOWN_SECONDS=60 \\
      uv run --env-file .env python scripts/demo_group3.py --max-flash N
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
from app.graph.build import build_graph  # noqa: E402
from app.ingestion.embed import BgeEmbedder  # noqa: E402
from app.llm import GeminiBackend, LLMClient, UsageStore  # noqa: E402
from app.retrieval.keyword import KeywordRetriever  # noqa: E402
from app.retrieval.naive import load_chunks, open_readonly, open_retriever  # noqa: E402
from app.retrieval.overview import OverviewPaths, sqlite_summaries  # noqa: E402
from eval.analyze_demo import demo_questions  # noqa: E402
from eval.baseline_run import (  # noqa: E402
    assert_storage_unchanged,
    format_plan,
    read_rows,
    storage_fingerprint,
    summary_snapshot,
)
from eval.group3_demo import (  # noqa: E402
    DEMO_CAP,
    DEMO_FILE,
    FAILED,
    ISREL_FILE,
    REWRITE_FILE,
    SPLIT_FILE,
    STAGE_MAX_FLASH,
    check_cap,
    demo_scores,
    gate,
    group3_deps,
    isrel_scores,
    load_rewrite_cases,
    load_split_cases,
    premise_cases,
    rewrite_scores,
    run_group3_demo,
    run_isrel_cases,
    run_rewrite_cases,
    run_sequence,
    run_split_cases,
    split_scores,
)
from eval.isrel_demo import load_cases  # noqa: E402
from eval.retrieval_eval import build_retriever  # noqa: E402
from eval.schema import load_golden  # noqa: E402


def scores(results: Path) -> tuple[dict, dict, dict]:
    def read(name, fn):
        path = results / name
        return fn(read_rows(path)) if path.exists() else {}

    return (
        read(ISREL_FILE, isrel_scores),
        read(SPLIT_FILE, split_scores),
        read(REWRITE_FILE, rewrite_scores),
    )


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
    print(
        f"models: isrel {llm.model_for('isrel')} (prompt v{s.isrel_prompt}); "
        f"splitter {llm.model_for('splitter')}; rewrite {llm.model_for('rewrite')}"
    )
    chunks = load_chunks(con, owner, cid)
    by_id = {c.chunk_id: c for c in chunks}
    isrel_cases = load_cases() + premise_cases()
    missing = [c.chunk_id for c in isrel_cases if c.chunk_id not in by_id]
    if missing:
        parser.error(f"IsREL case chunks not in the index: {missing}")
    start_summary = summary_snapshot(con, owner, cid)
    sent: list = []
    code = 0

    def left() -> int | None:
        return None if args.max_flash is None else args.max_flash - sum(r.sent for r in sent)

    def step(fn):
        def run():
            r = fn()
            sent.append(r)
            return r

        return run

    try:
        with tempfile.TemporaryDirectory(prefix="selfrag-chroma-") as tmp:
            embedder = BgeEmbedder(s.embedding_model)
            vector = open_retriever(storage, Path(tmp), owner, cid, embedder)
            retriever = build_retriever(s, vector, KeywordRetriever(con, chunks))
            overview = OverviewPaths(
                sqlite_summaries(con), embedder, min_score=s.overview_min_score,
                margin=s.overview_margin, per_doc=s.overview_sentences_per_doc,
            )  # fmt: skip
            deps = group3_deps(s, llm=llm, retriever=retriever, list_documents=list_documents,
                               overview=overview)  # fmt: skip
            questions = demo_questions(load_golden(s.golden_path))
            common = {"llm": llm, "results_dir": results, "dry_run": args.dry_run}
            steps = [
                ("isrel", step(lambda: run_isrel_cases(isrel_cases, by_id, max_requests=left(),
                                                       prompt=s.isrel_prompt, **common))),
                ("split", step(lambda: run_split_cases(load_split_cases(), max_requests=left(),
                                                       max_targets=s.max_comparison_targets,
                                                       **common))),
                ("rewrite", step(lambda: run_rewrite_cases(load_rewrite_cases(),
                                                           max_requests=left(), **common))),
            ]  # fmt: skip

            def demo():
                cap = None if left() is None else min(left(), DEMO_CAP)
                return step(lambda: run_group3_demo(
                    questions, graph=build_graph(deps), llm=llm, owner_id=owner,
                    collection_id=cid, results_dir=results, max_requests=cap,
                    max_llm_calls=s.max_llm_calls_per_question, dry_run=args.dry_run,
                    summary_snapshot=lambda: summary_snapshot(con, owner, cid),
                ))()  # fmt: skip

            def gate_ok() -> bool:
                if args.dry_run:
                    return True  # the dry run shows the demo's plan too
                ok = gate(*scores(results))
                if not ok:
                    print("GATE: demo not run; isrel_prompt stays as is until the owner decides")
                return ok

            seq = run_sequence(steps, gate_ok=gate_ok, demo=demo)
        for r in seq.reports:
            print(format_plan(r) if args.dry_run else r)
            if r.failed:
                print(f"FAILED (skipped, recorded): {', '.join(r.failed)}")
            if r.stopped in FAILED:
                print(f"STOPPED: {r.stopped}: {r.error}")
                code = 1
        if args.dry_run:
            cases = sum(r.would_send for r in seq.reports if r.stage != "group3_demo")
            demo_worst = sum(r.would_send for r in seq.reports if r.stage == "group3_demo")
            total = cases + min(demo_worst, DEMO_CAP)
            print(
                f"flash-lite: cases to send {cases}; demo worst case {demo_worst}, capped at "
                f"{DEMO_CAP}; at most {total} (stage maximum {STAGE_MAX_FLASH})"
            )
            if total > STAGE_MAX_FLASH:
                print("STOP: above the stage maximum")
                code = 1
        else:
            isrel, split, rewrite = scores(results)
            print("IsREL v2 cases:", isrel)
            print("splitter cases:", split)
            print("rewrite cases:", rewrite)
            print("gate:", gate(isrel, split, rewrite))
            if (results / DEMO_FILE).exists():
                print("demo:", demo_scores(read_rows(results / DEMO_FILE)))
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
