"""Phase 7 runs (D-069): one arm, one stage. Storage is read only (D-037); the Phase 7 cache
is eval/results/phase7/llm_cache.sqlite, so no development answer is reused.

  # 0 requests: what a run would do (approve these numbers, D-042)
  env -u GOOGLE_API_KEY -u GEMINI_API_KEY HF_HUB_OFFLINE=1 \\
      uv run python scripts/run_phase7.py --arm selfrag_full --stage answers --dry-run
  # live, after the owner's yes: retries 0, a 503 waits 60 s (D-043)
  HF_HUB_OFFLINE=1 SELFRAG_MAX_LLM_RETRIES=0 SELFRAG_CIRCUIT_COOLDOWN_SECONDS=60 \\
      uv run --env-file .env python scripts/run_phase7.py --arm selfrag_full \\
      --stage answers --max-requests N
  # retrieval scores: 0 requests, after the answers exist
  env -u GOOGLE_API_KEY -u GEMINI_API_KEY HF_HUB_OFFLINE=1 \\
      uv run python scripts/run_phase7.py --arm selfrag_full --stage retrieval
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # embeddings never download anything
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.phase7 import ARMS, RESULTS  # noqa: E402

STAGES = ("answers", "judge", "retrieval", "reset-traps")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Phase 7: one arm, one stage (D-069)")
    p.add_argument("--arm", required=True, choices=sorted(ARMS))
    p.add_argument("--stage", required=True, choices=STAGES)
    p.add_argument("--dry-run", action="store_true", help="send nothing; print the plan")
    p.add_argument("--max-requests", type=int, help="the cap for a live run")
    p.add_argument("--collection", default="benchmark")
    return p


def main(argv: list[str] | None = None) -> int:  # noqa: C901 - one linear setup
    args = build_parser().parse_args(argv)
    if args.stage == "reset-traps":  # D-071: 0 requests, local files only
        from eval.phase7 import reset_trap_verdicts

        ids = reset_trap_verdicts(RESULTS, ARMS[args.arm], dry_run=args.dry_run)
        verb = "would move" if args.dry_run else "moved"
        print(f"{args.arm}: {verb} {len(ids)} judge-1 trap verdicts aside: {', '.join(ids)}")
        return 0
    from app.chat import lookup_from_records
    from app.config import get_settings
    from app.graph.build import build_graph
    from app.ingestion.chunk import get_tokenizer
    from app.ingestion.embed import BgeEmbedder
    from app.llm import GeminiBackend, LLMClient, UsageStore
    from app.retrieval.build import build_retriever
    from app.retrieval.keyword import KeywordRetriever
    from app.retrieval.naive import load_chunks, open_readonly, open_retriever
    from app.retrieval.overview import OverviewPaths, sqlite_summaries, summary_record
    from eval.baseline_run import (
        assert_storage_unchanged,
        read_rows,
        storage_fingerprint,
        summary_snapshot,
    )
    from eval.phase7 import (
        ANSWERS,
        arm_deps,
        arm_questions,
        check_live_run,
        dry_run_lines,
        exit_code,
        recorded_run,
        run_arm_answers,
        run_arm_judge,
        run_arm_retrieval,
    )
    from eval.schema import load_facts, load_golden

    s = get_settings().model_copy(update={"llm_cache_path": RESULTS / "llm_cache.sqlite"})
    arm = ARMS[args.arm]
    owner, storage = s.default_owner_id, s.storage_dir
    llm = LLMClient(s, UsageStore(s.usage_db_path), GeminiBackend(s.llm_timeout_seconds))
    model = llm.model_for("generator")
    if not args.dry_run and args.stage != "retrieval":
        try:
            check_live_run(s, args.max_requests, requests_today=llm.requests_today(model),
                           budget=llm.daily_budget(model), results_dir=RESULTS)  # fmt: skip
        except ValueError as exc:
            print(f"REFUSED: {exc}")
            return 2

    before = storage_fingerprint(storage)
    con = open_readonly(storage / "app.sqlite")
    row = con.execute(
        "SELECT id FROM collections WHERE owner_id = ? AND name = ?", (owner, args.collection)
    ).fetchone()
    if row is None:
        print(f"no collection {args.collection!r} for owner {owner!r}")
        return 2
    cid = row["id"]
    questions = arm_questions(arm, load_golden(s.golden_path))

    def list_documents(owner_id: str, collection_id: str) -> list[dict]:
        rows = con.execute(
            "SELECT id, file_name, status FROM documents WHERE owner_id = ? AND collection_id = ?"
            " ORDER BY created_at",
            (owner_id, collection_id),
        ).fetchall()
        return [dict(r) for r in rows]

    code = 0
    with tempfile.TemporaryDirectory(prefix="selfrag-chroma-") as tmp:
        embedder = BgeEmbedder(s.embedding_model)
        records = load_chunks(con, owner, cid)
        vector = open_retriever(storage, Path(tmp), owner, cid, embedder)
        keyword = KeywordRetriever(con, records)
        if args.stage == "retrieval":
            answers = read_rows(RESULTS / arm.name / ANSWERS)
            retriever = build_retriever(
                s.model_copy(update={"retrieval_mode": arm.retrieval_mode}), vector, keyword
            )
            facts = {f.id: f for f in load_facts(s.corpus_dir / "facts.json")}
            rows = run_arm_retrieval(questions, answers, arm=arm, retriever=retriever,
                                     owner_id=owner, collection_id=cid, facts_by_id=facts,
                                     results_dir=RESULTS)  # fmt: skip
            print(f"{arm.name} retrieval: {len(rows)} rows (0 requests)")
        else:
            snapshot = lambda: summary_snapshot(con, owner, cid)  # noqa: E731

            def stage_run(fn):  # review finding 3: requests recorded however the run ends
                return (
                    fn()
                    if args.dry_run
                    else recorded_run(RESULTS, f"{arm.name} {args.stage}", llm, fn)
                )

            if args.stage == "answers":
                summaries = sqlite_summaries(con)(owner, cid, None)
                summary_records = [summary_record(d, i) for d in summaries
                                   for i, _, _ in d.sentences]  # fmt: skip
                overview = OverviewPaths(
                    sqlite_summaries(con), embedder, min_score=s.overview_min_score,
                    margin=s.overview_margin, per_doc=s.overview_sentences_per_doc,
                )  # fmt: skip
                deps = arm_deps(arm, s, llm=llm, vector=vector, keyword=keyword,
                                records=records, list_documents=list_documents,
                                overview=overview,
                                count_tokens=get_tokenizer(s.embedding_model).count)  # fmt: skip
                report = stage_run(lambda: run_arm_answers(
                    questions, arm=arm, graph=build_graph(deps), llm=llm,
                    lookup=lookup_from_records(records + summary_records), owner_id=owner,
                    collection_id=cid, results_dir=RESULTS, max_requests=args.max_requests,
                    max_llm_calls=s.max_llm_calls_per_question, dry_run=args.dry_run,
                    summary_snapshot=snapshot,
                ))  # fmt: skip
            else:
                report = stage_run(lambda: run_arm_judge(
                    questions, arm=arm, llm=llm, results_dir=RESULTS,
                    max_requests=args.max_requests, dry_run=args.dry_run,
                    summary_snapshot=snapshot))  # fmt: skip
            jobs = len(questions) - len(report.already_done)
            if args.stage == "judge":
                jobs -= len(report.skipped)
            if args.dry_run:
                lines, code = dry_run_lines(report, jobs=jobs, cap=args.max_requests or 0)
                print("\n".join(lines))
                print(f"today: {llm.requests_today(model)} of {llm.daily_budget(model)} used")
            else:
                print(report)
                if report.failed:
                    print(f"FAILED (skipped, recorded): {', '.join(report.failed)}")
                if report.stopped and report.stopped != "cap":
                    print(f"STOPPED: {report.stopped}: {report.error}")
                code = exit_code(report)  # review finding 5 (D-043)
    con.close()
    assert_storage_unchanged(storage, before)
    print("storage unchanged")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
