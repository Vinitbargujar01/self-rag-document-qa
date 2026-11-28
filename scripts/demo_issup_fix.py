"""IsSUP premise fix CLI (D-063): 10 premise cases and the 25 old IsSUP cases on issup-2, then
T04 and T07 through the full graph with generate-2 + issup-2. A thin wrapper around
eval/issup_fix_demo.py, tested offline. Storage is read only (D-037).

  # 0 requests: per part, already done, cached and to send (worst case, capped)
  env -u GOOGLE_API_KEY -u GEMINI_API_KEY HF_HUB_OFFLINE=1 \\
      uv run python scripts/demo_issup_fix.py --dry-run
  # live, after the owner's yes: retries 0, a 503 waits 60 s (D-043)
  HF_HUB_OFFLINE=1 SELFRAG_MAX_LLM_RETRIES=0 SELFRAG_CIRCUIT_COOLDOWN_SECONDS=60 \\
      uv run --env-file .env python scripts/demo_issup_fix.py --max-flash 75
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
from app.retrieval.build import build_retriever  # noqa: E402
from app.retrieval.keyword import KeywordRetriever  # noqa: E402
from app.retrieval.naive import load_chunks, open_readonly, open_retriever  # noqa: E402
from app.retrieval.overview import OverviewPaths, sqlite_summaries  # noqa: E402
from eval.baseline_run import (  # noqa: E402
    assert_storage_unchanged,
    format_plan,
    read_rows,
    storage_fingerprint,
    summary_snapshot,
)
from eval.check_demo import issup_scores, load_issup_cases  # noqa: E402
from eval.group3_demo import (  # noqa: E402
    FAILED,
    demo_scores,
    group3_deps,
    run_group3_demo,
    run_sequence,  # noqa: E402
)
from eval.issup_fix_demo import (  # noqa: E402
    DEMO_FILE,
    DEMO_IDS,
    OLD_FILE,
    PREMISE_CASES,
    PREMISE_FILE,
    REAL_CEO,
    STAGE_MAX_FLASH,
    adopt_issup_v2,
    check_cap,
    lenient_ids,
    run_issup_cases_v2,
    traps_accepted,
)
from eval.schema import load_golden  # noqa: E402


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
    trial = s.model_copy(update={"generate_prompt": 2, "issup_prompt": 2})  # D-063 trial pair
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
    print("trial: generate prompt v2, issup prompt v2 (defaults stay v1 until the D-063 rule)")
    chunks = load_chunks(con, owner, cid)
    by_id = {c.chunk_id: c for c in chunks}
    premise, old = load_issup_cases(PREMISE_CASES), load_issup_cases()
    needed = {x.chunk_id for c in premise for st in c.statements for x in st.sources}
    missing = sorted(needed - set(by_id))
    if missing:
        parser.error(f"case chunks not in the index: {missing}")
    golden = {q.id: q for q in load_golden(s.golden_path)}
    questions = [golden[i] for i in DEMO_IDS]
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
            deps = group3_deps(trial, llm=llm, retriever=retriever,
                               list_documents=list_documents, overview=overview)  # fmt: skip
            common = {"llm": llm, "results_dir": results, "dry_run": args.dry_run}
            steps = [
                ("premise", step(lambda: run_issup_cases_v2(premise, by_id, max_requests=left(),
                                                            out_name=PREMISE_FILE, **common))),
                ("old", step(lambda: run_issup_cases_v2(old, by_id, max_requests=left(),
                                                        out_name=OLD_FILE, **common))),
            ]  # fmt: skip

            def demo():
                return step(lambda: run_group3_demo(
                    questions, graph=build_graph(deps), llm=llm, owner_id=owner,
                    collection_id=cid, results_dir=results, max_requests=left(),
                    max_llm_calls=s.max_llm_calls_per_question, dry_run=args.dry_run,
                    summary_snapshot=lambda: summary_snapshot(con, owner, cid),
                    out_name=DEMO_FILE,
                ))()  # fmt: skip

            seq = run_sequence(steps, gate_ok=lambda: True, demo=demo)
        for r in seq.reports:
            print(format_plan(r) if args.dry_run else r)
            if r.failed:
                print(f"FAILED (skipped, recorded): {', '.join(r.failed)}")
            if r.stopped in FAILED:
                print(f"STOPPED: {r.stopped}: {r.error}")
                code = 1
        if args.dry_run:
            total = sum(r.would_send for r in seq.reports)
            print(f"flash-lite: to send at most {total} (worst case; hard cap {STAGE_MAX_FLASH})")
        else:

            def rows(name):
                path = results / name
                return read_rows(path) if path.exists() else []

            p_rows, o_rows, d_rows = rows(PREMISE_FILE), rows(OLD_FILE), rows(DEMO_FILE)
            p, o = issup_scores(p_rows), issup_scores(o_rows)
            print("premise cases:", p, "traps accepted:", traps_accepted(p_rows))
            print("old cases:", o, "lenient:", lenient_ids(o_rows))
            print("T04/T07:", demo_scores(d_rows) if d_rows else {})
            by_q = {r["id"]: r for r in d_rows}
            t04, t07 = by_q.get("T04", {}), by_q.get("T07", {})
            print("adopt generate-2 + issup-2:", adopt_issup_v2(
                premise_correct=p.get("correct", 0), premise_n=p.get("n", 0),
                traps_accepted=traps_accepted(p_rows), old_correct=o.get("correct", 0),
                old_n=o.get("n", 0), old_lenient=lenient_ids(o_rows),
                t04_verified=t04.get("answer_kind") == "verified",
                t07_verified=t07.get("answer_kind") == "verified",
                t07_names_ceo=REAL_CEO in (t07.get("answer") or ""),
            ))  # fmt: skip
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
