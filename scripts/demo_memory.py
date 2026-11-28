"""Phase 5 live check CLI (D-064): 25 condense cases and their gate, then F01-F04 with their
golden histories, then a 3-turn conversation through the chat service. A thin wrapper around
eval/memory_demo.py, tested offline. The real storage is only read (D-037); conversations go
to a throwaway database in a temporary folder.

  # 0 requests: minimum known calls and the worst-case reservation (information only)
  env -u GOOGLE_API_KEY -u GEMINI_API_KEY HF_HUB_OFFLINE=1 \\
      uv run python scripts/demo_memory.py --dry-run
  # live, after the owner's yes: retries 0, a 503 waits 60 s (D-043)
  HF_HUB_OFFLINE=1 SELFRAG_MAX_LLM_RETRIES=0 SELFRAG_CIRCUIT_COOLDOWN_SECONDS=60 \\
      uv run --env-file .env python scripts/demo_memory.py --max-flash 120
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

from app.chat import ChatService, lookup_from_records  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.graph.build import build_graph  # noqa: E402
from app.ingestion.embed import BgeEmbedder  # noqa: E402
from app.llm import GeminiBackend, LLMClient, UsageStore  # noqa: E402
from app.retrieval.build import build_retriever  # noqa: E402
from app.retrieval.keyword import KeywordRetriever  # noqa: E402
from app.retrieval.naive import load_chunks, open_readonly, open_retriever  # noqa: E402
from app.retrieval.overview import OverviewPaths, sqlite_summaries  # noqa: E402
from app.storage.chats import ChatStore  # noqa: E402
from eval.baseline_run import (  # noqa: E402
    assert_storage_unchanged,
    format_plan,
    read_rows,
    storage_fingerprint,
    summary_snapshot,
)
from eval.group3_demo import FAILED  # noqa: E402
from eval.memory_demo import (  # noqa: E402
    CASES_FILE,
    CONVERSATION,
    CONVERSATION_FILE,
    FOLLOWUP_FILE,
    FOLLOWUP_IDS,
    STAGE_MAX_FLASH,
    chat_database,
    check_cap,
    condense_scores,
    dry_run_verdict,
    followup_hits,
    gate,
    load_condense_cases,
    memory_deps,
    plan_counts,
    run_condense_cases,
    run_conversation,
    run_followups,
)
from eval.schema import load_facts, load_golden  # noqa: E402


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

    def document_exists(owner_id: str, document_id: str) -> bool:
        found = con.execute(
            "SELECT 1 FROM documents WHERE id = ? AND owner_id = ?", (document_id, owner_id)
        ).fetchone()
        return found is not None

    llm = LLMClient(s, UsageStore(storage / "llm.sqlite"), GeminiBackend(s.llm_timeout_seconds))
    chunks = load_chunks(con, owner, cid)
    golden = {q.id: q for q in load_golden(s.golden_path)}
    facts = {f.id: f for f in load_facts(s.corpus_dir / "facts.json")}
    followups = [golden[i] for i in FOLLOWUP_IDS]
    cases = load_condense_cases()
    start_summary = summary_snapshot(con, owner, cid)
    reports: list = []
    code = 0

    def left() -> int | None:
        return None if args.max_flash is None else args.max_flash - sum(r.sent for r in reports)

    def keep(report):
        reports.append(report)
        print(format_plan(report) if args.dry_run else report)
        if report.failed:
            print(f"FAILED (skipped, recorded): {', '.join(report.failed)}")
        if report.skipped:
            print(f"NOT RUN: {', '.join(report.skipped)}: {report.error}")
        return report

    try:
        with tempfile.TemporaryDirectory(prefix="selfrag-phase5-") as tmp:
            embedder = BgeEmbedder(s.embedding_model)
            vector = open_retriever(storage, Path(tmp) / "chroma", owner, cid, embedder)
            retriever = build_retriever(s, vector, KeywordRetriever(con, chunks))
            overview = OverviewPaths(
                sqlite_summaries(con), embedder, min_score=s.overview_min_score,
                margin=s.overview_margin, per_doc=s.overview_sentences_per_doc,
            )  # fmt: skip
            deps = memory_deps(s, llm=llm, retriever=retriever, list_documents=list_documents,
                               overview=overview)  # fmt: skip
            graph = build_graph(deps)  # condense_on_error="raise" (D-043)
            chats = ChatService(
                ChatStore(chat_database(Path(tmp), con, owner, cid), document_exists),
                graph, s, lookup_from_records(chunks), list_documents=list_documents,
            )  # fmt: skip
            guard = {"summary_snapshot": lambda: summary_snapshot(con, owner, cid)}
            common = {"llm": llm, "results_dir": results, "dry_run": args.dry_run}
            demo_kw = {"owner_id": owner, "collection_id": cid, **common, **guard,
                       "max_llm_calls": s.max_llm_calls_per_question}  # fmt: skip

            r = keep(run_condense_cases(cases, max_requests=left(),
                                        max_chars=s.condense_max_chars, **common))  # fmt: skip
            go = r.stopped not in FAILED
            if go and not args.dry_run:
                path = results / CASES_FILE
                scores = condense_scores(read_rows(path) if path.exists() else [])
                print("condense cases:", scores)
                go = gate(scores)
                print("gate (>= 23/25, no leak):", "passed" if go else "FAILED: demo not run")
                code = 0 if go else 1
            if go:
                r = keep(run_followups(followups, graph=graph, max_requests=left(), **demo_kw))
                go = r.stopped not in FAILED
            if go:
                keep(run_conversation(CONVERSATION, chats=chats, max_requests=left(), **demo_kw))
            if any(x.stopped in FAILED for x in reports):
                bad = next(x for x in reports if x.stopped in FAILED)
                print(f"STOPPED: {bad.stopped}: {bad.error}")
                code = 1

            if args.dry_run:
                counts = plan_counts(cases, followups, CONVERSATION, llm=llm,
                                     max_llm_calls=s.max_llm_calls_per_question)  # fmt: skip
                lines, code = dry_run_verdict(cap=STAGE_MAX_FLASH, **counts)
                print("\n".join(lines))
            else:
                path = results / FOLLOWUP_FILE
                f_rows = read_rows(path) if path.exists() else []

                def search(query: str):
                    hits = retriever.search(owner, cid, query, s.rerank_keep)
                    return [c for c, _ in hits]

                hits = followup_hits(
                    f_rows, search=search, k=5,
                    facts_for=lambda qid: [facts[f] for f in golden[qid].fact_ids if f in facts],
                )  # fmt: skip
                print("follow-ups:", {r["id"]: r["answer_kind"] for r in f_rows})
                print("follow-up hit@5 (0 requests; typed vs standalone, same retriever):", hits)
                path = results / CONVERSATION_FILE
                c_rows = read_rows(path) if path.exists() else []
                print("conversation:", [(r["id"], r["answer_kind"]) for r in c_rows])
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
