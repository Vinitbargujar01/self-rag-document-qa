"""Phase 3 retrieval eval CLI: a thin wrapper around eval/retrieval_eval.py (D-044).

Offline, 0 requests. Reads the Phase 1 index read-only (D-037), compares against the stored
Phase 2 file eval/results/baseline_retrieval.jsonl, writes eval/results/phase3_<config>.jsonl
and exits 1 if storage changed.

  env -u GOOGLE_API_KEY -u GEMINI_API_KEY HF_HUB_OFFLINE=1 \\
      uv run python scripts/run_retrieval_eval.py --config vector
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # local models only; never downloads
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings  # noqa: E402
from app.ingestion.chunk import get_tokenizer  # noqa: E402
from app.ingestion.embed import BgeEmbedder  # noqa: E402
from app.retrieval.keyword import KeywordRetriever  # noqa: E402
from app.retrieval.naive import load_chunks, open_readonly, open_retriever  # noqa: E402
from app.retrieval.rerank import (  # noqa: E402
    chunks_over_limit,
    load_cross_encoder,
    median_question,
)
from eval.baseline_run import RETRIEVAL_FILE, StorageChangedError, read_rows  # noqa: E402
from eval.retrieval_eval import (  # noqa: E402
    CONFIGS,
    WATCHED,
    baseline_from_phase2,
    build_retriever,
    compare,
    config_settings,
    context_builder,
    eval_rows,
    format_report,
    format_table,
    gate,
    guarded,
    summarize,
    write_rows,
)
from eval.schema import load_facts, load_golden  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=[*CONFIGS, "all"], required=True)
    parser.add_argument("--collection", default="benchmark")
    args = parser.parse_args()

    s = get_settings()
    owner, storage = s.default_owner_id, s.storage_dir
    results = s.corpus_dir.parent / "results"
    questions = load_golden(s.golden_path)
    facts = {f.id: f for f in load_facts(s.corpus_dir / "facts.json")}
    baseline = baseline_from_phase2(read_rows(results / RETRIEVAL_FILE))
    base_summary = summarize(baseline)

    def run(cs) -> list[dict]:
        con = open_readonly(storage / "app.sqlite")
        try:
            row = con.execute(
                "SELECT id FROM collections WHERE owner_id = ? AND name = ?",
                (owner, args.collection),
            ).fetchone()
            if row is None:
                parser.error(f"no collection {args.collection!r} for owner {owner!r}")
            cid = row["id"]
            with tempfile.TemporaryDirectory(prefix="selfrag-chroma-") as tmp:
                embedder = BgeEmbedder(s.embedding_model)
                vector = open_retriever(storage, Path(tmp), owner, cid, embedder)
                chunks = load_chunks(con, owner, cid)
                keyword = KeywordRetriever(con, chunks)
                tokenizer = get_tokenizer(s.embedding_model)
                scorer = None
                if cs.reranker == "cross_encoder":
                    # loaded before the timed loop: load time is not in seconds per question
                    scorer = load_cross_encoder(
                        cs.reranker_model, cs.reranker_device, cs.reranker_max_tokens
                    )
                    question = median_question([q.question for q in questions])
                    over = chunks_over_limit(
                        question,
                        chunks,
                        lambda a, b: len(scorer.tokenizer(a, b)["input_ids"]),
                        cs.reranker_max_tokens,
                        cs.reranker_text,
                    )
                    print(
                        f"reranker {cs.reranker_model} on {cs.reranker_device}, "
                        f"reads {cs.reranker_text}: "
                        f"{len(over)}/{len(chunks)} chunks exceed {cs.reranker_max_tokens} "
                        f"tokens with the median-length question {question!r}: {over}"
                    )
                return eval_rows(
                    questions,
                    retriever=build_retriever(cs, vector, keyword, scorer),
                    owner_id=owner,
                    collection_id=cid,
                    facts_by_id=facts,
                    count_tokens=tokenizer.count,
                    build_context=context_builder(cs, chunks, tokenizer.count),
                )
        finally:
            con.close()

    names = list(CONFIGS) if args.config == "all" else [args.config]
    table = []
    for name in names:
        cs = config_settings(s, name)
        try:
            rows = guarded(storage, lambda cs=cs: run(cs))
        except StorageChangedError as exc:
            print(f"STOP: {exc}")
            return 1
        path = write_rows(results, name, rows)
        summary = summarize(rows)
        watched = {r["id"]: r["hit_at_5"] for r in rows if r["id"] in WATCHED}
        verdict = gate(summary, base_summary, watched)
        table.append((name, summary, verdict))
        if args.config != "all":
            print(format_report(name, summary, compare(rows, baseline), verdict))
        print(f"{name}: storage unchanged (D-037 fingerprint); rows written to {path}")
    if args.config == "all":
        print(format_table(table))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
