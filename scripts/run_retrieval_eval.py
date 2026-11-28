"""Phase 3 retrieval eval CLI: a thin wrapper around eval/retrieval_eval.py (D-044).

Offline, 0 requests. Reads the Phase 1 index read-only (D-037), compares against the stored
Phase 2 file eval/results/baseline_retrieval.jsonl, writes eval/results/phase3_<config>.jsonl
and exits 1 if storage changed.

  env -u GOOGLE_API_KEY -u GEMINI_API_KEY HF_HUB_OFFLINE=1 \\
      uv run python scripts/run_retrieval_eval.py --config vector

--probes also prints the paraphrase probe report (eval/paraphrase_probes.jsonl, D-047).
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from contextlib import contextmanager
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
    PROBE_CONFIGS,
    PROBE_DEPTH,
    WATCHED,
    baseline_from_phase2,
    build_retriever,
    compare,
    config_settings,
    context_builder,
    eval_rows,
    format_probe_report,
    format_report,
    format_table,
    gate,
    guarded,
    load_probes,
    probe_rows,
    summarize,
    write_rows,
)
from eval.schema import load_facts, load_golden  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=[*CONFIGS, "all"], required=True)
    parser.add_argument("--collection", default="benchmark")
    parser.add_argument(
        "--probes", action="store_true", help="also print the paraphrase probe report (D-047)"
    )
    args = parser.parse_args()

    s = get_settings()
    owner, storage = s.default_owner_id, s.storage_dir
    results = s.corpus_dir.parent / "results"
    questions = load_golden(s.golden_path)
    facts = {f.id: f for f in load_facts(s.corpus_dir / "facts.json")}
    baseline = baseline_from_phase2(read_rows(results / RETRIEVAL_FILE))
    base_summary = summarize(baseline)

    @contextmanager
    def index():
        """The Phase 1 index, read-only: (collection id, vector, keyword, chunks)."""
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
                yield cid, vector, KeywordRetriever(con, chunks), chunks
        finally:
            con.close()

    def run(cs) -> list[dict]:
        with index() as (cid, vector, keyword, chunks):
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

    def run_probes() -> list[dict]:
        with index() as (cid, vector, keyword, _):
            retrievers = {
                n: build_retriever(config_settings(s, n), vector, keyword) for n in PROBE_CONFIGS
            }
            probes = load_probes(s.corpus_dir.parent / "paraphrase_probes.jsonl")
            return probe_rows(probes, retrievers, facts, owner_id=owner, collection_id=cid)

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
    if args.probes:
        try:
            probe_out = guarded(storage, run_probes)
        except StorageChangedError as exc:
            print(f"STOP: {exc}")
            return 1
        print(f"\nparaphrase probes (rank within {PROBE_DEPTH}; - = not found):")
        print(format_probe_report(probe_out))
        print("probes: storage unchanged (D-037 fingerprint)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
