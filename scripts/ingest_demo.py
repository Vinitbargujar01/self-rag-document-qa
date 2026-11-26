"""Ingest a folder into a collection with the real pipeline and print the parse report.

    uv run --env-file .env python scripts/ingest_demo.py eval/corpus

Uses storage/ (SQLite, Chroma, files), local BGE embeddings, and Gemini only for the
per-document summaries. Re-running skips duplicates and spends no Gemini requests.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings  # noqa: E402
from app.ingestion.service import build_service  # noqa: E402
from app.ingestion.summarize import locator_label  # noqa: E402

SUFFIXES = {".pdf", ".docx", ".md", ".txt"}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--collection", default="benchmark")
    parser.add_argument("--owner", default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    if not os.environ.get("GOOGLE_API_KEY"):
        print("GOOGLE_API_KEY is not set: run with  uv run --env-file .env python ...")
        return 2

    settings = get_settings()
    owner = args.owner or settings.default_owner_id
    service = build_service(settings)
    llm = service.llm
    sent0, hits0 = llm.requests_sent, llm.cache_hits
    recovered = service.recover()
    cid = service.get_or_create_collection(owner, args.collection)

    files = sorted(p for p in args.folder.iterdir() if p.suffix.lower() in SUFFIXES)
    queued, duplicates = [], 0
    for path in files:
        result = service.upload(owner, cid, path.name, path.read_bytes())
        if result.status == "duplicate":
            duplicates += 1
        else:
            queued.append(result.document_id)
    start = time.monotonic()
    service.process_pending()
    elapsed = time.monotonic() - start

    print(f"collection '{args.collection}' ({cid}), owner '{owner}'")
    print(
        f"{len(files)} files: {len(queued)} new, {duplicates} duplicates skipped"
        + (f", {recovered} interrupted jobs recovered" if recovered else "")
    )
    header = (
        f"{'file':38} {'status':10} {'kind':5} {'pages':>5} {'chunks':>6} {'max tok':>7} "
        f"{'tables':>6} {'summary':>8}  empty pages / notes"
    )
    print(header)
    print("-" * len(header))
    for doc in service.list_documents(owner, cid):
        r = service.parse_report(owner, doc["id"])
        notes = []
        if r.get("empty_pages"):
            notes.append(f"no text on p.{', p.'.join(map(str, r['empty_pages']))}")
        notes += r.get("warnings") or []
        notes += r.get("validation_notes") or []
        if r.get("error"):
            notes.append(r["error"])
        summary = r["summary_status"]
        if summary == "done":
            summary = f"{r.get('summary_sentences', 0)} sent."
        elif summary == "pending":
            next_at = r.get("summary_next_at")
            when = time.strftime("%H:%M", time.localtime(next_at)) if next_at else "now"
            notes.append(f"summary pending, next try {when}: {r.get('summary_error') or ''}")
        print(
            f"{doc['file_name'][:38]:38} {doc['status']:10} {doc['kind']:5} "
            f"{r.get('pages') or '-':>5} {doc['chunks']:>6} {r.get('max_chunk_tokens', '-'):>7} "
            f"{r.get('tables', '-'):>6} {summary:>8}  {'; '.join(notes)}"
        )
    print(
        f"\nGemini requests this run: {llm.requests_sent - sent0} "
        f"(cache hits: {llm.cache_hits - hits0}); processing time {elapsed:.1f} s"
    )
    today = llm.usage.requests_today(settings.summarizer_model)
    print(
        f"{settings.summarizer_model} requests today: {today} of a budget of "
        f"{llm.daily_budget(settings.summarizer_model)}"
    )

    first = service.list_documents(owner, cid)[0]
    sentences = service.summary(owner, first["id"])[:3]
    if sentences:
        print(f"\nSummary sample ({first['file_name']}):")
        for text, locs in sentences:
            print(f"  - {text} [{', '.join(locator_label(loc) for loc in locs)}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
