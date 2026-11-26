"""Retry pending summaries now (manual), stopping at the first one that doesn't succeed.

    SELFRAG_MAX_LLM_RETRIES=0 uv run --env-file .env python scripts/retry_summaries.py

Unlike the automatic retry, this ignores the scheduled retry time. It still respects the
daily budget and the circuit breaker.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings  # noqa: E402
from app.ingestion.service import build_service  # noqa: E402
from app.ingestion.summarize import locator_label  # noqa: E402


def main() -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    if not os.environ.get("GOOGLE_API_KEY"):
        print("GOOGLE_API_KEY is not set: run with  uv run --env-file .env python ...")
        return 2
    settings = get_settings()
    service = build_service(settings)
    llm = service.llm
    rows = service.db.query(
        "SELECT id, owner_id, file_name FROM documents"
        " WHERE status = 'ready' AND summary_status = 'pending' ORDER BY file_name"
    )
    print(f"{len(rows)} pending summaries; LLM retries per call: {settings.max_llm_retries}")
    code = 0
    for row in rows:
        before = llm.requests_sent
        status = service.retry_summary(row["owner_id"], row["id"])
        spent = llm.requests_sent - before
        report = service.parse_report(row["owner_id"], row["id"])
        print(f"- {row['file_name']}: {status} ({spent} requests)")
        if status != "done":
            print(f"  stopped: {report['summary_error']}")
            code = 1
            break
        for text, locs in service.summary(row["owner_id"], row["id"])[:3]:
            print(f"    {text} [{', '.join(locator_label(loc) for loc in locs)}]")
    model = settings.summarizer_model
    print(
        f"Gemini requests this run: {llm.requests_sent} (cache hits: {llm.cache_hits}); "
        f"{model} today: {llm.usage.requests_today(model)} of {llm.daily_budget(model)}"
    )
    return code


if __name__ == "__main__":
    sys.exit(main())
