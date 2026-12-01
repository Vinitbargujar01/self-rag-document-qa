"""The quick check, as a command (Phase 8 Task 12, D-073, D-075). Runs against the app's own data
folder, never the benchmark's storage/.

  # 0 requests: what a run would do (approve these numbers first)
  env -u GOOGLE_API_KEY -u GEMINI_API_KEY HF_HUB_OFFLINE=1 SELFRAG_STORAGE_DIR=appdata \\
      uv run python scripts/demo_quickcheck.py --document halcyon7_user_manual.docx --dry-run
  # live, after the owner's yes: retries 0; the key comes only from .env
  HF_HUB_OFFLINE=1 SELFRAG_MAX_LLM_RETRIES=0 SELFRAG_STORAGE_DIR=appdata \\
      uv run --env-file .env python scripts/demo_quickcheck.py \\
      --document halcyon7_user_manual.docx --max-requests 61

One request writes 3 test questions from the document's stored summary; each question then runs
through the normal pipeline (at most 20 requests each). The run stops at the first question that
fails (D-043) and prints the provider's status and message. Nothing is stored as a conversation.
Exit codes: 0 done, 1 stopped at a failure, 2 refused (nothing was sent).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # embeddings never download anything
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.api.main import check_app_storage  # noqa: E402
from app.config import Settings, get_settings  # noqa: E402
from app.ingestion.embed import ModelsMissingError, ensure_local_models  # noqa: E402
from app.keys import redact  # noqa: E402
from app.quickcheck import quick_check_estimate, run_quick_check  # noqa: E402
from app.wiring import AppServices, build_app_services  # noqa: E402


class CapReachedError(RuntimeError):
    """The run's request cap was reached, so no further question is started."""


class CappedGraph:
    """Wraps the graph so no question starts once this run has sent `cap` requests."""

    def __init__(self, graph, llm, cap: int) -> None:
        self.graph, self.llm, self.cap = graph, llm, cap

    def invoke(self, state):
        if self.llm.requests_sent >= self.cap:
            raise CapReachedError("the request cap of this run was reached; no more questions")
        return self.graph.invoke(state)


def check_demo_storage(settings: Settings) -> None:
    """The check runs on the app's data folder, never the benchmark's storage/."""
    check_app_storage(settings)


def check_live_allowed(
    settings: Settings,
    max_requests: int | None,
    *,
    requests_today: int,
    budget: int,
    has_key: bool,
) -> None:
    """Refuses a live run that is not fully safe to send (the Phase 7 conventions)."""
    if settings.max_llm_retries != 0:
        raise ValueError("a live run needs SELFRAG_MAX_LLM_RETRIES=0 (no retries)")
    if max_requests is None:
        raise ValueError("a live run needs --max-requests")
    most = quick_check_estimate(settings)["max_requests"]
    if max_requests < most:
        raise ValueError(
            f"--max-requests {max_requests} must be at least {most}: one question can use up "
            "to its call limit, so a lower cap could not be kept"
        )
    left = budget - requests_today
    if max_requests > left:
        raise ValueError(
            f"--max-requests {max_requests} is above the {left} remaining today "
            f"({requests_today} of {budget} used)"
        )
    if not has_key:
        raise ValueError("no API key: start with uv run --env-file .env (the key is never printed)")


def find_document(ingestion, owner: str, collection_name: str, file_name: str) -> tuple[str, dict]:
    collections = {c["name"]: c["id"] for c in ingestion.list_collections(owner)}
    if collection_name not in collections:
        raise LookupError(f"no collection named {collection_name!r}")
    cid = collections[collection_name]
    for doc in ingestion.list_documents(owner, cid):
        if doc["file_name"] == file_name:
            return cid, doc
    raise LookupError(f"no document named {file_name!r} in {collection_name!r}")


def real_services() -> AppServices:
    settings = get_settings()
    check_demo_storage(settings)
    ensure_local_models(settings.embedding_model)
    return build_app_services(settings)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Phase 8: the quick check on one document")
    p.add_argument(
        "--document", required=True, help="the file name, e.g. halcyon7_user_manual.docx"
    )
    p.add_argument("--collection", default="benchmark")
    p.add_argument("--dry-run", action="store_true", help="send nothing; print the plan")
    p.add_argument("--max-requests", type=int, help="the cap for a live run")
    return p


def main(argv: list[str] | None = None, *, services: AppServices | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        services = services or real_services()
        settings, llm, ingestion = services.settings, services.llm, services.ingestion
        owner = settings.default_owner_id
        cid, doc = find_document(ingestion, owner, args.collection, args.document)
    except (LookupError, RuntimeError, ModelsMissingError) as exc:
        print(f"REFUSED: {exc}")
        return 2
    if doc["status"] != "ready" or doc.get("summary_status") != "done":
        print("REFUSED: the quick check needs a ready document with a summary. "
              "Make the summary first (the Summarize button in the app).")  # fmt: skip
        return 2

    model = llm.model_for("generator")
    used, budget = llm.requests_today(model), llm.daily_budget(model)
    # A live run needs retries 0, so it is priced that way; the app, which retries failed calls,
    # can use more, and the dry run says so (review of groups 8.2 and 8.3, Important 1).
    est = quick_check_estimate(settings.model_copy(update={"max_llm_retries": 0}))
    in_app = quick_check_estimate(settings)["max_requests"]
    print(f"quick check of {args.document} (collection {args.collection})")
    per_question = settings.max_llm_calls_per_question
    print(f"questions: {est['questions']}; at most {est['max_requests']} requests, "
          f"typically about {est['typical_requests']} "
          f"(1 to write the questions, then up to {per_question} each)")  # fmt: skip
    if in_app != est["max_requests"]:
        print(f"in the app, which retries a failed call {settings.max_llm_retries} times, the same "
              f"check can use up to {in_app} requests")  # fmt: skip
    print(f"today: {used} of {budget} used; after this run at most "
          f"{used + est['max_requests']} of {budget}")  # fmt: skip
    if args.dry_run:
        print("dry run: nothing was sent")
        return 0
    try:
        check_live_allowed(
            settings, args.max_requests, requests_today=used, budget=budget,
            has_key=services.keys.status()["source"] != "none",
        )  # fmt: skip
    except ValueError as exc:
        print(f"REFUSED: {exc}")
        return 2

    start = llm.requests_sent
    summary = " ".join(text for text, _ in ingestion.summary(owner, doc["id"]))
    try:
        with services.keys.hold():
            rows = run_quick_check(
                llm=llm,
                graph=CappedGraph(services.graph, llm, start + args.max_requests),
                lookup=services.chats.lookup,
                summary=summary,
                owner_id=owner,
                collection_id=cid,
                document_id=doc["id"],
                n=est["questions"],
                deadline_s=settings.question_time_limit_seconds,
            )
    except Exception as exc:  # noqa: BLE001 - the questions could not even be written
        print(f"STOPPED: {type(exc).__name__}: {redact(str(exc))}")
        print(f"requests sent: {llm.requests_sent - start}")
        return 1
    for row in rows:
        print(f"[{row['outcome']}] {row['question']}")
        print(f"    {row['answer']}")
        for c in row["citations"]:
            print(f"    source: {c['locator']}")
    print(f"requests sent: {llm.requests_sent - start}")
    print(f"today: {llm.requests_today(model)} of {budget} used")
    failed = [r for r in rows if r["outcome"] == "error"]
    if failed:
        print(f"STOPPED at the first failure: {failed[0]['answer']}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
