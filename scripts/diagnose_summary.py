"""Diagnose the summary calls that keep failing, with a hard cap of 4 Gemini requests.

    # offline: rebuild the failing calls and print the plan (0 requests)
    HF_HUB_OFFLINE=1 uv run python scripts/diagnose_summary.py
    # live: run the decision tree (at most 4 requests, each sent exactly once)
    HF_HUB_OFFLINE=1 uv run --env-file .env python scripts/diagnose_summary.py --run

How it works
1. Offline rebuild. For each pending summary, run the real summarizer against a TEMPORARY
   COPY of the LLM cache with a backend that never sends: cached steps (e.g. the handbook's
   map batches) replay for free, and the first uncached call is captured instead of sent.
   Because the copy is thrown away, nothing is added to the real usage counter or cache.
2. Live decision tree (--run). Retries are forced to 0 and nothing is ever re-sent:
     1. control: a tiny call in the normal mode (json_schema). Fails -> stop: Gemini is down.
     2. report call, normal mode (cached on success, so retry_summaries reuses it for free).
     3. if 2 failed: report call, function_calling mode (cache off).
        if 2 worked: handbook call, normal mode.
     4. if 2 and 3 failed: handbook call, normal mode (does it reproduce?).
        if 2 failed, 3 worked: handbook call, function_calling (does the mode fix it too?).
        if 2 worked, 3 failed: handbook call, function_calling.
   Alternative-mode calls run with the cache OFF: the cache key doesn't include the output
   mode, so caching them would store their output under the normal-mode key.
Results go to eval/results/diagnose_summary.json (ignored by git).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pydantic import BaseModel, Field  # noqa: E402

from app import prompts  # noqa: E402
from app.config import Settings, get_settings  # noqa: E402
from app.ingestion.summarize import SummaryOutput, summarize_document  # noqa: E402
from app.llm import GeminiBackend, LLMClient, Messages, UsageStore, provider_error  # noqa: E402
from app.storage.db import Database  # noqa: E402

MAX_REQUESTS = 4
TARGETS = ("velmora_annual_report_2025.pdf", "northbridge_transit_handbook.pdf")
LABEL = {"velmora_annual_report_2025.pdf": "report", "northbridge_transit_handbook.pdf": "handbook"}


# ------------------------------------------------------------------ offline rebuild


class _CapturedError(Exception):
    def __init__(self, schema: type[BaseModel], messages: Messages) -> None:
        super().__init__("captured")
        self.schema, self.messages = schema, messages


class _CaptureBackend:
    """Never sends anything: raises with the messages of the first uncached call."""

    def invoke_structured(self, model, schema, messages, temperature):
        raise _CapturedError(schema, messages)


@dataclass
class Call:
    target: str  # "report" | "handbook"
    step: str  # "map" | "reduce"
    prompt_version: str
    messages: Messages
    chars: int


def rebuild_calls(settings: Settings) -> list[Call]:
    """Rebuild the first uncached summary call of each target document, offline."""
    from app.ingestion.service import IngestionService  # chunk loading lives there

    db = Database(settings.storage_dir / "app.sqlite")
    loader = IngestionService.__new__(IngestionService)  # only _load_chunks is used
    loader.db = db
    tmp = Path(tempfile.mkdtemp(prefix="diag-cache-"))
    try:
        shutil.copy(settings.storage_dir / "llm.sqlite", tmp / "llm.sqlite")
        offline = LLMClient(
            settings.model_copy(update={"max_llm_retries": 0}),
            UsageStore(tmp / "llm.sqlite"),
            _CaptureBackend(),
        )
        calls: list[Call] = []
        for name in TARGETS:
            doc = db.one("SELECT * FROM documents WHERE file_name = ?", (name,))
            if doc is None or doc["summary_status"] != "pending":
                print(f"skip {name}: not pending")
                continue
            chunks = loader._load_chunks(doc["id"])
            hits_before = offline.cache_hits
            try:
                summarize_document(
                    offline,
                    doc["title"] or name,
                    doc["kind"],
                    chunks,
                    settings.max_summary_map_calls,
                )
                print(f"skip {name}: every step is cached (nothing to diagnose)")
                continue
            except _CapturedError as cap:
                system, human = cap.messages[0][1], cap.messages[-1][1]
                step = "reduce" if "Partial summary sentences" in human else "map"
                version = (
                    prompts.SUMMARY_REDUCE_VERSION
                    if step == "reduce"
                    else prompts.SUMMARY_MAP_VERSION
                )
                calls.append(
                    Call(LABEL[name], step, version, cap.messages, len(system) + len(human))
                )
                print(
                    f"rebuilt {LABEL[name]} {step} call: {len(system) + len(human)} chars, "
                    f"{offline.cache_hits - hits_before} earlier steps replayed from cache"
                )
        return calls
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        db.close()


# ------------------------------------------------------------------------ live runs


class _ModeBackend(GeminiBackend):
    """GeminiBackend with a chosen structured-output method."""

    def __init__(self, timeout: float, method: str) -> None:
        super().__init__(timeout)
        self.method = method

    def _runnable(self, model, schema, temperature, api_key=None):
        from langchain_google_genai import ChatGoogleGenerativeAI

        key = (model, schema.__name__, self.method)
        if key not in self._models:
            llm = ChatGoogleGenerativeAI(
                model=model, temperature=temperature, max_retries=0, timeout=self.timeout,
                **({"google_api_key": api_key} if api_key is not None else {}),
            )  # fmt: skip
            self._models[key] = llm.with_structured_output(
                schema, method=self.method, include_raw=True
            )
        return self._models[key]

    def output_mode(self, model: str) -> str:
        return self.method


class Control(BaseModel):
    answer: str = Field(description="One word.")


@dataclass
class Result:
    n: int
    what: str
    mode: str
    ok: bool
    error: str | None
    input_tokens: int
    output_tokens: int
    seconds: float
    sentences: int | None


class Runner:
    def __init__(self, settings: Settings) -> None:
        self.base = settings.model_copy(update={"max_llm_retries": 0})
        self.usage = UsageStore(settings.storage_dir / "llm.sqlite")  # the real counter
        self.sent = 0
        self.results: list[Result] = []

    def send(
        self, what: str, mode: str, schema, messages: Messages, version: str, label: str
    ) -> bool:
        if self.sent >= MAX_REQUESTS:
            raise SystemExit(f"hard cap of {MAX_REQUESTS} requests reached")
        normal = mode == "json_schema"
        client = LLMClient(
            self.base.model_copy(update={"llm_cache_enabled": normal}),
            self.usage,
            GeminiBackend(self.base.llm_timeout_seconds)
            if normal
            else _ModeBackend(self.base.llm_timeout_seconds, mode),
        )
        start = time.monotonic()
        try:
            out, info = client.structured("summarizer", schema, messages, version, label)
            ok, error = True, None
            tokens = (info.input_tokens, info.output_tokens)
            sentences = len(out.sentences) if isinstance(out, SummaryOutput) else None
        except Exception as exc:  # noqa: BLE001 - every outcome is recorded
            ok, error, tokens, sentences = False, provider_error(exc), (0, 0), None
        self.sent += client.requests_sent
        if client.cache_hits:
            print(f"   (answered from cache: no request sent for {what})")
        r = Result(
            len(self.results) + 1,
            what,
            mode,
            ok,
            error,
            *tokens,
            round(time.monotonic() - start, 1),
            sentences,
        )
        self.results.append(r)
        status = "OK  " if ok else "FAIL"
        print(
            f"{r.n}. {status} {what:22} {mode:16} in={r.input_tokens:<6} "
            f"out={r.output_tokens:<5} {r.seconds:>5}s  {error or ''}"
        )
        return ok


def run(settings: Settings, calls: list[Call]) -> list[Result]:
    by_target = {c.target: c for c in calls}
    rep, hb = by_target.get("report"), by_target.get("handbook")
    r = Runner(settings)
    control = [("system", "Answer with one word."), ("human", "Reply with the word: ready.")]
    version = f"diag-control-{time.time():.0f}"
    if not r.send("control", "json_schema", Control, control, version, "control"):
        print("Control failed: Gemini itself is failing right now. Stopped after 1 request.")
        return r.results

    def call(c: Call, mode: str) -> bool:
        what = f"{c.target} {c.step}"
        return r.send(what, mode, SummaryOutput, c.messages, c.prompt_version, f"summary {c.step}")

    rep_ok = call(rep, "json_schema") if rep else None
    if hb is None:
        if rep_ok is False:
            call(rep, "function_calling")
        return r.results
    if rep_ok is False:
        alt_ok = call(rep, "function_calling")
        call(hb, "function_calling" if alt_ok else "json_schema")
    elif not call(hb, "json_schema"):
        call(hb, "function_calling")
    return r.results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run", action="store_true", help="send requests (max 4)")
    args = parser.parse_args()
    settings = get_settings()
    calls = rebuild_calls(settings)
    for c in calls:
        print(f"\n--- {c.target} {c.step} (prompt {c.prompt_version}, {c.chars} chars) ---")
        print(c.messages[-1][1][:600] + (" ..." if len(c.messages[-1][1]) > 600 else ""))
    if not args.run:
        print(f"\nDry run: 0 requests sent. Re-run with --run to send at most {MAX_REQUESTS}.")
        return 0
    if not os.environ.get("GOOGLE_API_KEY"):
        print("GOOGLE_API_KEY is not set: run with  uv run --env-file .env python ...")
        return 2
    before = UsageStore(settings.storage_dir / "llm.sqlite").requests_today(
        settings.summarizer_model
    )
    print(f"\nLive run: {settings.summarizer_model}, {before} requests used today\n")
    results = run(settings, calls)
    out = settings.storage_dir.parent / "eval" / "results" / "diagnose_summary.json"
    out.write_text(json.dumps([asdict(x) for x in results], indent=2))
    after = UsageStore(settings.storage_dir / "llm.sqlite").requests_today(
        settings.summarizer_model
    )
    print(
        f"\nRequests sent: {after - before} (cap {MAX_REQUESTS}); today: {after}. "
        f"Saved {out.relative_to(settings.storage_dir.parent)}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
