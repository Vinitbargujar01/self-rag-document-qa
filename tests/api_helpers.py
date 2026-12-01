"""Phase 6: a TestClient over the real app wiring with fake LLM, fake embeddings, no network."""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from app.api.main import create_app
from app.graph.nodes import AnalyzeDecision, CondenseDecision
from app.ingestion.summarize import SummaryOutput, SummarySentence
from app.keys import ApiKeys, KeyCheck
from app.llm import LLMClient, UsageStore
from app.wiring import build_app_services
from tests.conftest import FakeClock, make_service

TOKEN = "test-token-123"
KEY_A = "AIzaFAKE-api-A-6666666666666666666666"
KEY_B = "AIzaFAKE-api-B-7777777777777777777777"
BAD_KEY = "AIzaFAKE-bad-8888888888888888888888888"


class AppBackend:
    """Chat intent for every question (answered from the document list); a summary sentence
    for summaries. Records the key of every call; can be told to fail."""

    def __init__(self) -> None:
        self.keys_used: list[str | None] = []
        self.fail_with: Exception | None = None

    def invoke_structured(self, model, schema, messages, temperature, api_key=None):
        self.keys_used.append(api_key.get_secret_value() if api_key is not None else None)
        if self.fail_with is not None:
            raise self.fail_with
        if schema is AnalyzeDecision:
            return AnalyzeDecision(intent="chat", reason="r"), 10, 2
        if schema is CondenseDecision:
            return CondenseDecision(standalone_question="Which documents?", reason="r"), 10, 2
        if schema.__name__ == "TestQuestions":  # the quick check's one question-writing request
            return schema(questions=["Which documents are here?", "What is in the log?",
                                     "How long is the summary?"]), 10, 2  # fmt: skip
        if schema is SummaryOutput:
            return SummaryOutput(sentences=[SummarySentence(text="A log.", sources=["S1"])]), 10, 2
        raise AssertionError(schema.__name__)


def fake_checker(key, settings):
    if key.strip() == BAD_KEY:
        return KeyCheck(False, f"HTTP 400 INVALID_ARGUMENT: API key not valid ({key})", [])
    if not key.strip():
        return KeyCheck(False, "the API key is empty", [])
    return KeyCheck(True, "key works for every configured model", [])


def build_client(settings, tokenizer, env_key=None):
    s = settings.model_copy(update={"max_llm_retries": 0, "llm_cache_enabled": False})
    keys = ApiKeys(env=lambda: env_key)
    backend = AppBackend()
    llm = LLMClient(s, UsageStore(s.storage_dir / "llm.sqlite"), backend, FakeClock(), keys=keys)
    ingestion = make_service(s, tokenizer, llm, auto_summarize=False)
    services = build_app_services(s, ingestion=ingestion, llm=llm, keys=keys)
    app = create_app(services, TOKEN, key_checker=fake_checker)
    client = TestClient(app, base_url="http://127.0.0.1", headers={"X-SelfRAG-Token": TOKEN})
    return client, services, backend


def sse_events(text: str) -> list[tuple[str, dict]]:
    out = []
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines() if ": " in line)
        out.append((lines["event"], json.loads(lines["data"])))
    return out
