"""Shared fixtures. The default run is offline: no Gemini calls and no model downloads."""

from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # BGE must already be cached (scripts/fetch_models.py)
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from app.config import Settings, get_settings  # noqa: E402
from app.ingestion.chunk import get_tokenizer  # noqa: E402
from app.ingestion.embed import FakeEmbedder  # noqa: E402
from app.ingestion.service import IngestionService  # noqa: E402
from app.ingestion.summarize import SummaryOutput, SummarySentence  # noqa: E402
from app.llm import LLMClient, UsageStore  # noqa: E402
from app.storage.db import Database  # noqa: E402
from app.storage.files import FileStore  # noqa: E402
from app.storage.vectors import ChromaStore  # noqa: E402

CORPUS = get_settings().corpus_dir


@pytest.fixture(autouse=True)
def _no_api_key_unless_live(request, monkeypatch):
    """Belt and braces: non-live tests can't reach Gemini even by accident."""
    if request.node.get_closest_marker("live") is None:
        monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)


class FakeClock:
    def __init__(self) -> None:
        self.t = 1000.0
        self.slept: list[float] = []

    def time(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.t += seconds


class FakeSummaryBackend:
    """Returns one sentence per passage tag it sees, plus one sentence with a bogus tag."""

    def __init__(self) -> None:
        self.calls: list[list[tuple[str, str]]] = []

    def invoke_structured(self, model, schema, messages, temperature):
        self.calls.append(messages)
        human = messages[-1][1]
        tags = list(dict.fromkeys(re.findall(r"\bS\d+\b", human)))
        sentences = [SummarySentence(text=f"Point from {t}.", sources=[t]) for t in tags[:6]]
        sentences.append(SummarySentence(text="Unsupported sentence.", sources=["S9999"]))
        return SummaryOutput(sentences=sentences), 100, 20


@pytest.fixture(scope="session")
def tokenizer():
    return get_tokenizer(get_settings().embedding_model)


@pytest.fixture
def settings(tmp_path) -> Settings:
    return get_settings().model_copy(update={"storage_dir": tmp_path / "storage"})


@pytest.fixture
def fake_clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def fake_llm(settings, fake_clock) -> LLMClient:
    return LLMClient(
        settings, UsageStore(settings.storage_dir / "llm.sqlite"), FakeSummaryBackend(), fake_clock
    )


def make_service(settings: Settings, tokenizer, llm, **kwargs) -> IngestionService:
    root = settings.storage_dir
    return IngestionService(
        settings,
        Database(root / "app.sqlite"),
        ChromaStore(root / "chroma"),
        FileStore(root / "files"),
        FakeEmbedder(),
        tokenizer,
        llm,
        **kwargs,
    )


@pytest.fixture
def service(settings, tokenizer, fake_llm) -> IngestionService:
    return make_service(settings, tokenizer, fake_llm)


def corpus_bytes(name: str) -> bytes:
    return (CORPUS / name).read_bytes()


def corpus_files() -> list[Path]:
    return sorted(p for p in CORPUS.iterdir() if p.suffix in {".pdf", ".docx", ".md", ".txt"})


def build_index(service: IngestionService, owner: str, names: list[str]) -> tuple[str, dict]:
    """Ingest corpus files into a fresh collection; returns (collection id, {name: doc id})."""
    cid = service.create_collection(owner, f"c-{owner}")
    ids = {n: service.upload(owner, cid, n, corpus_bytes(n)).document_id for n in names}
    service.process_pending()
    return cid, ids


# ------------------------------------------------------------------ Phase 2 fakes
# No Phase 2 module is imported here, so the rest of the suite still collects while the
# Phase 2 tests are red. Fake outputs are built from plain dicts by schema name.


class ProviderError(Exception):
    """Shaped like google.genai's APIError (.code, .status, .message)."""

    def __init__(
        self,
        code: int = 503,
        status: str = "UNAVAILABLE",
        message: str = "This model is currently experiencing high demand.",
    ) -> None:
        super().__init__(f"{code} {status}. {message}")
        self.code, self.status, self.message = code, status, message


FAKE_OUTPUTS = {
    "BaselineAnswer": {"answer": "stub answer", "citations": [], "not_found": False},
    "JudgeVerdict": {"verdict": "correct", "premise_rejected": None, "reason": "stub"},
}


class FakeAnswerBackend:
    """Deterministic stand-in for Gemini in Phase 2 tests; never touches the network.

    respond(schema, messages) -> model instance (default: FAKE_OUTPUTS by schema name).
    fail_calls: 1-based call numbers that raise fail_code (default 503). step_seconds:
    simulated latency.
    """

    def __init__(
        self, respond=None, fail_calls=(), clock=None, step_seconds: float = 0.0, fail_code=503
    ):
        self.respond = respond
        self.fail_calls = set(fail_calls)
        self.fail_code = fail_code
        self.clock = clock
        self.step_seconds = step_seconds
        self.calls: list[tuple[str, list[tuple[str, str]]]] = []

    def invoke_structured(self, model, schema, messages, temperature):
        self.calls.append((schema.__name__, messages))
        if self.clock is not None and self.step_seconds:
            self.clock.sleep(self.step_seconds)
        if len(self.calls) in self.fail_calls:
            if self.fail_code == 429:
                raise ProviderError(429, "RESOURCE_EXHAUSTED", "You exceeded your current quota.")
            raise ProviderError()
        if self.respond is not None:
            return self.respond(schema, messages), 100, 20
        return schema.model_validate(FAKE_OUTPUTS[schema.__name__]), 100, 20


@pytest.fixture
def answer_llm(settings, fake_clock):
    """Factory: a fresh LLMClient (new breaker state, like a new process) on one shared
    usage/cache store, with retries 0 as every Phase 2 live run requires."""

    def build(backend: FakeAnswerBackend | None = None, **overrides):
        s = settings.model_copy(update={"max_llm_retries": 0, **overrides})
        backend = backend or FakeAnswerBackend(clock=fake_clock)
        llm = LLMClient(s, UsageStore(s.storage_dir / "llm.sqlite"), backend, fake_clock)
        return llm, backend

    return build
