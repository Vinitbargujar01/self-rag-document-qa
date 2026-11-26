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
