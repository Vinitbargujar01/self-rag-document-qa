"""Production review (D-082): network errors, untitled files, very long headings."""

from __future__ import annotations

import httpx
import pytest

from app.config import Settings
from app.ingestion.chunk import Chunker
from app.ingestion.parse import Block
from app.llm import (
    ProviderUnreachableError,
    RateLimitedError,
    is_retryable,
)
from tests.unit.test_llm import MODEL, Answer, ScriptedBackend, client

ASK = ("summarizer", Answer, [("human", "q")], "v1")


class ApiStatusError(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code, self.message = code, message


# ------------------------------------------------------------------ network errors


@pytest.mark.parametrize(
    "error",
    [httpx.ReadTimeout("timed out"), httpx.ConnectError("refused"),
     httpx.RemoteProtocolError("Server disconnected"), TimeoutError(), ConnectionResetError()],
)  # fmt: skip
def test_a_network_error_is_retried_and_the_next_answer_is_used(settings, error) -> None:
    backend = ScriptedBackend([error])
    answer, info = client(settings, backend).structured(*ASK)
    assert answer.value == "Q" and info.attempts == 2


def test_a_wrapped_network_error_is_still_recognised() -> None:
    outer = RuntimeError("Error calling model")
    outer.__cause__ = httpx.ReadTimeout("timed out")
    assert is_retryable(outer)


def test_a_bad_request_is_not_retried_because_its_text_has_the_digits_503() -> None:
    assert not is_retryable(ApiStatusError(400, "the input has 1503 tokens"))
    wrapped = RuntimeError("Error calling model: the input has 1503 tokens")
    wrapped.__cause__ = ApiStatusError(400, "the input has 1503 tokens")
    assert not is_retryable(wrapped)
    assert is_retryable(ApiStatusError(503, "high demand"))


def test_no_connection_is_reported_as_unreachable_and_does_not_pause_calls(settings) -> None:
    """Google was never reached, so there is no outage to wait out: once the connection is
    back, the next question must work at once."""
    backend = ScriptedBackend([httpx.ConnectError("no route")] * 4)
    c = client(settings, backend)
    with pytest.raises(ProviderUnreachableError):
        c.structured(*ASK)
    assert c.structured(*ASK)[0].value == "Q"


def test_repeated_timeouts_pause_calls_like_an_outage(settings) -> None:
    c = client(settings, ScriptedBackend([httpx.ReadTimeout("timed out")] * 4))
    with pytest.raises(RateLimitedError, match="pausing calls") as caught:
        c.structured(*ASK)
    assert not isinstance(caught.value, ProviderUnreachableError)


def test_the_ui_tells_the_user_to_check_the_connection() -> None:
    from app.quickcheck import error_hint
    from app.ui.client import ApiError
    from app.ui.streamlit_app import hint

    shown = hint(ApiError(503, "ProviderUnreachableError", f"{MODEL}: ConnectError"))
    for text in (shown, error_hint(ProviderUnreachableError("x"))):
        assert "internet connection" in text and "busy" not in text


# ------------------------------------------------------------------ long headings


class WordTokenizer:
    def count(self, text: str) -> int:
        return len(text.split()) + 2

    def tail_offset(self, text: str, n: int) -> int:
        words = text.split(" ")
        return len(" ".join(words[:-n])) if n < len(words) else 0


def test_a_very_long_heading_does_not_fail_the_document() -> None:
    s = Settings()
    chunker = Chunker(
        WordTokenizer(), s.chunk_target_tokens, s.chunk_max_tokens, s.chunk_overlap_ratio
    )
    path = ("Guide", "long heading words " * 200)
    chunks = chunker.chunk("d", "Guide", [Block("The body text.", section_path=path)])
    assert all(c.token_count <= s.chunk_max_tokens for c in chunks)
    assert all(c.embed_text.startswith("Guide\nlong heading words") for c in chunks)
    text = " ".join(c.text for c in chunks)
    assert "The body text." in text and text.count("heading") >= 200  # nothing is dropped


# ------------------------------------------------------------------ untitled files


@pytest.mark.parametrize("kind", ["pdf", "docx"])
def test_a_file_without_a_title_is_titled_by_its_file_name(service, kind) -> None:
    """Uploads are stored under random names; that name must never become the title that goes
    into every passage's search text."""
    if kind == "pdf":
        import pymupdf

        doc = pymupdf.open()
        doc.new_page().insert_text((72, 72), "The pump runs at 40 bar.")
        data = doc.tobytes()
    else:
        import io

        import docx

        word, buffer = docx.Document(), io.BytesIO()
        word.add_paragraph("The pump runs at 40 bar.")
        word.core_properties.title = ""
        word.save(buffer)
        data = buffer.getvalue()
    cid = service.create_collection("local", "c")
    up = service.upload("local", cid, f"pump_manual.{kind}", data)
    assert service.run_job(up.document_id) == "ready"
    row = service.db.one("SELECT title FROM documents WHERE id = ?", (up.document_id,))
    chunk = service.db.one("SELECT embed_text FROM chunks WHERE document_id = ?", (up.document_id,))
    assert row["title"] == "pump_manual"
    assert chunk["embed_text"].startswith("pump_manual\n")
