import pytest

from app.config import get_settings
from app.ingestion.validate import UploadRejectedError, validate_upload
from tests.conftest import corpus_bytes

S = get_settings()
PDF = corpus_bytes("velmora_annual_report_2025.pdf")
DOCX = corpus_bytes("halcyon7_user_manual.docx")


@pytest.mark.parametrize(
    ("name", "data", "kind"),
    [
        ("report.pdf", PDF, "pdf"),
        ("manual.docx", DOCX, "docx"),
        ("notes.md", b"# Title\n\nSome text.\n", "md"),
        ("log.txt", b"2025-01-01 something happened\n", "txt"),
    ],
)
def test_detects_kind_by_content(name, data, kind) -> None:
    result = validate_upload(name, data, S)
    assert result.kind == kind
    assert not result.notes


def test_content_wins_over_extension() -> None:
    result = validate_upload("looks_like_text.txt", PDF, S)
    assert result.kind == "pdf"
    assert "does not match" in result.notes[0]
    assert validate_upload("manual.pdf", DOCX, S).kind == "docx"


def test_pdf_page_count_is_read() -> None:
    assert validate_upload("r.pdf", PDF, S).page_count == 6


def test_executable_named_pdf_is_rejected() -> None:
    with pytest.raises(UploadRejectedError) as err:
        validate_upload("invoice.pdf", b"MZ\x90\x00" + b"\x00" * 200, S)
    assert err.value.code == "unsupported"


def test_nul_bytes_in_text_are_rejected() -> None:
    with pytest.raises(UploadRejectedError):
        validate_upload("notes.txt", b"hello\x00world", S)


def test_non_utf8_text_is_rejected() -> None:
    with pytest.raises(UploadRejectedError):
        validate_upload("notes.txt", "café".encode("latin-1"), S)


def test_empty_file_is_rejected() -> None:
    with pytest.raises(UploadRejectedError) as err:
        validate_upload("a.txt", b"", S)
    assert err.value.code == "empty"
