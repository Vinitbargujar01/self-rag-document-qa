"""Malformed, oversized and hostile uploads are rejected before anything is stored."""

import io
import zipfile

import pymupdf
import pytest

from app.ingestion.validate import UploadRejectedError
from tests.conftest import corpus_bytes

pytestmark = pytest.mark.security


def _docx_with(document_xml: bytes) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", "<Types/>")
        z.writestr("word/document.xml", document_xml)
    return buf.getvalue()


def _stored_files(service) -> list:
    return [p for p in service.files.root.rglob("*") if p.is_file()]


@pytest.fixture
def cid(service):
    return service.create_collection("local", "c")


def _reject(service, cid, name, data, code):
    with pytest.raises(UploadRejectedError) as err:
        service.upload("local", cid, name, data)
    assert err.value.code == code
    assert _stored_files(service) == []


def test_zip_bomb_docx(service, cid) -> None:
    bomb = _docx_with(b"<w:document>" + b"A" * 30_000_000 + b"</w:document>")
    assert len(bomb) < 200_000  # tiny on disk, 30 MB uncompressed
    _reject(service, cid, "bomb.docx", bomb, "zip_bomb")


def test_zip_that_is_not_word(service, cid) -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("payload.bin", b"x")
    _reject(service, cid, "fake.docx", buf.getvalue(), "unsupported")


def test_truncated_zip(service, cid) -> None:
    _reject(service, cid, "broken.docx", b"PK\x03\x04" + b"\x00" * 50, "malformed")


def test_malformed_pdf(service, cid) -> None:
    _reject(service, cid, "broken.pdf", b"%PDF-1.7\n" + b"garbage" * 20, "malformed")


def test_encrypted_pdf(service, cid, tmp_path) -> None:
    doc = pymupdf.open()
    doc.new_page().insert_text((50, 50), "secret")
    path = tmp_path / "locked.pdf"
    doc.save(path, encryption=pymupdf.PDF_ENCRYPT_AES_256, owner_pw="o", user_pw="u")
    _reject(service, cid, "locked.pdf", path.read_bytes(), "encrypted")


def test_oversized_file(service, cid) -> None:
    service.s = service.s.model_copy(update={"max_file_bytes": 1000})
    _reject(service, cid, "big.txt", b"a" * 1001, "too_large")


def test_too_many_pages(service, cid) -> None:
    service.s = service.s.model_copy(update={"max_pages": 3})
    _reject(service, cid, "r.pdf", corpus_bytes("velmora_annual_report_2025.pdf"), "too_many_pages")


def test_executable_disguised_as_pdf(service, cid) -> None:
    _reject(service, cid, "invoice.pdf", b"MZ" + b"\x00" * 500, "unsupported")


def test_path_like_filename_is_harmless(service, cid) -> None:
    result = service.upload("local", cid, "../../../etc/passwd.txt", b"just text\n")
    row = service.db.one("SELECT * FROM documents WHERE id = ?", (result.document_id,))
    assert row["file_name"] == "passwd.txt"
    stored = _stored_files(service)
    assert len(stored) == 1 and stored[0].name == row["stored_name"]
    assert stored[0].resolve().is_relative_to(service.files.root.resolve())


def test_invalid_owner_id_cannot_escape_storage(service) -> None:
    with pytest.raises(ValueError):
        service.files.save("../evil", "c", b"x")


# ------------------------------------------- Phase 8 Task 5 (D-075): validation has a time limit

import time  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.ingestion.validate import Validated, validate_upload, validate_with_timeout  # noqa: E402
from tests.helpers import crashing_validate, slow_validate, unpicklable_error_validate  # noqa: E402

PDF_HEAD = b"%PDF-1.7\n" + b"\x00" * 64
FAST = get_settings().model_copy(update={"validate_timeout_seconds": 1.0})


def test_a_pdf_that_hangs_validation_is_rejected() -> None:
    start = time.monotonic()
    with pytest.raises(UploadRejectedError, match="took longer than 1 s") as info:
        validate_with_timeout("a.pdf", PDF_HEAD, FAST, target=slow_validate)
    assert info.value.code == "timeout" and time.monotonic() - start < 20


def test_a_pdf_that_crashes_the_checker_is_rejected_as_malformed() -> None:
    with pytest.raises(UploadRejectedError) as info:
        validate_with_timeout("a.pdf", PDF_HEAD, FAST, target=crashing_validate)
    assert info.value.code == "malformed"


def test_a_child_error_that_cannot_be_unpickled_rejects_the_upload() -> None:
    """Any child failure other than a clean rejection is a rejected upload, not a 500."""
    with pytest.raises(UploadRejectedError) as info:
        validate_with_timeout("a.pdf", PDF_HEAD, FAST, target=unpicklable_error_validate)
    assert info.value.code == "malformed"


def test_validation_errors_come_back_from_the_child_unchanged() -> None:
    with pytest.raises(UploadRejectedError) as direct:
        validate_upload("broken.pdf", PDF_HEAD, get_settings())
    with pytest.raises(UploadRejectedError) as via_child:
        validate_with_timeout("broken.pdf", PDF_HEAD, get_settings())
    assert (via_child.value.code, str(via_child.value)) == (direct.value.code, str(direct.value))


def test_a_real_pdf_passes_through_the_child() -> None:
    result = validate_with_timeout("r.pdf", corpus_bytes("velmora_annual_report_2025.pdf"),
                                   get_settings())  # fmt: skip
    assert result.kind == "pdf" and result.page_count == 6


def test_only_pdfs_use_a_child_process() -> None:
    """Text and DOCX checks run in-process: a local function cannot be sent to a child."""
    seen = []

    def in_process(filename, data, settings):
        seen.append(filename)
        return Validated("txt", len(data), None, [])

    assert validate_with_timeout("n.txt", b"hello", FAST, target=in_process).kind == "txt"
    assert seen == ["n.txt"]
