"""Validate uploads by content (magic bytes), never by file extension.

The extension is used only to choose between MD and TXT, which share the same content type.
A mismatch between the extension and the detected kind is reported, not trusted.
"""

from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass, field
from pathlib import PurePath

from app.config import Settings
from app.ingestion.child import run_in_child
from app.ingestion.parse import DocKind

MAX_ZIP_MEMBERS = 5000
MAX_UNCOMPRESSED_BYTES = 500 * 1024 * 1024
_BINARY_MAGIC = (b"MZ", b"\x7fELF", b"\xca\xfe\xba\xbe", b"\xcf\xfa\xed\xfe", b"\x89PNG", b"GIF8")


class UploadRejectedError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code

    def __reduce__(self):  # survives the pipe from a child process with its code and message
        return (UploadRejectedError, (self.code, str(self)))


@dataclass
class Validated:
    kind: DocKind
    size_bytes: int
    page_count: int | None = None
    notes: list[str] = field(default_factory=list)


def _extension(filename: str) -> str:
    return PurePath(filename).suffix.lower().lstrip(".")


def _check_pdf(data: bytes, settings: Settings) -> int:
    import pymupdf

    try:
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            if doc.needs_pass:
                raise UploadRejectedError("encrypted", "password-protected PDFs are not supported")
            pages = doc.page_count
    except UploadRejectedError:
        raise
    except Exception as exc:
        raise UploadRejectedError("malformed", f"PDF could not be opened: {exc}") from exc
    if pages == 0:
        raise UploadRejectedError("malformed", "PDF has no pages")
    if pages > settings.max_pages:
        raise UploadRejectedError(
            "too_many_pages", f"{pages} pages exceeds the limit of {settings.max_pages}"
        )
    return pages


def _check_docx(data: bytes, settings: Settings) -> None:
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as exc:
        raise UploadRejectedError("malformed", "not a valid zip/DOCX archive") from exc
    with archive:
        infos = archive.infolist()
        names = {i.filename for i in infos}
        if "[Content_Types].xml" not in names or "word/document.xml" not in names:
            raise UploadRejectedError("unsupported", "zip archive is not a Word document")
        if len(infos) > MAX_ZIP_MEMBERS:
            raise UploadRejectedError("zip_bomb", f"archive has {len(infos)} members")
        total = sum(i.file_size for i in infos)  # declared uncompressed sizes
        ratio = total / max(len(data), 1)
        if total > MAX_UNCOMPRESSED_BYTES or ratio > settings.max_decompression_ratio:
            raise UploadRejectedError(
                "zip_bomb",
                f"decompression ratio {ratio:.0f}x exceeds {settings.max_decompression_ratio:.0f}x",
            )


def _check_text(data: bytes) -> None:
    if b"\x00" in data:
        raise UploadRejectedError("unsupported", "binary content (NUL bytes) is not a text file")
    try:
        data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise UploadRejectedError("unsupported", "text files must be UTF-8") from exc


def validate_upload(filename: str, data: bytes, settings: Settings) -> Validated:
    size = len(data)
    if size == 0:
        raise UploadRejectedError("empty", "file is empty")
    if size > settings.max_file_bytes:
        raise UploadRejectedError(
            "too_large", f"{size} bytes exceeds the limit of {settings.max_file_bytes} bytes"
        )
    ext = _extension(filename)
    notes: list[str] = []
    if looks_like_pdf(data):
        kind: DocKind = "pdf"
        pages = _check_pdf(data, settings)
    elif data.startswith(b"PK\x03\x04"):
        kind = "docx"
        pages = None
        _check_docx(data, settings)
    elif any(data.startswith(m) for m in _BINARY_MAGIC):
        raise UploadRejectedError("unsupported", "file content is not PDF, DOCX, TXT or MD")
    else:
        _check_text(data)
        kind = "md" if ext in {"md", "markdown"} else "txt"
        pages = None
    expected = {"pdf": "pdf", "docx": "docx", "md": "md", "markdown": "md", "txt": "txt"}.get(ext)
    if expected != kind:
        notes.append(f"extension '.{ext}' does not match content ({kind}); content wins")
    return Validated(kind, size, pages, notes)


def looks_like_pdf(data: bytes) -> bool:
    head = data[:1024]
    return head.startswith(b"%PDF-") or b"%PDF-" in head


def _validate_in_child(target, filename: str, data: bytes, settings: Settings) -> Validated:
    return target(filename, data, settings)  # runs in the subprocess


def validate_with_timeout(
    filename: str, data: bytes, settings: Settings, target=validate_upload
) -> Validated:
    """`validate_upload` with a time limit (Phase 8, D-075). A PDF is checked in a child process,
    because that check calls a native library that can hang or crash on a hostile file; a child
    that runs past `validate_timeout_seconds` is killed and the file is rejected, and one that
    dies is rejected as malformed. Text and DOCX checks only scan bytes and zip headers, so they
    run in-process."""
    if not looks_like_pdf(data):
        return target(filename, data, settings)
    limit = settings.validate_timeout_seconds
    try:
        return run_in_child(
            _validate_in_child,
            (target, filename, data, settings),
            limit,
            on_timeout=lambda: UploadRejectedError(
                "timeout", f"checking the file took longer than {limit:.0f} s"
            ),
        )
    except UploadRejectedError:
        raise
    except Exception as exc:  # noqa: BLE001 - a crash, or an error that could not be sent back
        raise UploadRejectedError(
            "malformed", "PDF could not be checked: the checker stopped unexpectedly"
        ) from exc
