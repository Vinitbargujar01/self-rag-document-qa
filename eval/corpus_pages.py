"""Minimal page-text reader for checking the benchmark corpus.

This is a test helper only: the real parser arrives in Phase 1 (app/ingestion).
Page rules (decision D-005): PDF = physical pages; DOCX = explicit page breaks + 1;
TXT and MD = a single page 1.
"""

from __future__ import annotations

from pathlib import Path

import docx
import pymupdf
from docx.oxml.ns import qn


def pdf_pages(path: Path) -> list[str]:
    with pymupdf.open(path) as doc:
        return [page.get_text() for page in doc]


def docx_pages(path: Path) -> list[str]:
    pages: list[list[str]] = [[]]
    for paragraph in docx.Document(str(path)).paragraphs:
        for br in paragraph._p.iter(qn("w:br")):
            if br.get(qn("w:type")) == "page":
                pages.append([])
        if paragraph.text.strip():
            pages[-1].append(paragraph.text)
    return ["\n".join(lines) for lines in pages]


def read_pages(path: Path) -> list[str]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return pdf_pages(path)
    if suffix == ".docx":
        return docx_pages(path)
    return [path.read_text("utf-8")]
