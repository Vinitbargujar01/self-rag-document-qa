import time

import pymupdf
import pytest

from app.ingestion.parse import (
    ParseError,
    ParseTimeoutError,
    parse_file,
    parse_with_timeout,
)
from tests.conftest import CORPUS
from tests.helpers import crashing_parse, slow_parse


def test_pdf_pages_and_toc_headings() -> None:
    r = parse_file(CORPUS / "velmora_annual_report_2025.pdf", "pdf")
    assert r.page_count == 6 and r.heading_count == 6
    assert r.title == "Velmora Dynamics Annual Report 2025"
    pages = {b.page: b.section_path for b in r.blocks}
    assert pages[2] == ("Financial Highlights",)
    assert pages[6] == ("Risks and Outlook",)
    assert all(b.text.strip() != "3" for b in r.blocks), "page numbers are dropped"


def test_section_carries_over_to_continuation_pages() -> None:
    r = parse_file(CORPUS / "northbridge_transit_handbook.pdf", "pdf")
    sections = {b.page: b.section_path for b in r.blocks}
    assert sections[5] == ("Network and Routes",)  # heading printed on p.3 only
    assert sections[13] == ("Vehicle Fleet",)


def test_table_becomes_markdown_with_intact_header() -> None:
    r = parse_file(CORPUS / "northbridge_transit_handbook.pdf", "pdf")
    tables = [b for b in r.blocks if b.kind == "table"]
    assert len(tables) == 1 and tables[0].page == 4
    lines = tables[0].text.splitlines()
    assert lines[0] == "| Route | Terminals | Length (km) | Stops | Weekday frequency (min) |"
    assert "| 3 | Central - Westfield | 18.9 | 44 | 12 |" in lines
    # table cells are not duplicated as loose text
    assert not any("Westfield" in b.text for b in r.blocks if b.kind == "text")


def test_image_only_page_is_reported() -> None:
    r = parse_file(CORPUS / "northbridge_transit_handbook.pdf", "pdf")
    assert r.empty_pages == [39]
    assert not any(b.page == 39 for b in r.blocks)


def test_font_size_heading_fallback_without_toc(tmp_path) -> None:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((56, 80), "Big Heading", fontsize=20)
    page.insert_textbox(pymupdf.Rect(56, 100, 540, 400), "Body text " * 30, fontsize=10)
    path = tmp_path / "plain.pdf"
    doc.save(path)
    r = parse_file(path, "pdf")
    assert r.heading_count == 1
    assert r.blocks[0].section_path == ("Big Heading",)


def test_docx_sections_and_page_hints() -> None:
    r = parse_file(CORPUS / "halcyon7_user_manual.docx", "docx")
    assert r.title == "Halcyon-7 Purifier User Manual"
    by_section = {b.section_path: b.page_hint for b in r.blocks}
    assert by_section[("Troubleshooting",)] == 4
    assert all(b.page is None for b in r.blocks)


def test_md_sections_and_lines() -> None:
    r = parse_file(CORPUS / "lake_orvane_field_notes.md", "md")
    day2 = [b for b in r.blocks if b.section_path[-1:] == ("Day 2",)]
    assert day2 and day2[0].line_start == 18 and day2[0].line_end == 20


def test_txt_line_numbers() -> None:
    r = parse_file(CORPUS / "px114_maintenance_log.txt", "txt")
    assert (r.blocks[1].line_start, r.blocks[1].line_end) == (3, 12)


def test_parse_in_subprocess() -> None:
    r = parse_with_timeout(CORPUS / "px114_maintenance_log.txt", "txt", 60)
    assert r.blocks[1].line_start == 3


def test_parse_timeout_kills_the_child() -> None:
    start = time.monotonic()
    with pytest.raises(ParseTimeoutError):
        parse_with_timeout(CORPUS / "px114_maintenance_log.txt", "txt", 3, target=slow_parse)
    assert time.monotonic() - start < 20


def test_parser_errors_are_reported() -> None:
    with pytest.raises(ParseError, match="boom"):
        parse_with_timeout(CORPUS / "px114_maintenance_log.txt", "txt", 60, target=crashing_parse)
