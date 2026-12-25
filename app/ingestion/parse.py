"""Parse PDF, DOCX, MD and TXT into ordered blocks with citation locators (decision D-019).

Every Block keeps where it came from: the page (PDF), the section path (all formats with
headings) and the line range (TXT and MD). Parsing runs in a child process with a timeout,
so a malformed or hostile file can't hang the worker.
"""

from __future__ import annotations

import logging
import re
import statistics
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

from app.ingestion.child import run_in_child
from app.textnorm import normalize_for_match

log = logging.getLogger(__name__)

DocKind = Literal["pdf", "docx", "md", "txt"]
HEADING_MAX_CHARS = 200  # a longer "heading" is a paragraph in a heading style: kept as text


@dataclass
class Block:
    text: str
    kind: Literal["text", "table"] = "text"
    page: int | None = None  # PDF only (1-based)
    section_path: tuple[str, ...] = ()
    line_start: int | None = None  # TXT/MD (1-based, inclusive)
    line_end: int | None = None
    page_hint: int | None = None  # DOCX explicit page breaks + 1; internal only (D-019)


@dataclass
class ParseResult:
    kind: DocKind
    title: str
    blocks: list[Block]
    page_count: int | None = None
    empty_pages: list[int] = field(default_factory=list)  # pages with no extractable text
    table_count: int = 0
    heading_count: int = 0
    warnings: list[str] = field(default_factory=list)


class ParseError(Exception):
    pass


class ParseTimeoutError(ParseError):
    pass


# --------------------------------------------------------------------------- PDF


def _is_page_number(text: str) -> bool:
    return bool(re.fullmatch(r"\s*(page\s*)?\d{1,4}\s*", text, flags=re.IGNORECASE))


def _table_markdown(page, table) -> str:
    lines = []
    for r, row in enumerate(table.rows):
        cells = []
        for bbox in row.cells:
            text = page.get_textbox(bbox).strip() if bbox else ""
            cells.append(re.sub(r"\s+", " ", text).replace("|", "/"))
        lines.append("| " + " | ".join(cells) + " |")
        if r == 0:
            lines.append("|" + "---|" * len(cells))
    return "\n".join(lines)


def _font_size_headings(pages_blocks: list[list[dict]]) -> dict[str, int]:
    """Fallback when a PDF has no outline: short single-line blocks in a larger font."""
    sizes: list[float] = []
    for blocks in pages_blocks:
        for b in blocks:
            sizes.extend([b["size"]] * max(1, len(b["text"]) // 20))
    if not sizes:
        return {}
    body = statistics.median(sizes)
    candidates = sorted(
        {round(b["size"], 1) for bl in pages_blocks for b in bl if b["size"] >= body * 1.25},
        reverse=True,
    )
    level_of = {size: i + 1 for i, size in enumerate(candidates[:3])}
    headings: dict[str, int] = {}
    for blocks in pages_blocks:
        for b in blocks:
            size = round(b["size"], 1)
            if size in level_of and "\n" not in b["text"].strip() and len(b["text"]) < 120:
                headings[normalize_for_match(b["text"])] = level_of[size]
    return headings


def parse_pdf(path: Path, detect_tables: bool = True) -> ParseResult:
    import pymupdf

    blocks: list[Block] = []
    empty_pages: list[int] = []
    table_count = 0
    with pymupdf.open(path) as doc:
        if doc.needs_pass:
            raise ParseError("encrypted PDF")
        title = (doc.metadata or {}).get("title") or path.stem
        toc = doc.get_toc()
        toc_by_page: dict[int, list[tuple[int, str]]] = {}
        for level, heading, page_no in toc:
            toc_by_page.setdefault(page_no, []).append((level, heading.strip()))

        raw_pages: list[list[dict]] = []
        page_tables: list[list[tuple[float, str]]] = []
        for page in doc:
            tables: list[tuple[float, str]] = []
            rects = []
            if detect_tables:
                for table in page.find_tables().tables:
                    tables.append((table.bbox[1], _table_markdown(page, table)))
                    rects.append(pymupdf.Rect(table.bbox))
            items = []
            for b in page.get_text("dict")["blocks"]:
                if b.get("type") != 0:
                    continue
                if any(pymupdf.Rect(b["bbox"]).intersects(r) for r in rects):
                    continue
                lines = []
                size = 0.0
                for line in b["lines"]:
                    text = "".join(span["text"] for span in line["spans"])
                    if text.strip():
                        lines.append(text)
                        size = max([size] + [span["size"] for span in line["spans"]])
                text = "\n".join(lines).strip()
                if text and not _is_page_number(text):
                    items.append({"y": b["bbox"][1], "text": text, "size": size})
            raw_pages.append(items)
            page_tables.append(tables)

        fallback = {} if toc else _font_size_headings(raw_pages)
        norm_title = normalize_for_match(title)
        path_stack: list[tuple[int, str]] = []
        heading_count = 0

        def enter(level: int, heading: str) -> None:
            nonlocal heading_count
            while path_stack and path_stack[-1][0] >= level:
                path_stack.pop()
            path_stack.append((level, heading))
            heading_count += 1

        for page_no, (items, tables) in enumerate(zip(raw_pages, page_tables, strict=True), 1):
            entries = toc_by_page.get(page_no, [])
            matched: set[int] = set()
            for i, (_, heading) in enumerate(entries):
                if any(
                    normalize_for_match(it["text"]) == normalize_for_match(heading) for it in items
                ):
                    matched.add(i)
            for i, (level, heading) in enumerate(entries):  # headings with no visible text line
                if i not in matched:
                    enter(level, heading)
            merged = [(it["y"], "text", it) for it in items] + [
                (y, "table", md) for y, md in tables
            ]
            merged.sort(key=lambda m: m[0])
            if not items and not tables:
                empty_pages.append(page_no)
            for _, kind, payload in merged:
                if kind == "table":
                    table_count += 1
                    blocks.append(Block(payload, "table", page_no, tuple(h for _, h in path_stack)))
                    continue
                text = payload["text"]
                norm = normalize_for_match(text)
                toc_hit = next(
                    (
                        (lvl, h)
                        for i, (lvl, h) in enumerate(entries)
                        if i in matched and normalize_for_match(h) == norm
                    ),
                    None,
                )
                if toc_hit:
                    enter(*toc_hit)
                    continue
                if norm in fallback:
                    enter(fallback[norm], text.strip())
                    continue
                if page_no == 1 and norm == norm_title:
                    continue  # the printed title goes into the chunk prefix instead
                blocks.append(Block(text, "text", page_no, tuple(h for _, h in path_stack)))
        page_count = doc.page_count
    return ParseResult("pdf", title, blocks, page_count, empty_pages, table_count, heading_count)


# -------------------------------------------------------------------------- DOCX


def _unwrap(body, qn) -> None:
    """Puts the content of Word content controls (forms, templates) and tracked insertions in
    their place, because python-docx skips both (D-082). A generated table of contents stays
    out: it only repeats the headings."""
    for control in list(body.iter(qn("w:sdt"))):
        gallery = control.find(f"{qn('w:sdtPr')}/{qn('w:docPartObj')}/{qn('w:docPartGallery')}")
        if gallery is not None and gallery.get(qn("w:val")) == "Table of Contents":
            continue
        content = control.find(qn("w:sdtContent"))
        for child in list(content) if content is not None else []:
            control.addprevious(child)
        control.getparent().remove(control)
    for inserted in list(body.iter(qn("w:ins"))):
        for child in list(inserted):
            inserted.addprevious(child)
        inserted.getparent().remove(inserted)


def parse_docx(path: Path) -> ParseResult:
    import docx
    from docx.oxml.ns import qn
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    document = docx.Document(str(path))
    title = (document.core_properties.title or "").strip()
    blocks: list[Block] = []
    path_stack: list[tuple[int, str]] = []
    page_hint = 1
    heading_count = 0
    table_count = 0
    _unwrap(document.element.body, qn)
    for child in document.element.body.iterchildren():
        if child.tag == qn("w:p"):
            paragraph = Paragraph(child, document)
            breaks = [br for br in child.iter(qn("w:br")) if br.get(qn("w:type")) == "page"]
            page_hint += len(breaks)
            text = paragraph.text.strip()
            if not text:
                continue
            style = (paragraph.style.name if paragraph.style is not None else "") or ""
            short = len(text) <= HEADING_MAX_CHARS
            if style == "Title" and short:
                title = title or text
                if text == title:
                    continue  # any other shown title is kept as text
            match = re.fullmatch(r"Heading (\d)", style) if short else None
            if match:
                level = int(match.group(1))
                while path_stack and path_stack[-1][0] >= level:
                    path_stack.pop()
                path_stack.append((level, text))
                heading_count += 1
                continue
            blocks.append(
                Block(
                    text, "text", section_path=tuple(h for _, h in path_stack), page_hint=page_hint
                )
            )
        elif child.tag == qn("w:tbl"):
            table = Table(child, document)
            rows = []
            for r, row in enumerate(table.rows):
                cells = [re.sub(r"\s+", " ", c.text).strip().replace("|", "/") for c in row.cells]
                rows.append("| " + " | ".join(cells) + " |")
                if r == 0:
                    rows.append("|" + "---|" * len(cells))
            if rows:
                table_count += 1
                blocks.append(
                    Block(
                        "\n".join(rows),
                        "table",
                        section_path=tuple(h for _, h in path_stack),
                        page_hint=page_hint,
                    )
                )
    return ParseResult("docx", title or path.stem, blocks, None, [], table_count, heading_count)


# ---------------------------------------------------------------------- MD / TXT

_MD_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")


def _paragraphs(lines: list[str]) -> list[tuple[int, int, list[str]]]:
    """Group consecutive non-blank lines; returns (first line, last line, lines), 1-based."""
    groups: list[tuple[int, int, list[str]]] = []
    current: list[str] = []
    start = 0
    for number, line in enumerate(lines, 1):
        if line.strip():
            if not current:
                start = number
            current.append(line.rstrip())
        elif current:
            groups.append((start, number - 1, current))
            current = []
    if current:
        groups.append((start, len(lines), current))
    return groups


def parse_md(path: Path) -> ParseResult:
    lines = path.read_text("utf-8-sig").splitlines()
    blocks: list[Block] = []
    path_stack: list[tuple[int, str]] = []
    title = ""
    heading_count = 0
    table_count = 0
    in_fence = False
    body: list[str] = []
    for line in lines:
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
        match = None if in_fence else _MD_HEADING.match(line)
        if match and len(match.group(2)) > HEADING_MAX_CHARS:
            match = None
        if match and not match.group(2):  # "## " alone: a blank line
            body.append("")
        else:
            body.append("\0" + line if match else line)  # marker: heading, handled below
    for start, end, group in _paragraphs(body):
        # a heading inside the group splits it; headings are single lines in practice
        chunk: list[str] = []
        chunk_start = start
        for offset, line in enumerate(group):
            number = start + offset
            if line.startswith("\0"):
                if chunk:
                    blocks.append(_md_block(chunk, chunk_start, number - 1, path_stack))
                    chunk = []
                match = _MD_HEADING.match(line[1:])
                assert match
                level, heading = len(match.group(1)), match.group(2)
                title = title or heading
                while path_stack and path_stack[-1][0] >= level:
                    path_stack.pop()
                path_stack.append((level, heading))
                heading_count += 1
                chunk_start = number + 1
            else:
                chunk.append(line)
        if chunk:
            blocks.append(_md_block(chunk, chunk_start, end, path_stack))
    table_count = sum(1 for b in blocks if b.kind == "table")
    return ParseResult("md", title or path.stem, blocks, None, [], table_count, heading_count)


def _md_block(lines: list[str], start: int, end: int, stack: list[tuple[int, str]]) -> Block:
    is_table = all(line.strip().startswith("|") for line in lines) and len(lines) >= 2
    return Block(
        "\n".join(lines),
        "table" if is_table else "text",
        section_path=tuple(h for _, h in stack),
        line_start=start,
        line_end=end,
    )


def parse_txt(path: Path) -> ParseResult:
    lines = path.read_text("utf-8-sig").splitlines()
    blocks = [
        Block("\n".join(group), "text", line_start=start, line_end=end)
        for start, end, group in _paragraphs(lines)
    ]
    title = next((line.strip() for line in lines if line.strip()), path.stem)[:120]
    return ParseResult("txt", title, blocks, None, [], 0, 0)


# ----------------------------------------------------------------- dispatch/timeout

PARSERS: dict[DocKind, Callable[[Path], ParseResult]] = {
    "pdf": parse_pdf,
    "docx": parse_docx,
    "md": parse_md,
    "txt": parse_txt,
}


def parse_file(path: Path, kind: DocKind) -> ParseResult:
    result = PARSERS[kind](path)
    if not result.blocks:
        result.warnings.append("no extractable text (scanned or empty document; OCR is off)")
    return result


def _parse_in_child(target: Callable, path: str, kind: str) -> dict:  # runs in the subprocess
    return asdict(target(Path(path), kind))


def parse_with_timeout(
    path: Path, kind: DocKind, timeout: float, target: Callable = parse_file
) -> ParseResult:
    """Parse in a spawned child process; kill it after `timeout` seconds."""
    try:
        payload = run_in_child(
            _parse_in_child,
            (target, str(path), kind),
            timeout,
            on_timeout=lambda: ParseTimeoutError(f"parsing took longer than {timeout:.0f} s"),
        )
    except ParseError:
        raise
    except ChildProcessError as exc:
        raise ParseError("parser process exited without a result") from exc
    except Exception as exc:  # noqa: BLE001 - whatever the parser raised
        raise ParseError(f"{type(exc).__name__}: {exc}") from exc
    payload["blocks"] = [
        Block(**{**b, "section_path": tuple(b["section_path"])}) for b in payload["blocks"]
    ]
    return ParseResult(**payload)
