"""Structure-aware chunking under the embedding model's token limit (decision D-003).

Rules:
- A chunk never crosses a section boundary, and in PDFs never crosses a page, so every
  chunk has one exact locator for citations (D-019).
- Text is packed by sentences up to `chunk_target_tokens`, measured with the embedding
  model's own tokenizer on the full embedding text (title + section prefix + body + special
  tokens). `chunk_max_tokens` is a hard limit that is always enforced.
- Consecutive text chunks overlap by `chunk_overlap_ratio` of the target (token-based,
  snapped to a word boundary). Tables are not overlapped; a table that is too large is split
  by rows with its header repeated, and a row that is too large with its first cell repeated.
- Chunk ids are stable: sha256(document id, chunk index, text).
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from typing import Protocol

from app.ingestion.parse import Block


class Tokenizer(Protocol):
    def count(self, text: str) -> int: ...

    def tail_offset(self, text: str, n_tokens: int) -> int:
        """Character offset where the last n_tokens of `text` start."""
        ...


class HFTokenizer:
    """The embedding model's tokenizer (BGE: BERT WordPiece, 512-token window)."""

    def __init__(self, model_name: str) -> None:
        from transformers import AutoTokenizer

        self._tok = AutoTokenizer.from_pretrained(model_name)

    def count(self, text: str) -> int:
        return len(self._tok(text, add_special_tokens=True, truncation=False)["input_ids"])

    def tail_offset(self, text: str, n_tokens: int) -> int:
        enc = self._tok(text, add_special_tokens=False, return_offsets_mapping=True)
        offsets = enc["offset_mapping"]
        if n_tokens >= len(offsets):
            return 0
        return offsets[len(offsets) - n_tokens][0]


@lru_cache(maxsize=2)
def get_tokenizer(model_name: str) -> HFTokenizer:
    return HFTokenizer(model_name)


@dataclass
class Chunk:
    chunk_id: str
    document_id: str
    chunk_index: int
    text: str  # body only; quotes are checked against this
    embed_text: str  # prefix + body; this is what gets embedded
    kind: str
    section_path: tuple[str, ...]
    page: int | None
    line_start: int | None
    line_end: int | None
    token_count: int  # of embed_text, special tokens included

    @property
    def section(self) -> str:
        return " > ".join(self.section_path)


def make_prefix(title: str, section_path: tuple[str, ...]) -> str:
    path = section_path[1:] if section_path and section_path[0] == title else section_path
    lines = [title] + ([" > ".join(path)] if path else [])
    return "\n".join(lines) + "\n\n"


MIN_BODY_TOKENS = 100  # less room than this for text beside the prefix: shorten the prefix
SHORT_HEADING_CHARS = 120
ROW_NAME_CHARS = 60  # a longer first cell is text, not the row's name


def chunk_id(document_id: str, index: int, text: str) -> str:
    return hashlib.sha256(f"{document_id}\x1f{index}\x1f{text}".encode()).hexdigest()[:24]


_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])|\n")


def _units(text: str) -> list[str]:
    """Split text into sentence-like units; newlines are kept as unit boundaries."""
    parts = [p for p in _SENTENCE_END.split(text) if p and p.strip()]
    return parts or [text]


@dataclass
class _Group:
    section_path: tuple[str, ...]
    page: int | None
    blocks: list[Block]


def _groups(blocks: Iterable[Block]) -> list[_Group]:
    groups: list[_Group] = []
    for block in blocks:
        last = groups[-1] if groups else None
        if last and last.section_path == block.section_path and last.page == block.page:
            last.blocks.append(block)
        else:
            groups.append(_Group(block.section_path, block.page, [block]))
    return groups


class Chunker:
    def __init__(
        self,
        tokenizer: Tokenizer,
        target_tokens: int,
        max_tokens: int,
        overlap_ratio: float,
    ) -> None:
        if not 0 < target_tokens <= max_tokens:
            raise ValueError("need 0 < target_tokens <= max_tokens")
        self.tok = tokenizer
        self.target = target_tokens
        self.max = max_tokens
        self.overlap_tokens = round(target_tokens * overlap_ratio)

    # -- public --------------------------------------------------------------
    def chunk(self, document_id: str, title: str, blocks: list[Block]) -> list[Chunk]:
        pieces: list[tuple[_Group, str, str, int | None, int | None]] = []
        kept: set[tuple[str, ...]] = set()
        for group in _groups(blocks):
            prefix = self._prefix(title, group.section_path)
            shortened = prefix != make_prefix(title, group.section_path)
            if shortened and group.section_path not in kept:  # no heading text is lost
                kept.add(group.section_path)
                group.blocks.insert(0, Block("\n".join(group.section_path)))
            for kind, body, l0, l1 in self._pack_group(group, prefix):
                pieces.append((group, kind, body, l0, l1))
        chunks: list[Chunk] = []
        for index, (group, kind, body, l0, l1) in enumerate(pieces):
            prefix = self._prefix(title, group.section_path)
            embed_text = prefix + body
            chunks.append(
                Chunk(
                    chunk_id=chunk_id(document_id, index, body),
                    document_id=document_id,
                    chunk_index=index,
                    text=body,
                    embed_text=embed_text,
                    kind=kind,
                    section_path=group.section_path,
                    page=group.page,
                    line_start=l0,
                    line_end=l1,
                    token_count=self.tok.count(embed_text),
                )
            )
        return chunks

    # -- internals -------------------------------------------------------------
    def _prefix(self, title: str, section_path: tuple[str, ...]) -> str:
        """The title and section path; when they leave too little room for text (a paragraph
        styled as a heading), only the start of the title and of the last heading (D-082)."""
        prefix = make_prefix(title, section_path)
        if self._budget(prefix, self.target) >= min(MIN_BODY_TOKENS, self.target // 2):
            return prefix
        last = tuple(h[:SHORT_HEADING_CHARS].strip() for h in section_path[-1:])
        return make_prefix(title[:SHORT_HEADING_CHARS].strip(), last)

    def _budget(self, prefix: str, limit: int) -> int:
        return limit - self.tok.count(prefix)  # count() includes [CLS]/[SEP] once

    def _fits(self, prefix: str, body: str, limit: int) -> bool:
        return self.tok.count(prefix + body) <= limit

    def _pack_group(self, group: _Group, prefix: str):
        """Yield (kind, body, line_start, line_end) for one section/page group."""
        if self._budget(prefix, self.max) < 32:
            raise ValueError("title/section prefix leaves no room for content")
        text_units: list[tuple[str, int | None, int | None]] = []

        def flush_text():
            if text_units:
                yield from self._pack_text(text_units, prefix)
                text_units.clear()

        for block in group.blocks:
            if block.kind == "table":
                yield from flush_text()
                for body in self._split_table(block.text, prefix):
                    yield "table", body, block.line_start, block.line_end
                continue
            if block.line_start is not None and "\n" in block.text:
                # keep line numbers exact: one unit per line (TXT/MD)
                for offset, line in enumerate(block.text.split("\n")):
                    n = block.line_start + offset
                    for unit in self._hard_split(line, prefix):
                        text_units.append((unit, n, n))
            else:
                for unit in _units(block.text):
                    for piece in self._hard_split(unit, prefix):
                        text_units.append((piece, block.line_start, block.line_end))
            text_units.append(("\n", None, None))  # paragraph boundary
        yield from flush_text()

    def _hard_split(self, unit: str, prefix: str) -> list[str]:
        """Split a single over-long unit (no sentence breaks) by words."""
        if self._fits(prefix, unit, self.target):
            return [unit]
        words, out, current = unit.split(" "), [], []
        for word in words:
            candidate = " ".join([*current, word])
            if current and not self._fits(prefix, candidate, self.target):
                out.append(" ".join(current))
                current = [word]
            else:
                current.append(word)
        if current:
            out.append(" ".join(current))
        # a single "word" longer than the limit (e.g. a long hash): cut by characters
        final: list[str] = []
        for piece in out:
            final.extend(self._cut(piece, prefix))
        return final

    def _cut(self, piece: str, prefix: str) -> list[str]:
        """Halves until every part fits, so nothing is cut off later (D-082)."""
        if len(piece) < 2 or self._fits(prefix, piece, self.max):
            return [piece]
        half = len(piece) // 2
        return [*self._cut(piece[:half], prefix), *self._cut(piece[half:], prefix)]

    def _pack_text(self, units: list[tuple[str, int | None, int | None]], prefix: str):
        def join(us):
            body = ""
            for text, _, _ in us:
                if text == "\n":
                    body = body.rstrip(" ") + "\n"
                elif not body or body.endswith("\n"):
                    body += text
                else:
                    body += " " + text
            return body.strip()

        def lines(us):
            nums = [n for _, a, b in us for n in (a, b) if n is not None]
            return (min(nums), max(nums)) if nums else (None, None)

        current: list[tuple[str, int | None, int | None]] = []
        carry = ""  # overlap text from the previous chunk
        for unit in units:
            if carry and not current and not self._fits(prefix, f"{carry} {unit[0]}", self.max):
                carry = ""  # the overlap is optional, the unit's own text is not (D-082)
            candidate = current + [unit]
            body = (carry + " " + join(candidate)).strip() if carry else join(candidate)
            if current and not self._fits(prefix, body, self.target) and join(current):
                emitted = (carry + " " + join(current)).strip() if carry else join(current)
                emitted = self._enforce_max(prefix, emitted)
                yield "text", emitted, *lines(current)
                carry = self._overlap(emitted)
                current = [] if unit[0] == "\n" else [unit]
                if carry and not self._fits(prefix, carry + " " + join(current), self.target):
                    carry = ""
            else:
                current = candidate
        if join(current):
            body = (carry + " " + join(current)).strip() if carry else join(current)
            yield "text", self._enforce_max(prefix, body), *lines(current)

    def _overlap(self, body: str) -> str:
        if self.overlap_tokens <= 0:
            return ""
        start = self.tok.tail_offset(body, self.overlap_tokens)
        space = body.find(" ", start)
        tail = body[space + 1 :] if 0 <= space < len(body) - 1 and start > 0 else body[start:]
        return tail.strip()

    def _enforce_max(self, prefix: str, body: str) -> str:
        while not self._fits(prefix, body, self.max):  # safety net; packing targets less
            body = body[: int(len(body) * 0.9)].rsplit(" ", 1)[0]
        return body

    def _split_row(self, row: str, prefix: str) -> list[str]:
        """A row too long for one chunk: every later part starts with the row's first cell,
        so it still says which row it belongs to (D-083)."""
        name = row.strip().strip("|").split(" | ")[0].strip()
        label = f"| {name} (continued) | "
        room = self._budget(prefix + label, self.target)
        if not name or len(name) > ROW_NAME_CHARS or room < min(MIN_BODY_TOKENS, self.target // 2):
            return self._hard_split(row, prefix)
        first, *rest = self._hard_split(row, prefix + label)
        return [first, *(label + part for part in rest)]

    def _split_table(self, table: str, prefix: str) -> list[str]:
        if self._fits(prefix, table, self.target):
            return [table]
        rows = table.split("\n")
        header = rows[:2] if len(rows) > 1 and set(rows[1]) <= set("|-: ") else rows[:1]
        lead = "\n".join(header) + "\n"
        if self._budget(prefix + lead, self.target) < min(MIN_BODY_TOKENS, self.target // 2):
            header, lead = [], ""  # too long to repeat: its rows are split like any other
        out, current = [], list(header)
        for whole in rows[len(header) :]:
            fits = self._fits(prefix, lead + whole, self.max)
            for row in [whole] if fits else self._split_row(whole, prefix + lead):
                candidate = "\n".join([*current, row])
                if len(current) > len(header) and not self._fits(prefix, candidate, self.target):
                    out.append("\n".join(current))
                    current = [*header, row]
                else:
                    current.append(row)
        out.append("\n".join(current))
        return [self._enforce_max(prefix, piece) for piece in out]
