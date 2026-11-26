"""Chunking: the token limit (D-003), overlap, prefixes, stable ids and exact locators."""

import random

import pytest

from app.config import get_settings
from app.ingestion.chunk import Chunker
from app.ingestion.parse import Block, parse_file
from app.textnorm import normalize_for_match
from tests.conftest import corpus_files

S = get_settings()
KINDS = {".pdf": "pdf", ".docx": "docx", ".md": "md", ".txt": "txt"}


@pytest.fixture(scope="module")
def chunker(tokenizer):
    return Chunker(tokenizer, S.chunk_target_tokens, S.chunk_max_tokens, S.chunk_overlap_ratio)


def _long_text(n_sentences: int, seed: int = 1) -> str:
    words = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"]
    words += ["eta", "theta", "iota", "kappa", "lambda"]
    rng = random.Random(seed)
    return " ".join(
        " ".join(rng.choice(words) for _ in range(rng.randint(6, 30))).capitalize() + "."
        for _ in range(n_sentences)
    )


def _all_chunks(chunker):
    out = []
    for path in corpus_files():
        parsed = parse_file(path, KINDS[path.suffix])
        out += chunker.chunk(path.name, parsed.title, parsed.blocks)
    long_title = "A Title " * 20
    out += chunker.chunk("long", long_title, [Block(_long_text(400), page=1)])
    out += chunker.chunk("nopunct", "T", [Block("word " * 3000, page=1)])
    out += chunker.chunk("blob", "T", [Block("x" * 20000, page=1)])
    table = "| a | b |\n|---|---|\n" + "\n".join(f"| row {i} | value {i} |" for i in range(400))
    out += chunker.chunk("table", "T", [Block(table, "table", page=1)])
    return out


def test_no_chunk_exceeds_embedding_limit(chunker, tokenizer) -> None:
    """Fails if any chunk, as embedded (prefix + body + special tokens), exceeds the model."""
    chunks = _all_chunks(chunker)
    assert len(chunks) > 50
    worst = max(tokenizer.count(c.embed_text) for c in chunks)
    assert worst <= S.chunk_max_tokens < S.embedding_max_tokens, worst
    assert all(c.token_count == tokenizer.count(c.embed_text) for c in chunks)


def test_packing_reaches_the_target(chunker) -> None:
    chunks = chunker.chunk("d", "T", [Block(_long_text(400), page=1)])
    sizes = [c.token_count for c in chunks[:-1]]
    assert min(sizes) >= 0.8 * S.chunk_target_tokens
    assert max(sizes) <= S.chunk_target_tokens


def test_overlap_is_about_12_percent(chunker, tokenizer) -> None:
    chunks = chunker.chunk("d", "T", [Block(_long_text(400), page=1)])
    ratios = []
    for prev, nxt in zip(chunks, chunks[1:], strict=False):
        overlap = next(
            (k for k in range(len(nxt.text), 0, -1) if prev.text.endswith(nxt.text[:k])), 0
        )
        assert overlap > 0, "consecutive chunks must overlap"
        ratios.append(tokenizer.count(nxt.text[:overlap]) / S.chunk_target_tokens)
    mean = sum(ratios) / len(ratios)
    assert 0.08 <= mean <= 0.15, mean


def test_prefix_has_title_and_section(chunker) -> None:
    chunks = chunker.chunk("d", "My Doc", [Block("Some text.", section_path=("A", "B"), page=2)])
    assert chunks[0].embed_text == "My Doc\nA > B\n\nSome text."
    assert chunks[0].text == "Some text."


def test_chunk_ids_are_stable(chunker) -> None:
    blocks = [Block(_long_text(100), page=1)]
    a = [c.chunk_id for c in chunker.chunk("doc1", "T", blocks)]
    b = [c.chunk_id for c in chunker.chunk("doc1", "T", blocks)]
    c = [c.chunk_id for c in chunker.chunk("doc2", "T", blocks)]
    assert a == b and len(set(a)) == len(a)
    assert not set(a) & set(c)


def test_chunks_never_cross_pages_or_sections(chunker) -> None:
    parsed = parse_file(next(p for p in corpus_files() if p.name.startswith("northbridge")), "pdf")
    source: dict = {}
    for b in parsed.blocks:
        key = (b.page, b.section_path)
        source[key] = source.get(key, "") + " " + normalize_for_match(b.text)
    for chunk in chunker.chunk("h", parsed.title, parsed.blocks):
        piece = normalize_for_match(chunk.text)
        for part in piece.split("|"):
            assert part.strip(" -") in source[(chunk.page, chunk.section_path)]


def test_txt_chunks_keep_line_ranges(chunker) -> None:
    path = next(p for p in corpus_files() if p.suffix == ".txt")
    parsed = parse_file(path, "txt")
    chunks = chunker.chunk("t", parsed.title, parsed.blocks)
    assert (chunks[0].line_start, chunks[-1].line_end) == (1, 12)


def test_large_table_is_split_with_header_repeated(chunker) -> None:
    table = "| a | b |\n|---|---|\n" + "\n".join(f"| row {i} | value {i} |" for i in range(400))
    chunks = chunker.chunk("t", "T", [Block(table, "table", page=1)])
    assert len(chunks) > 1
    assert all(c.text.startswith("| a | b |\n|---|---|") for c in chunks)
