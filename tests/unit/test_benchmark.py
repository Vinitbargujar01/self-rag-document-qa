"""Benchmark integrity, checked against the app's own parser output (what the pipeline sees).

Every fact's evidence must be found exactly once at its recorded locator (D-019): page for
PDF, section path for DOCX/MD, line range for TXT. Scanned facts must NOT be extractable.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from app.config import get_settings
from app.ingestion.parse import ParseResult, parse_file
from app.textnorm import quote_in_text
from eval.schema import TAGS, load_facts, load_golden

S = get_settings()
FACTS = load_facts(S.corpus_dir / "facts.json")
FACTS_BY_ID = {f.id: f for f in FACTS}
GOLDEN = load_golden(S.golden_path)
KINDS = {".pdf": "pdf", ".docx": "docx", ".md": "md", ".txt": "txt"}
CORPUS_FILES = sorted(p for p in S.corpus_dir.iterdir() if p.suffix in KINDS)
PARSED: dict[str, ParseResult] = {p.name: parse_file(p, KINDS[p.suffix]) for p in CORPUS_FILES}


def _locator_of(fact) -> str:
    kind = KINDS[Path(fact.file).suffix]
    return {"pdf": "page", "docx": "section", "md": "section", "txt": "lines"}[kind]


def test_corpus_has_3_to_5_documents_of_different_kinds() -> None:
    assert 3 <= len(CORPUS_FILES) <= 5
    assert {p.suffix for p in CORPUS_FILES} == set(KINDS)


def test_long_document_has_40_pages_a_table_and_an_image_only_page() -> None:
    handbook = PARSED["northbridge_transit_handbook.pdf"]
    assert handbook.page_count == 40
    assert handbook.table_count >= 1
    assert handbook.empty_pages == [39]


def test_fact_ids_are_unique() -> None:
    assert len(FACTS_BY_ID) == len(FACTS)


@pytest.mark.parametrize("fact", FACTS, ids=lambda f: f.id)
def test_fact_has_exactly_the_locator_for_its_format(fact) -> None:
    expected = _locator_of(fact)
    present = {name for name in ("page", "section", "lines") if getattr(fact, name) is not None}
    assert present == {expected}


@pytest.mark.parametrize("fact", FACTS, ids=lambda f: f.id)
def test_fact_evidence_is_found_once_at_its_locator(fact) -> None:
    blocks = PARSED[fact.file].blocks
    hits = [b for b in blocks if quote_in_text(fact.evidence, b.text)]
    if fact.scanned:
        assert not hits, "scanned-page evidence must not be in the text layer"
        return
    assert hits, "evidence not found in parsed text"
    kind = _locator_of(fact)
    if kind == "page":
        assert {b.page for b in hits} == {fact.page}
    elif kind == "section":
        assert {" > ".join(b.section_path) for b in hits} == {fact.section}
    else:
        first, last = fact.lines
        for b in hits:
            assert b.line_start <= first and last <= b.line_end


def test_golden_size_and_type_counts() -> None:
    assert len(GOLDEN) >= 40
    counts = Counter(q.type for q in GOLDEN)
    for qtype in ("answerable", "unanswerable", "trap", "overview", "comparison", "follow_up"):
        assert counts[qtype] >= 5, f"only {counts[qtype]} {qtype} questions"


def test_requested_question_kinds_are_present() -> None:
    tags = Counter(t for q in GOLDEN for t in q.tags)
    assert tags["paraphrase"] >= 8
    assert tags["table"] >= 3
    assert tags["arithmetic"] >= 2
    assert tags["ambiguous"] >= 1
    assert tags["scanned"] >= 1
    assert tags["conflict"] >= 2 and tags["newer_info"] >= 2


def test_golden_ids_unique() -> None:
    ids = [q.id for q in GOLDEN]
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize("q", GOLDEN, ids=lambda q: q.id)
def test_golden_question_is_consistent(q) -> None:
    assert set(q.tags) <= TAGS, f"unknown tags {set(q.tags) - TAGS}"
    for fid in q.fact_ids:
        assert fid in FACTS_BY_ID, f"unknown fact {fid}"
        assert not FACTS_BY_ID[fid].scanned, "a question can't rely on unextractable text"
    if q.type == "unanswerable":
        assert q.should_refuse and not q.fact_ids
    else:
        assert q.fact_ids, "non-refusal questions need source facts"
    if q.type == "follow_up":
        assert q.history and q.history[-1].role == "assistant"
    else:
        assert not q.history
    if {"conflict", "newer_info"} & set(q.tags):
        assert len({FACTS_BY_ID[f].file for f in q.fact_ids}) >= 2
        assert q.expected_behavior
    if q.type == "comparison" or "arithmetic" in q.tags:
        assert len(q.fact_ids) >= 2
    if q.rubric:
        assert q.rubric.pass_min <= sum(item.points for item in q.rubric.items)


def test_c06_has_a_rubric() -> None:
    c06 = next(q for q in GOLDEN if q.id == "C06")
    assert c06.rubric and c06.rubric.penalties


def test_every_document_is_used_by_some_question() -> None:
    used = {FACTS_BY_ID[f].file for q in GOLDEN for f in q.fact_ids}
    assert used == set(PARSED)


def test_collection_level_questions_cover_every_document() -> None:
    """A question about the whole collection must cite every document in it."""
    for q in (q for q in GOLDEN if "collection_level" in q.tags):
        assert {FACTS_BY_ID[f].file for f in q.fact_ids} == set(PARSED), q.id


def test_corpus_files_match_the_manifest() -> None:
    """Catches a corpus file changed outside the builder (e.g. re-saved by a PDF viewer)."""
    import hashlib

    manifest = (S.corpus_dir / "MANIFEST.sha256").read_text().split("\n")
    expected = dict(reversed(line.split("  ", 1)) for line in manifest if line.strip())
    actual = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in CORPUS_FILES}
    changed = sorted(n for n in actual if expected.get(n) != actual[n])
    assert not changed, (
        f"corpus files changed: {changed}. Restore them with git, or rebuild on purpose with "
        "scripts/build_corpus.py (which rewrites the manifest) and re-ingest."
    )
