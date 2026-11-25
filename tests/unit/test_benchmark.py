"""Benchmark integrity: golden questions are valid and every fact is on its stated page."""

from __future__ import annotations

from collections import Counter

import pytest

from app.config import get_settings
from app.textnorm import quote_in_text
from eval.corpus_pages import read_pages
from eval.schema import load_facts, load_golden

S = get_settings()
FACTS = load_facts(S.corpus_dir / "facts.json")
FACTS_BY_ID = {f.id: f for f in FACTS}
GOLDEN = load_golden(S.golden_path)
PAGES = {f: read_pages(S.corpus_dir / f) for f in {fact.file for fact in FACTS}}


def test_corpus_has_3_to_5_documents_of_different_kinds() -> None:
    files = sorted(
        p for p in S.corpus_dir.iterdir() if p.suffix in {".pdf", ".docx", ".md", ".txt"}
    )
    assert 3 <= len(files) <= 5
    assert {p.suffix for p in files} == {".pdf", ".docx", ".md", ".txt"}


def test_fact_ids_are_unique() -> None:
    assert len(FACTS_BY_ID) == len(FACTS)


@pytest.mark.parametrize("fact", FACTS, ids=lambda f: f.id)
def test_fact_evidence_is_on_its_page(fact) -> None:
    pages = PAGES[fact.file]
    assert fact.page <= len(pages), f"{fact.file} has only {len(pages)} pages"
    assert quote_in_text(fact.evidence, pages[fact.page - 1])
    others = [
        i + 1
        for i, text in enumerate(pages)
        if i + 1 != fact.page and quote_in_text(fact.evidence, text)
    ]
    assert not others, f"evidence also appears on pages {others}"


def test_golden_size_and_type_counts() -> None:
    assert len(GOLDEN) >= 40
    counts = Counter(q.type for q in GOLDEN)
    for qtype in ("answerable", "unanswerable", "trap", "overview", "comparison", "follow_up"):
        assert counts[qtype] >= 5, f"only {counts[qtype]} {qtype} questions"


def test_golden_ids_unique() -> None:
    ids = [q.id for q in GOLDEN]
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize("q", GOLDEN, ids=lambda q: q.id)
def test_golden_question_is_consistent(q) -> None:
    for fid in q.fact_ids:
        assert fid in FACTS_BY_ID, f"unknown fact {fid}"
    if q.type == "unanswerable":
        assert q.should_refuse and not q.fact_ids
    else:
        assert q.fact_ids, "non-refusal questions need source facts"
    if q.type == "follow_up":
        assert q.history and q.history[-1].role == "assistant"
    else:
        assert not q.history
    if "conflict" in q.tags:
        assert len({FACTS_BY_ID[f].file for f in q.fact_ids}) >= 2
    if q.type == "comparison":
        assert len(q.fact_ids) >= 2


def test_every_document_is_used_by_some_question() -> None:
    used = {FACTS_BY_ID[f].file for q in GOLDEN for f in q.fact_ids}
    assert used == set(PAGES)


def test_corpus_contains_deliberate_conflicts() -> None:
    assert sum("conflict" in q.tags for q in GOLDEN) >= 2
