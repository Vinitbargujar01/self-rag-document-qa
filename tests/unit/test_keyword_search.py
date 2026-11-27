"""Phase 3 step 2: FTS5 keyword search on the read-only, immutable index (D-037).

It must return exactly what `Database.keyword_search` returns (same ids, order and scores),
stay inside its owner and collection (rule 20), and never need the writing `Database` class.
"""

from __future__ import annotations

import pytest

from app.retrieval.keyword import KeywordRetriever, keyword_search
from app.retrieval.naive import load_chunks, open_readonly
from app.storage.db import Database
from tests.conftest import build_index, make_service

OWNER = "local"
NAMES = ["velmora_annual_report_2025.pdf", "px114_maintenance_log.txt"]
QUERIES = [
    ("Velmora revenue", 10),
    ("E-47 inlet pressure", 10),
    ("membrane batch MB-5521 rejected", 3),
    ("warranty", 50),
    ("What were the Scope 2 emissions?", 10),
]


@pytest.fixture
def index(settings, tokenizer):
    service = make_service(settings, tokenizer, None)
    cid, ids = build_index(service, OWNER, NAMES)
    service.db.close()
    return settings.storage_dir / "app.sqlite", cid, ids


def expected(path, owner, cid, query, k, document_ids=None):
    db = Database(path)
    try:
        return db.keyword_search(owner, cid, query, k, document_ids)
    finally:
        db.close()


@pytest.mark.parametrize(("query", "k"), QUERIES)
def test_readonly_search_equals_the_database_search(index, query, k) -> None:
    path, cid, _ = index
    want = expected(path, OWNER, cid, query, k)
    assert want, "the query should match something in the test corpus"
    con = open_readonly(path)
    try:
        assert keyword_search(con, OWNER, cid, query, k) == want
    finally:
        con.close()


def test_readonly_search_equals_the_database_search_with_a_document_filter(index) -> None:
    path, cid, ids = index
    doc = [ids["px114_maintenance_log.txt"]]
    want = expected(path, OWNER, cid, "Velmora PX-114 pressure", 10, doc)
    con = open_readonly(path)
    try:
        assert keyword_search(con, OWNER, cid, "Velmora PX-114 pressure", 10, doc) == want
    finally:
        con.close()


def test_search_stays_inside_owner_and_collection(index) -> None:
    path, cid, _ = index
    con = open_readonly(path)
    try:
        assert keyword_search(con, OWNER, cid, "Velmora revenue", 10)
        assert keyword_search(con, "someone-else", cid, "Velmora revenue", 10) == []
        assert keyword_search(con, OWNER, "other-collection", "Velmora revenue", 10) == []
    finally:
        con.close()


@pytest.mark.parametrize("query", ["", "   ", "?!", "a ? ! b"])
def test_empty_or_symbol_only_query_finds_nothing(index, query) -> None:
    path, cid, _ = index
    con = open_readonly(path)
    try:
        assert keyword_search(con, OWNER, cid, query, 10) == []
    finally:
        con.close()


def test_retriever_returns_chunk_records_in_keyword_order(index) -> None:
    path, cid, _ = index
    want = expected(path, OWNER, cid, "Velmora revenue", 5)
    con = open_readonly(path)
    try:
        retriever = KeywordRetriever(con, load_chunks(con, OWNER, cid))
        hits = retriever.search(OWNER, cid, "Velmora revenue", 5)
    finally:
        con.close()
    assert [(c.chunk_id, s) for c, s in hits] == want
    assert all(c.owner_id == OWNER and c.collection_id == cid for c, _ in hits)
