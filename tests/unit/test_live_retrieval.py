"""Phase 8 Task 3 (D-075): the running app searches only documents that are ready. A document
that is still processing, or that failed, has chunks and vectors on disk but must not be
answered from. Fake embeddings, no network."""

from __future__ import annotations

from contextlib import closing

import pytest

from app.ingestion.embed import FakeEmbedder
from app.retrieval.live import LiveKeywordRetriever, LiveVectorRetriever, read_connection
from app.retrieval.naive import load_chunks
from tests.conftest import corpus_bytes, make_service

LOG, NOTES = "px114_maintenance_log.txt", "lake_orvane_field_notes.md"


@pytest.fixture
def indexed(settings, tokenizer, fake_llm):
    svc = make_service(settings, tokenizer, fake_llm, auto_summarize=False)
    cid = svc.create_collection("local", "c")
    docs = {n: svc.upload("local", cid, n, corpus_bytes(n)).document_id for n in (LOG, NOTES)}
    svc.process_pending()
    db_path = settings.storage_dir / "app.sqlite"
    return svc, cid, docs, db_path


def set_status(svc, doc_id: str, status: str) -> None:
    with svc.db.tx() as con:
        con.execute("UPDATE documents SET status = ? WHERE id = ?", (status, doc_id))


def searchers(svc, db_path):
    return {
        "vector": LiveVectorRetriever(db_path, svc.vectors, FakeEmbedder()),
        "keyword": LiveKeywordRetriever(db_path),
    }


def hit_docs(retriever, cid, query="PX-114 power outage generator") -> set[str]:
    return {r.document_id for r, _ in retriever.search("local", cid, query, 10)}


def test_ready_documents_are_searchable(indexed) -> None:
    svc, cid, docs, db_path = indexed
    for name, retriever in searchers(svc, db_path).items():
        assert docs[LOG] in hit_docs(retriever, cid), name


@pytest.mark.parametrize("status", ["processing", "failed"])
def test_processing_and_failed_documents_are_not_searchable(indexed, status) -> None:
    svc, cid, docs, db_path = indexed
    set_status(svc, docs[LOG], status)
    for name, retriever in searchers(svc, db_path).items():
        assert docs[LOG] not in hit_docs(retriever, cid), name


def test_a_document_that_becomes_ready_is_found_again(indexed) -> None:
    svc, cid, docs, db_path = indexed
    set_status(svc, docs[LOG], "processing")
    set_status(svc, docs[LOG], "ready")
    for name, retriever in searchers(svc, db_path).items():
        assert docs[LOG] in hit_docs(retriever, cid), name


def test_the_snapshot_loader_default_still_returns_every_chunk(indexed) -> None:
    """Evaluation runners use `load_chunks` with no flag; they must not change (D-037)."""
    svc, cid, docs, db_path = indexed
    set_status(svc, docs[LOG], "failed")
    with closing(read_connection(db_path)) as con:
        everything = {c.document_id for c in load_chunks(con, "local", cid)}
        ready = {c.document_id for c in load_chunks(con, "local", cid, ready_only=True)}
    assert docs[LOG] in everything and docs[LOG] not in ready
    assert docs[NOTES] in ready


def test_a_processing_document_does_not_use_up_the_top_k(indexed) -> None:
    """The ready filter is part of the search, not applied to its top k afterwards: with the best
    matches in a processing document, the ready one still fills all k places (D-076)."""
    svc, cid, docs, db_path = indexed
    set_status(svc, docs[LOG], "processing")
    with closing(read_connection(db_path)) as con:
        available = len([c for c in load_chunks(con, "local", cid, ready_only=True)])
    k = min(5, available)
    assert k >= 3
    found = searchers(svc, db_path)["vector"].search(
        "local", cid, "PX-114 power outage generator", k
    )
    assert len(found) == k  # the processing document did not take any of the k places
    assert {r.document_id for r, _ in found} == {docs[NOTES]}
    # the keyword search uses the same scope: it finds nothing outside the ready documents
    keyword = searchers(svc, db_path)["keyword"].search("local", cid, "PX-114 outage", k)
    assert docs[LOG] not in {r.document_id for r, _ in keyword}
