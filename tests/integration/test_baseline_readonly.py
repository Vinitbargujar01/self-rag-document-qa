"""Phase 2 reads the Phase 1 index without changing it (D-037, owner 2026-11-26).

- SQLite (chunk records, summary fields) is opened with mode=ro&immutable=1, never through
  the Database class, whose migrations write.
- Vectors are the real Phase 1 vectors, read from a COPY of the Chroma folder made outside
  storage; Chroma is never opened on the original.
- A fingerprint of the original storage (everything except llm.sqlite*) is equal before and
  after, and every document's summary_* fields are untouched (D-034).
- The baseline needs no summary at all."""

from __future__ import annotations

import sqlite3

import pytest
from app.baseline import answer_question
from app.retrieval.naive import (
    EmbedderMismatchError,
    UnsafeReadError,
    copy_vector_store,
    load_chunks,
    open_readonly,
    open_retriever,
)
from eval.baseline_run import storage_fingerprint, summary_snapshot

from app.ingestion.embed import FakeEmbedder
from app.llm import LLMClient, UsageStore
from app.storage.vectors import ChromaStore
from tests.conftest import build_index, make_service

OWNER = "local"
NAMES = ["velmora_annual_report_2025.pdf", "lake_orvane_field_notes.md"]


class FailingSummaries:
    def invoke_structured(self, model, schema, messages, temperature):
        raise ValueError("model returned nonsense")


@pytest.fixture
def pending_index(settings, tokenizer, fake_clock):
    """A closed tmp index whose documents are ready with summary 'pending'."""
    s = settings.model_copy(update={"max_llm_retries": 0})
    llm = LLMClient(s, UsageStore(s.storage_dir / "llm.sqlite"), FailingSummaries(), fake_clock)
    service = make_service(s, tokenizer, llm)
    cid, ids = build_index(service, OWNER, NAMES)
    service.db.close()
    return s.storage_dir, cid, ids


@pytest.fixture
def no_summary_index(settings, tokenizer):
    service = make_service(settings, tokenizer, None)
    cid, ids = build_index(service, OWNER, NAMES)
    service.db.close()
    return settings.storage_dir, cid, ids


def _answer(storage, cid, copy_dir, answer_llm):
    retriever = open_retriever(storage, copy_dir, OWNER, cid, FakeEmbedder())
    llm, backend = answer_llm()
    result = answer_question("How much did revenue grow?", [], retriever, llm, OWNER, cid, k=5)
    return result, backend


# ------------------------------------------------------------------- read-only SQLite


def test_readonly_connection_rejects_writes(pending_index) -> None:
    storage, _, _ = pending_index
    con = open_readonly(storage / "app.sqlite")
    with pytest.raises(sqlite3.OperationalError):
        con.execute("UPDATE documents SET title = 'x'")


def test_readonly_open_refuses_an_unflushed_wal(tmp_path) -> None:
    path = tmp_path / "w.sqlite"
    writer = sqlite3.connect(path, isolation_level=None)
    writer.execute("PRAGMA journal_mode=WAL")
    writer.execute("PRAGMA wal_autocheckpoint=0")
    writer.execute("CREATE TABLE t (x)")
    writer.execute("INSERT INTO t VALUES (1)")
    assert (tmp_path / "w.sqlite-wal").stat().st_size > 0
    with pytest.raises(UnsafeReadError):
        open_readonly(path)
    writer.close()


def test_load_chunks_returns_only_the_scope(pending_index) -> None:
    storage, cid, ids = pending_index
    chunks = load_chunks(open_readonly(storage / "app.sqlite"), OWNER, cid)
    assert chunks and {c.document_id for c in chunks} == set(ids.values())
    assert all(c.owner_id == OWNER and c.collection_id == cid for c in chunks)
    assert load_chunks(open_readonly(storage / "app.sqlite"), "someone-else", cid) == []


# --------------------------------------------------------------------- Chroma copy


def test_vector_copy_has_every_stored_vector(pending_index, tmp_path) -> None:
    storage, cid, _ = pending_index
    copy = copy_vector_store(storage, tmp_path / "copy")
    assert copy != storage / "chroma" and not copy.is_relative_to(storage)
    chunks = load_chunks(open_readonly(storage / "app.sqlite"), OWNER, cid)
    assert ChromaStore(copy).count(OWNER, cid) == len(chunks)


def test_vector_copy_refuses_a_destination_inside_storage(pending_index) -> None:
    storage, _, _ = pending_index
    with pytest.raises(ValueError):
        copy_vector_store(storage, storage / "tmp-copy")


def test_retriever_refuses_a_different_embedding_model(pending_index, tmp_path) -> None:
    """Query vectors must come from the model that made the stored vectors."""
    storage, cid, _ = pending_index
    with pytest.raises(EmbedderMismatchError):
        open_retriever(storage, tmp_path / "copy", OWNER, cid, FakeEmbedder(dim=32))


# ---------------------------------------------------------------- original untouched


def test_fingerprint_ignores_the_llm_store_and_sees_changes(pending_index) -> None:
    storage, _, _ = pending_index
    before = storage_fingerprint(storage)
    assert "app.sqlite" in before and any(k.startswith("chroma/") for k in before)
    assert not any(k.startswith("llm.sqlite") for k in before)
    (storage / "llm.sqlite").write_bytes(b"changed")  # LLM usage/cache may change
    assert storage_fingerprint(storage) == before
    victim = next(p for p in (storage / "files").rglob("*") if p.is_file())
    victim.write_bytes(victim.read_bytes() + b"x")
    assert storage_fingerprint(storage) != before


def test_baseline_with_summary_pending_leaves_storage_untouched(
    pending_index, answer_llm, tmp_path
) -> None:
    storage, cid, ids = pending_index
    before_files = storage_fingerprint(storage)
    before = summary_snapshot(open_readonly(storage / "app.sqlite"), OWNER, cid)
    assert {v["summary_status"] for v in before.values()} == {"pending"}
    assert set(before) == set(ids.values())

    result, backend = _answer(storage, cid, tmp_path / "copy", answer_llm)

    assert result.chunk_ids and result.answer
    assert [name for name, _ in backend.calls] == ["BaselineAnswer"]  # never a summary call
    assert summary_snapshot(open_readonly(storage / "app.sqlite"), OWNER, cid) == before
    assert storage_fingerprint(storage) == before_files


def test_baseline_needs_no_summary(no_summary_index, answer_llm, tmp_path) -> None:
    storage, cid, _ = no_summary_index
    snap = summary_snapshot(open_readonly(storage / "app.sqlite"), OWNER, cid)
    assert {v["summary_status"] for v in snap.values()} == {"skipped"}
    result, _ = _answer(storage, cid, tmp_path / "copy", answer_llm)
    assert result.chunk_ids and result.answer
