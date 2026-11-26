"""Phase 2 offline retrieval stage (D-038, 0 requests) and the storage guard (D-037)."""

from __future__ import annotations

import pytest

from app.ingestion.embed import FakeEmbedder
from app.retrieval.naive import ChunkRecord, NaiveRetriever
from app.storage.vectors import InMemoryVectorStore
from eval.baseline_run import (
    StorageChangedError,
    assert_storage_unchanged,
    read_rows,
    retrieval_summary,
    run_retrieval,
    storage_fingerprint,
)
from eval.schema import Fact, GoldenQuestion, Turn

TEXTS = {1: "Opening hours are posted at the gate.", 2: "Tickets cost four coins.",
         3: "The ferry leaves at noon from pier two."}  # fmt: skip
CHUNKS = [
    ChunkRecord(f"p{n}", "local", "c1", "d1", "r.pdf", n, t, t, ("R",), n, None, None)
    for n, t in TEXTS.items()
]
FACTS = {
    "F3": Fact(id="F3", file="r.pdf", page=3, evidence="ferry leaves at noon"),
    "F9": Fact(id="F9", file="r.pdf", page=9, evidence="not in any chunk"),
}


def retriever() -> NaiveRetriever:
    store = InMemoryVectorStore()
    meta = {"owner_id": "local", "collection_id": "c1", "document_id": "d1"}
    for c in CHUNKS:
        store.upsert("c1", [c.chunk_id], FakeEmbedder().embed_documents([c.embed_text]), [meta])
    return NaiveRetriever(store, CHUNKS, FakeEmbedder())


def q(qid, qtype, question, facts, **extra) -> GoldenQuestion:
    return GoldenQuestion(id=qid, type=qtype, question=question, expected_answer="x",
                          fact_ids=facts, should_refuse=not facts, **extra)  # fmt: skip


QUESTIONS = [
    q("A", "answerable", TEXTS[3], ["F3"]),  # identical text: rank 1
    q("B", "answerable", "Something else entirely?", ["F9"]),  # fact not indexed: miss
    q("U", "unanswerable", "Not covered at all?", []),
    q("F", "follow_up", "And when does it leave?", ["F3"],
      history=[Turn(role="user", content=TEXTS[3]), Turn(role="assistant", content="Noon.")]),
]  # fmt: skip


def run(tmp_path):
    return run_retrieval(
        QUESTIONS,
        retriever=retriever(),
        owner_id="local",
        collection_id="c1",
        facts_by_id=FACTS,
        results_dir=tmp_path,
    )


def test_retrieval_rows_score_each_question_with_facts(tmp_path) -> None:
    rows = {r["id"]: r for r in run(tmp_path)}
    assert set(rows) == {"A", "B", "F"}  # unanswerable questions have no source to find
    assert rows["A"]["hit_at_1"] is True and rows["A"]["reciprocal_rank"] == 1.0
    assert rows["A"]["ranked"][0] == "[r.pdf, p.3]"
    assert rows["B"]["hit_at_5"] is False and rows["B"]["reciprocal_rank"] == 0.0
    assert rows["A"]["all_facts_at_5"] is True
    assert read_rows(tmp_path / "baseline_retrieval.jsonl") == list(rows.values())


def test_follow_up_retrieval_uses_the_question_and_logs_a_diagnostic(tmp_path) -> None:
    row = next(r for r in run(tmp_path) if r["id"] == "F")
    assert row["retrieval_query"] == "And when does it leave?"
    assert row["diagnostic_query"] == f"{TEXTS[3]} And when does it leave?"
    assert row["diagnostic_hit_at_5"] is True
    assert "diagnostic_query" not in next(r for r in run(tmp_path) if r["id"] == "A")


def test_rerun_overwrites_instead_of_appending(tmp_path) -> None:
    run(tmp_path)
    run(tmp_path)
    assert len(read_rows(tmp_path / "baseline_retrieval.jsonl")) == 3


def test_retrieval_summary_by_type(tmp_path) -> None:
    summary = retrieval_summary(run(tmp_path))
    assert summary["answerable"] == {
        "n": 2,
        "hit_at_1": 0.5,
        "hit_at_3": 0.5,
        "hit_at_5": 0.5,
        "mrr": 0.5,
        "all_facts_at_5": 0.5,
    }
    assert summary["follow_up"]["n"] == 1 and summary["follow_up"]["diagnostic_hit_at_5"] == 1.0


def test_storage_guard_raises_on_any_change(tmp_path) -> None:
    (tmp_path / "app.sqlite").write_bytes(b"original")
    before = storage_fingerprint(tmp_path)
    assert_storage_unchanged(tmp_path, before)  # unchanged: no error
    (tmp_path / "app.sqlite").write_bytes(b"changed")
    with pytest.raises(StorageChangedError, match="app.sqlite"):
        assert_storage_unchanged(tmp_path, before)
