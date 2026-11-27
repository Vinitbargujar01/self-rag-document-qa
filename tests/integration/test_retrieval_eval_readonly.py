"""Phase 3 eval runs on the read-only index and proves storage is unchanged (D-037)."""

from __future__ import annotations

import pytest

from app.ingestion.embed import FakeEmbedder
from app.retrieval.naive import open_retriever
from eval.baseline_run import StorageChangedError, storage_fingerprint
from eval.retrieval_eval import eval_rows, guarded
from eval.schema import Fact, GoldenQuestion
from tests.conftest import build_index, make_service

OWNER = "local"
NAMES = ["velmora_annual_report_2025.pdf", "lake_orvane_field_notes.md"]


@pytest.fixture
def index(settings, tokenizer):
    service = make_service(settings, tokenizer, None)
    cid, _ = build_index(service, OWNER, NAMES)
    service.db.close()
    return settings.storage_dir, cid


def test_eval_on_the_real_index_leaves_storage_unchanged(index, tmp_path, tokenizer) -> None:
    storage, cid = index
    before = storage_fingerprint(storage)
    question = GoldenQuestion(id="A", type="answerable", question="How much did revenue grow?",
                              expected_answer="x", fact_ids=["F"], should_refuse=False)  # fmt: skip
    fact = Fact(id="F", file="velmora_annual_report_2025.pdf", page=1, evidence="evidence text")

    def run():
        retriever = open_retriever(storage, tmp_path / "copy", OWNER, cid, FakeEmbedder())
        return eval_rows([question], retriever=retriever, owner_id=OWNER, collection_id=cid,
                         facts_by_id={"F": fact}, count_tokens=tokenizer.count)  # fmt: skip

    rows = guarded(storage, run)
    assert len(rows) == 1 and rows[0]["context_chunks"] == 5
    assert storage_fingerprint(storage) == before


def test_guard_raises_when_storage_changes_during_the_run(index) -> None:
    storage, _ = index
    victim = next(p for p in (storage / "files").rglob("*") if p.is_file())

    def run():
        victim.write_bytes(victim.read_bytes() + b"x")

    with pytest.raises(StorageChangedError):
        guarded(storage, run)
