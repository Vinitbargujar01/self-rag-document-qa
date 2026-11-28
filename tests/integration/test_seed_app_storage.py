"""Phase 6 (D-066): the app gets its own data folder, seeded from storage without writing it."""

from __future__ import annotations

import importlib.util
import sqlite3
from pathlib import Path

import pytest

from eval.baseline_run import storage_fingerprint
from tests.conftest import build_index

ROOT = Path(__file__).resolve().parents[2]


def load_script():
    spec = importlib.util.spec_from_file_location(
        "seed_script", ROOT / "scripts" / "seed_app_storage.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def counts(path: Path) -> tuple[int, int, int]:
    con = sqlite3.connect(path)
    try:
        return tuple(
            con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
            for t in ("collections", "documents", "chunks")
        )
    finally:
        con.close()


@pytest.fixture
def source(settings, service):
    build_index(service, "local", ["px114_maintenance_log.txt", "lake_orvane_field_notes.md"])
    service.db.close()
    return settings.storage_dir


def test_seed_copies_records_vectors_and_files_and_leaves_the_source_alone(source, tmp_path):
    before = storage_fingerprint(source)
    dest = tmp_path / "appdata"
    report = load_script().seed(source, dest)
    assert storage_fingerprint(source) == before
    assert counts(dest / "app.sqlite") == counts(source / "app.sqlite")
    assert (dest / "chroma").is_dir() and (dest / "files").is_dir()
    assert sorted(p.name for p in (dest / "files").rglob("*") if p.is_file()) == sorted(
        p.name for p in (source / "files").rglob("*") if p.is_file()
    )
    assert report["documents"] == 2
    assert not (dest / "llm.sqlite").exists()  # the counter stays in storage (usage_db_path)


def test_seed_refuses_an_existing_destination(source, tmp_path):
    dest = tmp_path / "appdata"
    dest.mkdir()
    with pytest.raises(FileExistsError):
        load_script().seed(source, dest)


def test_seed_refuses_a_destination_inside_storage(source):
    with pytest.raises(ValueError):
        load_script().seed(source, source / "app")


def test_seeded_vectors_answer_a_search(source, tmp_path, settings, tokenizer):
    from app.ingestion.embed import FakeEmbedder
    from app.storage.vectors import ChromaStore

    dest = tmp_path / "appdata"
    load_script().seed(source, dest)
    con = sqlite3.connect(dest / "app.sqlite")
    cid = con.execute("SELECT id FROM collections").fetchone()[0]
    con.close()
    hits = ChromaStore(dest / "chroma").query("local", cid, FakeEmbedder().embed_query("PX-114"), 3)
    assert hits
