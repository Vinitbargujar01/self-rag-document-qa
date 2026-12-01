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


# ------------------------------------------- Phase 8 (group 8.1 review, Important 3): a fresh clone


def run_main(monkeypatch, capsys, *argv):
    script = load_script()
    monkeypatch.setattr("sys.argv", ["seed_app_storage.py", *argv])
    code = script.main()
    out = capsys.readouterr()
    return code, out.out + out.err


def test_a_missing_source_database_says_why_and_creates_nothing(tmp_path) -> None:
    script = load_script()
    with pytest.raises(FileNotFoundError, match="no app database"):
        script.seed(tmp_path / "storage", tmp_path / "appdata")
    assert not (tmp_path / "appdata").exists()  # so a second run is not a FileExistsError


def test_empty_ok_makes_an_empty_app_folder_when_there_is_no_source(tmp_path) -> None:
    script = load_script()
    report = script.seed(tmp_path / "storage", tmp_path / "appdata", empty_ok=True)
    assert (tmp_path / "appdata").is_dir() and report["documents"] == 0 and report["chunks"] == 0


def test_main_reports_a_missing_source_in_one_line(tmp_path, monkeypatch, capsys) -> None:
    code, text = run_main(monkeypatch, capsys, "--source", str(tmp_path / "storage"),
                          "--dest", str(tmp_path / "appdata"))  # fmt: skip
    assert code == 1 and "no app database" in text and "Traceback" not in text
    assert len(text.strip().splitlines()) == 1


def test_main_with_or_empty_starts_empty_on_a_fresh_clone(tmp_path, monkeypatch, capsys) -> None:
    code, text = run_main(monkeypatch, capsys, "--source", str(tmp_path / "storage"),
                          "--dest", str(tmp_path / "appdata"), "--or-empty")  # fmt: skip
    assert code == 0 and (tmp_path / "appdata").is_dir() and "empty" in text.lower()


def test_or_empty_is_repeatable_when_the_first_start_failed(tmp_path, monkeypatch, capsys) -> None:
    """A stranger's first start can fail after the empty folder was made (models not fetched
    yet); the second run must not trip over the folder it made itself."""
    for _ in range(2):
        code, text = run_main(monkeypatch, capsys, "--source", str(tmp_path / "storage"),
                              "--dest", str(tmp_path / "appdata"), "--or-empty")  # fmt: skip
        assert code == 0 and "Traceback" not in text
    assert (tmp_path / "appdata").is_dir()


def test_main_reports_an_existing_destination_in_one_line(tmp_path, monkeypatch, capsys) -> None:
    (tmp_path / "storage").mkdir()
    sqlite3.connect(tmp_path / "storage" / "app.sqlite").close()  # a real source to copy from
    (tmp_path / "appdata").mkdir()
    code, text = run_main(monkeypatch, capsys, "--source", str(tmp_path / "storage"),
                          "--dest", str(tmp_path / "appdata"))  # fmt: skip
    assert code == 1 and "already exists" in text and "Traceback" not in text
