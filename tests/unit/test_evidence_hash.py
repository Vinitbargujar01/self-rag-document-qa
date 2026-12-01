"""Phase 8 Task 0 (D-075): a fingerprint of the evaluation evidence (the benchmark's cached model
answers, its storage and the Phase 7 results), so the phase can prove it never touched them.
Temp folders only: no real storage, no network."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from scripts.evidence_hash import evidence_hash


def make_root(tmp_path: Path) -> Path:
    storage = tmp_path / "storage"
    storage.mkdir()
    (storage / "app.sqlite").write_bytes(b"app")
    con = sqlite3.connect(storage / "llm.sqlite")
    con.execute("CREATE TABLE usage (day TEXT, requests INTEGER)")
    con.execute("CREATE TABLE llm_cache (key TEXT PRIMARY KEY, response TEXT)")
    con.execute("INSERT INTO usage VALUES ('2026-12-01', 5)")
    con.execute("INSERT INTO llm_cache VALUES ('k1', 'answer 1')")
    con.commit()
    con.close()
    phase7 = tmp_path / "eval" / "results" / "phase7"
    phase7.mkdir(parents=True)
    (phase7 / "scores.json").write_text('{"a": 1}')
    return tmp_path


def test_cache_rows_hash_ignores_the_usage_counter(tmp_path) -> None:
    root = make_root(tmp_path)
    before = evidence_hash(root)
    con = sqlite3.connect(root / "storage" / "llm.sqlite")
    con.execute("UPDATE usage SET requests = 99")
    con.commit()
    con.close()
    assert evidence_hash(root)["benchmark_cache_rows"] == before["benchmark_cache_rows"]
    con = sqlite3.connect(root / "storage" / "llm.sqlite")
    con.execute("INSERT INTO llm_cache VALUES ('k2', 'answer 2')")
    con.commit()
    con.close()
    assert evidence_hash(root)["benchmark_cache_rows"] != before["benchmark_cache_rows"]


def test_storage_hash_skips_the_llm_store_and_sees_every_other_file(tmp_path) -> None:
    root = make_root(tmp_path)
    before = evidence_hash(root)["benchmark_storage"]
    con = sqlite3.connect(root / "storage" / "llm.sqlite")  # a live run only moves the counter
    con.execute("UPDATE usage SET requests = requests + 1")
    con.commit()
    con.close()
    assert evidence_hash(root)["benchmark_storage"] == before
    (root / "storage" / "app.sqlite").write_bytes(b"app changed")
    assert evidence_hash(root)["benchmark_storage"] != before


def test_phase7_results_hash_sees_a_changed_or_new_file(tmp_path) -> None:
    root = make_root(tmp_path)
    before = evidence_hash(root)["phase7_results"]
    (root / "eval" / "results" / "phase7" / "scores.json").write_text('{"a": 2}')
    changed = evidence_hash(root)["phase7_results"]
    assert changed != before
    (root / "eval" / "results" / "phase7" / "new.txt").write_text("x")
    assert evidence_hash(root)["phase7_results"] != changed


def test_a_fresh_install_without_evidence_gives_a_marker_not_a_crash(tmp_path) -> None:
    assert evidence_hash(tmp_path) == {
        "benchmark_cache_rows": "missing",
        "benchmark_storage": "missing",
        "phase7_results": "missing",
    }
