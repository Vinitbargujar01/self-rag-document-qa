"""Phase 8 (D-075): a fingerprint of the evaluation evidence, 0 requests, read only.

  env -u GOOGLE_API_KEY -u GEMINI_API_KEY uv run python scripts/evidence_hash.py

Prints three digests as JSON: the benchmark's cached model answers (the `llm_cache` rows of
storage/llm.sqlite, not its usage counter, which any live run changes), the benchmark's
storage (every file except llm.sqlite*, the same rule as `storage_fingerprint`) and the
Phase 7 results. Run it before and after Phase 8; the digests must be equal. A fresh install
without the evidence prints "missing" for that part.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.baseline_run import storage_fingerprint  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def _digest(parts: list[str]) -> str:
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()


def _cache_rows(db: Path) -> str:
    if not db.is_file():
        return "missing"
    con = sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True)
    try:
        rows = con.execute("SELECT * FROM llm_cache ORDER BY key").fetchall()
    finally:
        con.close()
    return _digest([json.dumps(list(r), default=str) for r in rows])


def _storage(storage: Path) -> str:
    if not storage.is_dir():
        return "missing"
    files = storage_fingerprint(storage)
    return _digest([f"{name} {sha}" for name, sha in files.items()])


def _results(folder: Path) -> str:
    if not folder.is_dir():
        return "missing"
    parts = [
        f"{p.relative_to(folder).as_posix()} {hashlib.sha256(p.read_bytes()).hexdigest()}"
        for p in sorted(folder.rglob("*"))
        if p.is_file()
    ]
    return _digest(parts)


def evidence_hash(root: Path = ROOT) -> dict[str, str]:
    root = Path(root)
    return {
        "benchmark_cache_rows": _cache_rows(root / "storage" / "llm.sqlite"),
        "benchmark_storage": _storage(root / "storage"),
        "phase7_results": _results(root / "eval" / "results" / "phase7"),
    }


if __name__ == "__main__":
    print(json.dumps(evidence_hash(), indent=2))
