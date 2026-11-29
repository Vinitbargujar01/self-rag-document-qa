"""Seed the app's own data folder from storage/ (Phase 6, D-066). Sends no Gemini request.

    env -u GOOGLE_API_KEY -u GEMINI_API_KEY HF_HUB_OFFLINE=1 \
        uv run python scripts/seed_app_storage.py --dest appdata

Copies the records (SQLite backup from a read-only, immutable connection), the vectors
(storage/chroma) and the uploaded files (storage/files). The daily counter and the LLM cache
(storage/llm.sqlite) are not copied: the app keeps using them through `usage_db_path`. The
destination must not exist and must be outside storage/; storage/ is checked unchanged after.
"""

from __future__ import annotations

import argparse
import shutil
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.retrieval.naive import open_readonly  # noqa: E402
from eval.baseline_run import assert_storage_unchanged, storage_fingerprint  # noqa: E402


def seed(source: Path, dest: Path) -> dict:
    source, dest = Path(source).resolve(), Path(dest).resolve()
    if dest.is_relative_to(source):
        raise ValueError(f"the app folder must be outside {source}")
    if dest.exists():
        raise FileExistsError(f"{dest} already exists; remove it first to seed again")
    before = storage_fingerprint(source)
    dest.mkdir(parents=True)
    src = open_readonly(source / "app.sqlite")
    out = sqlite3.connect(dest / "app.sqlite")
    try:
        src.backup(out)
        documents = out.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
        chunks = out.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    finally:
        out.close()
        src.close()
    for folder in ("chroma", "files"):
        if (source / folder).is_dir():
            shutil.copytree(source / folder, dest / folder)
    assert_storage_unchanged(source, before)
    return {"documents": documents, "chunks": chunks, "dest": str(dest)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", default=str(ROOT / "storage"))
    parser.add_argument("--dest", default=str(ROOT / "appdata"))
    args = parser.parse_args()
    report = seed(Path(args.source), Path(args.dest))
    print(f"seeded {report['dest']}: {report['documents']} documents, {report['chunks']} chunks")
    print("0 Gemini requests sent")
    return 0


if __name__ == "__main__":
    sys.exit(main())
