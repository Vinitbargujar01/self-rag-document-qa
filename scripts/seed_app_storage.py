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

from app.retrieval.naive import UnsafeReadError, open_readonly  # noqa: E402
from eval.baseline_run import assert_storage_unchanged, storage_fingerprint  # noqa: E402


def seed(source: Path, dest: Path, *, empty_ok: bool = False) -> dict:
    """Copy storage/ into the app folder. A fresh clone has no storage/ (it is git-ignored):
    with `empty_ok` that makes an empty app folder, which the API fills as the user uploads;
    without it a missing source is an error, raised before anything is created."""
    source, dest = Path(source).resolve(), Path(dest).resolve()
    if dest.is_relative_to(source):
        raise ValueError(f"the app folder must be outside {source}")
    if not (source / "app.sqlite").is_file():
        if not empty_ok:
            raise FileNotFoundError(f"no app database in {source}; nothing to seed from")
        dest.mkdir(parents=True, exist_ok=True)  # repeatable: a first start may have failed
        return {"documents": 0, "chunks": 0, "dest": str(dest)}
    if dest.exists():
        raise FileExistsError(f"{dest} already exists; remove it first to seed again")
    before = storage_fingerprint(source)
    src = open_readonly(source / "app.sqlite")  # refuses a busy WAL before dest exists (D-079)
    try:
        dest.mkdir(parents=True)
        try:
            out = sqlite3.connect(dest / "app.sqlite")
            try:
                src.backup(out)
                documents = out.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
                chunks = out.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            finally:
                out.close()
            for folder in ("chroma", "files"):
                if (source / folder).is_dir():
                    shutil.copytree(source / folder, dest / folder)
        except BaseException:
            shutil.rmtree(dest, ignore_errors=True)  # a failed seed never blocks a retry
            raise
    finally:
        src.close()
    assert_storage_unchanged(source, before)
    return {"documents": documents, "chunks": chunks, "dest": str(dest)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", default=str(ROOT / "storage"))
    parser.add_argument("--dest", default=str(ROOT / "appdata"))
    parser.add_argument(
        "--or-empty",
        action="store_true",
        help="no storage/ to copy (a fresh clone): start with an empty app folder",
    )
    args = parser.parse_args()
    try:
        report = seed(Path(args.source), Path(args.dest), empty_ok=args.or_empty)
    except (FileNotFoundError, FileExistsError, ValueError, UnsafeReadError) as exc:
        print(f"cannot seed the app folder: {exc}", file=sys.stderr)
        return 1
    if (
        report["documents"] == 0
        and args.or_empty
        and not (Path(args.source) / "app.sqlite").is_file()
    ):
        print(f"created an empty app folder at {report['dest']}: add your documents in the app")
    else:
        print(
            f"seeded {report['dest']}: {report['documents']} documents, {report['chunks']} chunks"
        )
    print("0 Gemini requests sent")
    return 0


if __name__ == "__main__":
    sys.exit(main())
