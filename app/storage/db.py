"""SQLite records, keyword index (FTS5), summaries and jobs.

Every table carries owner_id and collection_id, and every read takes both, so one owner can
never see another owner's rows (rule 20). Chats (Phase 5, D-064): conversations and
messages, read and written through app/storage/chats.py.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS collections (
    id TEXT PRIMARY KEY,
    owner_id TEXT NOT NULL,
    name TEXT NOT NULL,
    embedding_model TEXT NOT NULL,
    chunk_target_tokens INTEGER NOT NULL,
    chunk_max_tokens INTEGER NOT NULL,
    chunk_overlap_ratio REAL NOT NULL,
    pipeline_version TEXT NOT NULL,
    needs_reindex INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    UNIQUE (owner_id, name)
);
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    owner_id TEXT NOT NULL,
    collection_id TEXT NOT NULL REFERENCES collections(id),
    file_name TEXT NOT NULL,
    stored_name TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    kind TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    title TEXT,
    status TEXT NOT NULL CHECK (status IN ('processing', 'ready', 'failed')),
    error TEXT,
    parse_report TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    UNIQUE (collection_id, sha256)
);
CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY,
    owner_id TEXT NOT NULL,
    collection_id TEXT NOT NULL,
    document_id TEXT NOT NULL REFERENCES documents(id),
    file_name TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    text TEXT NOT NULL,
    embed_text TEXT NOT NULL,
    kind TEXT NOT NULL,
    section_path TEXT NOT NULL,
    page INTEGER,
    line_start INTEGER,
    line_end INTEGER,
    token_count INTEGER NOT NULL,
    UNIQUE (document_id, chunk_index)
);
CREATE INDEX IF NOT EXISTS chunks_scope ON chunks (owner_id, collection_id, document_id);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5 (
    text,
    chunk_id UNINDEXED,
    owner_id UNINDEXED,
    collection_id UNINDEXED,
    document_id UNINDEXED,
    tokenize = 'porter unicode61'
);
CREATE TABLE IF NOT EXISTS summaries (
    document_id TEXT PRIMARY KEY REFERENCES documents(id),
    owner_id TEXT NOT NULL,
    collection_id TEXT NOT NULL,
    llm_calls INTEGER NOT NULL,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS summary_sentences (
    document_id TEXT NOT NULL REFERENCES documents(id),
    owner_id TEXT NOT NULL,
    collection_id TEXT NOT NULL,
    idx INTEGER NOT NULL,
    text TEXT NOT NULL,
    locators TEXT NOT NULL,
    PRIMARY KEY (document_id, idx)
);
CREATE TABLE IF NOT EXISTS jobs (
    document_id TEXT PRIMARY KEY REFERENCES documents(id),
    owner_id TEXT NOT NULL,
    collection_id TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('queued', 'running', 'done', 'failed')),
    step TEXT NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0,
    error TEXT,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    owner_id TEXT NOT NULL,
    collection_id TEXT NOT NULL REFERENCES collections(id),
    title TEXT NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    removed_answers INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS messages (
    id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL REFERENCES conversations(id),
    owner_id TEXT NOT NULL,
    seq INTEGER NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    standalone_question TEXT,
    answer_kind TEXT,
    confidence TEXT,
    citations_json TEXT NOT NULL DEFAULT '[]',
    trace_json TEXT NOT NULL DEFAULT '[]',
    created_at REAL NOT NULL,
    feedback TEXT CHECK (feedback IN ('up', 'down')),
    UNIQUE (conversation_id, seq)
);
"""

# Columns added after the first schema; added to existing databases on open (D-034).
DOCUMENT_COLUMNS = {
    "summary_status": "TEXT NOT NULL DEFAULT 'pending'"
    " CHECK (summary_status IN ('pending', 'done', 'failed', 'skipped'))",
    "summary_error": "TEXT",
    "summary_attempts": "INTEGER NOT NULL DEFAULT 0",
    "summary_next_at": "REAL",
}

# Tables that hold per-document rows; used by delete and by the "nothing left" test.
DOCUMENT_TABLES = ("chunks", "chunks_fts", "summary_sentences", "summaries", "jobs", "documents")


def fts5_available() -> bool:
    try:
        con = sqlite3.connect(":memory:")
        con.execute("CREATE VIRTUAL TABLE t USING fts5(x)")
        con.close()
        return True
    except sqlite3.OperationalError:
        return False


class Database:
    """Thin wrapper over one SQLite file. Thread-safe through a lock (one writer)."""

    def __init__(self, path: Path) -> None:
        if not fts5_available():  # spec fallback (rank_bm25) needs approval first
            raise RuntimeError("SQLite FTS5 is not available in this Python build")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._lock = threading.RLock()
        self._con = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._con.row_factory = sqlite3.Row
        self._con.execute("PRAGMA journal_mode=WAL")
        self._con.execute("PRAGMA foreign_keys=ON")
        self._con.executescript(SCHEMA)
        self._migrate()

    def _add_column(self, table: str, name: str, ddl: str) -> None:
        """Add a column to an older table when it is missing (safe to run on every open)."""
        have = {r["name"] for r in self._con.execute(f"PRAGMA table_info({table})")}
        if name not in have:
            self._con.execute(f"ALTER TABLE {table} ADD COLUMN {name} {ddl}")

    def _migrate(self) -> None:
        """Bring an older database up to date. Safe to run on every open."""
        # Phase 8 (D-075): how many answers were removed when a cited document was deleted
        self._add_column("conversations", "removed_answers", "INTEGER NOT NULL DEFAULT 0")
        # Phase 8 (D-075): a thumbs up or down on an answer, stored with its trace
        self._add_column("messages", "feedback", "TEXT CHECK (feedback IN ('up', 'down'))")
        existing = {r["name"] for r in self._con.execute("PRAGMA table_info(documents)")}
        with self.tx() as con:
            for name, ddl in DOCUMENT_COLUMNS.items():
                if name not in existing:
                    con.execute(f"ALTER TABLE documents ADD COLUMN {name} {ddl}")
            if "summary_status" not in existing:
                con.execute(
                    "UPDATE documents SET summary_status = 'done'"
                    " WHERE id IN (SELECT document_id FROM summaries)"
                )
                # Before D-034, a failed summary failed the whole document even though it was
                # fully indexed. Those documents become ready, with the summary pending and
                # retried no sooner than one hour after the failure.
                con.execute(
                    "UPDATE documents SET status = 'ready', summary_status = 'pending',"
                    " summary_error = error, error = NULL, summary_next_at = updated_at + 3600"
                    " WHERE status = 'failed' AND id IN"
                    " (SELECT document_id FROM jobs WHERE step = 'indexed')"
                )
                con.execute(
                    "UPDATE jobs SET status = 'done', error = NULL"
                    " WHERE step = 'indexed' AND document_id IN"
                    " (SELECT id FROM documents WHERE summary_status = 'pending')"
                )

    def close(self) -> None:
        with self._lock:
            self._con.close()

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._con.execute("BEGIN IMMEDIATE")
            try:
                yield self._con
            except BaseException:
                self._con.execute("ROLLBACK")
                raise
            self._con.execute("COMMIT")

    def query(self, sql: str, params: tuple | dict = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._con.execute(sql, params).fetchall()

    def one(self, sql: str, params: tuple | dict = ()) -> sqlite3.Row | None:
        rows = self.query(sql, params)
        return rows[0] if rows else None

    # -- keyword search (minimal; hybrid retrieval arrives in Phase 3) -------------
    def keyword_search(
        self,
        owner_id: str,
        collection_id: str,
        query: str,
        k: int = 10,
        document_ids: list[str] | None = None,
    ) -> list[tuple[str, float]]:
        terms = [t for t in _fts_terms(query)]
        if not terms:
            return []
        match = " OR ".join(f'"{t}"' for t in terms)
        sql = (
            "SELECT chunk_id, bm25(chunks_fts) AS score FROM chunks_fts "
            "WHERE chunks_fts MATCH ? AND owner_id = ? AND collection_id = ?"
        )
        params: list[Any] = [match, owner_id, collection_id]
        if document_ids:
            sql += f" AND document_id IN ({','.join('?' * len(document_ids))})"
            params += document_ids
        sql += " ORDER BY score LIMIT ?"
        params.append(k)
        return [(r["chunk_id"], -r["score"]) for r in self.query(sql, tuple(params))]

    def count_document_rows(self, document_id: str) -> dict[str, int]:
        out = {}
        for table in DOCUMENT_TABLES:
            column = "id" if table == "documents" else "document_id"
            row = self.one(f"SELECT COUNT(*) AS n FROM {table} WHERE {column} = ?", (document_id,))
            out[table] = row["n"] if row else 0
        return out


def _fts_terms(query: str) -> list[str]:
    import re

    return [t for t in re.findall(r"[A-Za-z0-9][A-Za-z0-9\-_.]*", query) if len(t) > 1][:32]


def now() -> float:
    return time.time()


def dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)
