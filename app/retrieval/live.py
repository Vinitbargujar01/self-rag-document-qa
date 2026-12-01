"""Retrievers over live storage for the running app (Phase 6, D-066).

The stage runners search a fixed snapshot (`naive.py`, `keyword.py`); the app must see a
document as soon as its job indexes it, and never one that was deleted. These classes load
the collection's chunk records on every search, through a read-only connection to the app's
database, with the snapshot retrievers' owner and collection checks (rule 20). A hit whose
record is not visible yet (its document is being indexed at that moment) is skipped. Only
documents that are ready are searched (Phase 8, D-075): one that is processing or failed has
chunks on disk but is not answered from.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path

from app.ingestion.embed import Embedder
from app.retrieval.keyword import keyword_search
from app.retrieval.naive import ChunkRecord, ScopeError, load_chunks
from app.retrieval.overview import SummaryDoc, summary_record
from app.storage.vectors import VectorStore


def read_connection(db_path: Path) -> sqlite3.Connection:
    con = sqlite3.connect(f"{Path(db_path).resolve().as_uri()}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    return con


class LiveVectorRetriever:
    def __init__(self, db_path: Path, vectors: VectorStore, embedder: Embedder) -> None:
        self.db_path, self.vectors, self.embedder = Path(db_path), vectors, embedder

    def search(self, owner_id, collection_id, query, k, doc_ids=None):
        if doc_ids is not None and not doc_ids:
            return []
        with closing(read_connection(self.db_path)) as con:
            chunks = load_chunks(con, owner_id, collection_id, ready_only=True)
        scope = _ready_scope(chunks, doc_ids)
        if not scope:
            return []
        hits = self.vectors.query(
            owner_id, collection_id, self.embedder.embed_query(query), k, document_ids=scope
        )
        return _records(hits, chunks, owner_id, collection_id)


class LiveKeywordRetriever:
    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)

    def search(self, owner_id, collection_id, query, k, doc_ids=None):
        if doc_ids is not None and not doc_ids:
            return []
        with closing(read_connection(self.db_path)) as con:
            chunks = load_chunks(con, owner_id, collection_id, ready_only=True)
            scope = _ready_scope(chunks, doc_ids)
            if not scope:
                return []
            hits = keyword_search(con, owner_id, collection_id, query, k, document_ids=scope)
        return _records(hits, chunks, owner_id, collection_id)


def _ready_scope(chunks, doc_ids) -> list[str]:
    """The documents a search may use: the ready ones (the chunks passed in are ready-only),
    narrowed to the selected ones. Passing this to the search itself means documents that are
    still processing never take up places in the top k (D-076)."""
    ready = sorted({c.document_id for c in chunks})
    return ready if doc_ids is None else [d for d in ready if d in set(doc_ids)]


def _records(hits, chunks, owner_id, collection_id) -> list[tuple[ChunkRecord, float]]:
    """Hits with their records. A hit whose record is not visible yet (a job is indexing that
    document right now) is skipped, not an error (review fix 7); scope is still checked."""
    by_id = {c.chunk_id: c for c in chunks}
    out = []
    for chunk_id, score in hits:
        record = by_id.get(chunk_id)
        if record is None:
            continue
        if record.owner_id != owner_id or record.collection_id != collection_id:
            raise ScopeError(f"chunk {chunk_id} is outside the requested scope")
        out.append((record, score))
    return out


def _summary_lookup(con, owner_id: str, summary_id: str) -> ChunkRecord | None:
    """`sum:<document id>:<index>` (an overview answer's source) -> its summary sentence as
    a record, this owner's only (review finding 1)."""
    parts = summary_id.split(":")
    if len(parts) != 3 or not parts[2].isdigit():
        return None
    doc_id, idx = parts[1], int(parts[2])
    row = con.execute(
        "SELECT d.collection_id, d.file_name, s.text, s.locators FROM summary_sentences s"
        " JOIN documents d ON d.id = s.document_id"
        " WHERE s.document_id = ? AND s.idx = ? AND s.owner_id = ? AND d.owner_id = ?",
        (doc_id, idx, owner_id, owner_id),
    ).fetchone()
    if row is None:
        return None
    doc = SummaryDoc(doc_id, owner_id, row["collection_id"], row["file_name"],
                     [(idx, row["text"], json.loads(row["locators"]))])  # fmt: skip
    return summary_record(doc, idx)


def chunk_lookup(db_path: Path):
    """The chat service's ChunkLookup over live storage: only this owner's chunks and
    summary sentences."""

    def lookup(owner_id: str, chunk_ids: Sequence[str]) -> dict[str, ChunkRecord]:
        wanted = {i for i in chunk_ids if not i.startswith("sum:")}
        summaries = [i for i in dict.fromkeys(chunk_ids) if i.startswith("sum:")]
        if not wanted and not summaries:
            return {}
        out: dict[str, ChunkRecord] = {}
        with closing(read_connection(db_path)) as con:
            if wanted:
                rows = con.execute(
                    "SELECT DISTINCT collection_id FROM chunks WHERE owner_id = ? AND id IN"
                    f" ({','.join('?' * len(wanted))})",
                    (owner_id, *wanted),
                ).fetchall()
                for row in rows:
                    for record in load_chunks(con, owner_id, row["collection_id"]):
                        if record.chunk_id in wanted:
                            out[record.chunk_id] = record
            for sid in summaries:
                if (record := _summary_lookup(con, owner_id, sid)) is not None:
                    out[sid] = record
        return out

    return lookup
