"""FTS5 keyword search on the read-only, immutable index (Phase 3, D-037).

The same query as `Database.keyword_search` (app/storage/db.py), run on a connection from
`open_readonly`, because the `Database` class runs migrations, which write. A test checks
that both return identical results. Scores are -bm25, so higher is better.
"""

from __future__ import annotations

import sqlite3
from typing import Any

from app.retrieval.naive import ChunkRecord, IndexMismatchError, ScopeError
from app.storage.db import _fts_terms


def keyword_search(
    con: sqlite3.Connection,
    owner_id: str,
    collection_id: str,
    query: str,
    k: int = 10,
    document_ids: list[str] | None = None,
) -> list[tuple[str, float]]:
    terms = _fts_terms(query)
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
    return [(r[0], -r[1]) for r in con.execute(sql, tuple(params)).fetchall()]


class KeywordRetriever:
    """Top-k by BM25; returns chunk records with their keyword scores."""

    def __init__(self, con: sqlite3.Connection, chunks: list[ChunkRecord]) -> None:
        self.con = con
        self._by_id = {c.chunk_id: c for c in chunks}

    def search(
        self,
        owner_id: str,
        collection_id: str,
        query: str,
        k: int,
        doc_ids: list[str] | None = None,
    ) -> list[tuple[ChunkRecord, float]]:
        if doc_ids is not None and not doc_ids:
            return []  # no document selected: nothing to search (not the whole collection)
        out: list[tuple[ChunkRecord, float]] = []
        for chunk_id, score in keyword_search(
            self.con, owner_id, collection_id, query, k, document_ids=doc_ids
        ):
            record = self._by_id.get(chunk_id)
            if record is None:
                raise IndexMismatchError(f"keyword hit {chunk_id} has no chunk record")
            if record.owner_id != owner_id or record.collection_id != collection_id:
                raise ScopeError(f"chunk {chunk_id} is outside the requested scope")
            out.append((record, score))
        return out
