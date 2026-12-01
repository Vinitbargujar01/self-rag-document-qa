"""Naive vector retrieval for the Phase 2 baseline, reading the Phase 1 index without
changing it (D-037).

- Chunk records and collection settings come from SQLite opened read-only and immutable,
  never through `Database`, whose migrations write.
- Vectors are the stored Phase 1 vectors, read from a copy of the Chroma folder made
  outside storage; Chroma is never opened on the original.
- Only the question is embedded, with the collection's own embedding model.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from app.ingestion.embed import Embedder
from app.storage.vectors import VectorStore


class UnsafeReadError(RuntimeError):
    """The database has unflushed writes in its WAL; an immutable read would miss them."""


class ScopeError(RuntimeError):
    """The vector store returned a chunk outside the caller's owner/collection (rule 20)."""


class IndexMismatchError(RuntimeError):
    """A stored vector has no chunk record: the index and the database disagree."""


class EmbedderMismatchError(RuntimeError):
    """The query embedder is not the model that made the stored vectors."""


@dataclass(frozen=True)
class ChunkRecord:
    chunk_id: str
    owner_id: str
    collection_id: str
    document_id: str
    file_name: str
    chunk_index: int
    text: str
    embed_text: str
    section_path: tuple[str, ...]
    page: int | None
    line_start: int | None
    line_end: int | None


def open_readonly(path: Path) -> sqlite3.Connection:
    """Open SQLite so that nothing can be written, not even its lock files."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    wal = path.with_name(path.name + "-wal")
    if wal.exists() and wal.stat().st_size > 0:
        raise UnsafeReadError(f"{wal} is not empty; refusing an immutable read")
    con = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro&immutable=1", uri=True)
    con.row_factory = sqlite3.Row
    return con


def load_chunks(
    con: sqlite3.Connection, owner_id: str, collection_id: str, *, ready_only: bool = False
) -> list[ChunkRecord]:
    """The collection's chunk records. With `ready_only`, chunks of documents that are still
    processing or failed are left out (the running app, D-075); the default keeps every chunk,
    as the evaluation runners always did (D-037)."""
    only_ready = " AND document_id IN (SELECT id FROM documents WHERE status = 'ready')"
    rows = con.execute(
        "SELECT id, owner_id, collection_id, document_id, file_name, chunk_index, text,"
        " embed_text, section_path, page, line_start, line_end FROM chunks"
        " WHERE owner_id = ? AND collection_id = ?"
        + (only_ready if ready_only else "")
        + " ORDER BY document_id, chunk_index",
        (owner_id, collection_id),
    ).fetchall()
    return [
        ChunkRecord(
            chunk_id=r["id"],
            owner_id=r["owner_id"],
            collection_id=r["collection_id"],
            document_id=r["document_id"],
            file_name=r["file_name"],
            chunk_index=r["chunk_index"],
            text=r["text"],
            embed_text=r["embed_text"],
            section_path=tuple(json.loads(r["section_path"])),
            page=r["page"],
            line_start=r["line_start"],
            line_end=r["line_end"],
        )
        for r in rows
    ]


def copy_vector_store(storage: Path, dest: Path) -> Path:
    """Copy `storage/chroma` to `dest/chroma` (outside storage) and return the copy."""
    storage, dest = Path(storage).resolve(), Path(dest).resolve()
    if dest.is_relative_to(storage):
        raise ValueError(f"the copy must be outside {storage}")
    target = dest / "chroma"
    if target.exists():
        raise FileExistsError(target)
    shutil.copytree(storage / "chroma", target)
    return target


class NaiveRetriever:
    """Top-k by stored vectors; returns chunk records with their similarity scores."""

    def __init__(self, vectors: VectorStore, chunks: list[ChunkRecord], embedder: Embedder) -> None:
        self.vectors = vectors
        self.embedder = embedder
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
        vector = self.embedder.embed_query(query)
        out: list[tuple[ChunkRecord, float]] = []
        for chunk_id, score in self.vectors.query(
            owner_id, collection_id, vector, k, document_ids=doc_ids
        ):
            record = self._by_id.get(chunk_id)
            if record is None:
                raise IndexMismatchError(f"vector {chunk_id} has no chunk record")
            if record.owner_id != owner_id or record.collection_id != collection_id:
                raise ScopeError(f"chunk {chunk_id} is outside the requested scope")
            out.append((record, score))
        return out


def open_retriever(
    storage: Path, copy_dir: Path, owner_id: str, collection_id: str, embedder: Embedder
) -> NaiveRetriever:
    """Read-only chunk records + a Chroma copy, checked against the collection's model."""
    from app.storage.vectors import ChromaStore

    con = open_readonly(Path(storage) / "app.sqlite")
    try:
        row = con.execute(
            "SELECT embedding_model FROM collections WHERE id = ? AND owner_id = ?",
            (collection_id, owner_id),
        ).fetchone()
        if row is None:
            raise LookupError(f"collection {collection_id} not found")
        if row["embedding_model"] != embedder.name:
            raise EmbedderMismatchError(
                f"collection uses {row['embedding_model']}, query embedder is {embedder.name}"
            )
        chunks = load_chunks(con, owner_id, collection_id)
    finally:
        con.close()
    copy = copy_vector_store(storage, copy_dir)
    return NaiveRetriever(ChromaStore(copy), chunks, embedder)
