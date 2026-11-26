"""Vector stores behind a small interface. Every call is scoped by owner and collection."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Protocol


class VectorStore(Protocol):
    def upsert(
        self,
        collection_id: str,
        ids: list[str],
        vectors: list[list[float]],
        metadatas: list[dict[str, Any]],
    ) -> None: ...

    def query(
        self,
        owner_id: str,
        collection_id: str,
        vector: list[float],
        k: int,
        document_ids: list[str] | None = None,
    ) -> list[tuple[str, float]]:
        """Return (chunk id, cosine similarity) pairs, best first."""
        ...

    def delete_document(self, owner_id: str, collection_id: str, document_id: str) -> None: ...

    def count(self, owner_id: str, collection_id: str, document_id: str | None = None) -> int: ...


def _where(owner_id: str, collection_id: str, document_ids: list[str] | None = None) -> dict:
    clauses: list[dict[str, Any]] = [{"owner_id": owner_id}, {"collection_id": collection_id}]
    if document_ids:
        clauses.append({"document_id": {"$in": list(document_ids)}})
    return {"$and": clauses}


class ChromaStore:
    """Persistent Chroma; one Chroma collection per app collection; telemetry off."""

    def __init__(self, path: Path) -> None:
        import chromadb
        from chromadb.config import Settings as ChromaSettings

        path.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(path), settings=ChromaSettings(anonymized_telemetry=False)
        )

    def _col(self, collection_id: str):
        return self._client.get_or_create_collection(
            name=f"c_{collection_id}",
            metadata={"hnsw:space": "cosine"},
            embedding_function=None,  # we always pass vectors; never download Chroma's model
        )

    def upsert(self, collection_id, ids, vectors, metadatas) -> None:
        if ids:
            self._col(collection_id).upsert(ids=ids, embeddings=vectors, metadatas=metadatas)

    def query(self, owner_id, collection_id, vector, k, document_ids=None):
        col = self._col(collection_id)
        result = col.query(
            query_embeddings=[vector],
            n_results=k,
            where=_where(owner_id, collection_id, document_ids),
        )
        ids = result["ids"][0] if result["ids"] else []
        distances = result["distances"][0] if result["distances"] else []
        return [(i, 1.0 - d) for i, d in zip(ids, distances, strict=True)]

    def delete_document(self, owner_id, collection_id, document_id) -> None:
        self._col(collection_id).delete(where=_where(owner_id, collection_id, [document_id]))

    def count(self, owner_id, collection_id, document_id=None) -> int:
        got = self._col(collection_id).get(
            where=_where(owner_id, collection_id, [document_id] if document_id else None),
            include=[],
        )
        return len(got["ids"])


class InMemoryVectorStore:
    """Exact cosine search in memory; for unit tests."""

    def __init__(self) -> None:
        self._rows: dict[str, tuple[str, list[float], dict[str, Any]]] = {}

    def upsert(self, collection_id, ids, vectors, metadatas) -> None:
        for i, v, m in zip(ids, vectors, metadatas, strict=True):
            self._rows[i] = (collection_id, v, m)

    def _match(self, meta, owner_id, collection_id, document_ids) -> bool:
        return (
            meta["owner_id"] == owner_id
            and meta["collection_id"] == collection_id
            and (not document_ids or meta["document_id"] in document_ids)
        )

    def query(self, owner_id, collection_id, vector, k, document_ids=None):
        def cos(a, b):
            na = math.sqrt(sum(x * x for x in a)) or 1.0
            nb = math.sqrt(sum(x * x for x in b)) or 1.0
            return sum(x * y for x, y in zip(a, b, strict=True)) / (na * nb)

        scored = [
            (i, cos(vector, v))
            for i, (_, v, m) in self._rows.items()
            if self._match(m, owner_id, collection_id, document_ids)
        ]
        return sorted(scored, key=lambda x: -x[1])[:k]

    def delete_document(self, owner_id, collection_id, document_id) -> None:
        for i in [
            i
            for i, (_, _, m) in self._rows.items()
            if self._match(m, owner_id, collection_id, [document_id])
        ]:
            del self._rows[i]

    def count(self, owner_id, collection_id, document_id=None) -> int:
        return sum(
            1
            for _, _, m in self._rows.values()
            if self._match(m, owner_id, collection_id, [document_id] if document_id else None)
        )
