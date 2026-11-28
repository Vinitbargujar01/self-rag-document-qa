"""Hybrid retrieval (Phase 3): vector and keyword candidates fused with RRF."""

from __future__ import annotations

from app.baseline import Retriever
from app.retrieval.fusion import rrf
from app.retrieval.naive import ChunkRecord


class HybridRetriever:
    """Asks vector search for `candidates` hits and keyword search for `keyword_candidates`
    (default: the same), fuses the two rankings, returns the top k with their RRF scores."""

    def __init__(
        self,
        vector: Retriever,
        keyword: Retriever,
        candidates: int,
        rrf_k: int,
        keyword_candidates: int | None = None,
    ):
        self.vector = vector
        self.keyword = keyword
        self.candidates = candidates
        self.rrf_k = rrf_k
        self.keyword_candidates = candidates if keyword_candidates is None else keyword_candidates

    def search(
        self,
        owner_id: str,
        collection_id: str,
        query: str,
        k: int,
        doc_ids: list[str] | None = None,
    ) -> list[tuple[ChunkRecord, float]]:
        lists = [
            self.vector.search(owner_id, collection_id, query, self.candidates, doc_ids=doc_ids),
            self.keyword.search(
                owner_id, collection_id, query, self.keyword_candidates, doc_ids=doc_ids
            ),
        ]
        records = {c.chunk_id: c for hits in lists for c, _ in hits}
        fused = rrf([[c.chunk_id for c, _ in hits] for hits in lists], self.rrf_k)
        return [(records[i], score) for i, score in fused[:k]]
