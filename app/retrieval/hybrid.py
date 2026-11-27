"""Hybrid retrieval (Phase 3): vector and keyword candidates fused with RRF."""

from __future__ import annotations

from app.baseline import Retriever
from app.retrieval.fusion import rrf
from app.retrieval.naive import ChunkRecord


class HybridRetriever:
    """Asks each retriever for `candidates` hits, fuses the two rankings, returns the top k
    with their RRF scores."""

    def __init__(self, vector: Retriever, keyword: Retriever, candidates: int, rrf_k: int):
        self.vector = vector
        self.keyword = keyword
        self.candidates = candidates
        self.rrf_k = rrf_k

    def search(
        self, owner_id: str, collection_id: str, query: str, k: int
    ) -> list[tuple[ChunkRecord, float]]:
        lists = [
            r.search(owner_id, collection_id, query, self.candidates)
            for r in (self.vector, self.keyword)
        ]
        records = {c.chunk_id: c for hits in lists for c, _ in hits}
        fused = rrf([[c.chunk_id for c, _ in hits] for hits in lists], self.rrf_k)
        return [(records[i], score) for i, score in fused[:k]]
