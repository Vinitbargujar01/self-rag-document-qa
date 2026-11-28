"""Reranking (Phase 3): a cross-encoder scores (question, chunk text) pairs over the
candidate pool and the pool is reordered by that score.

The scorer is anything with `predict(pairs) -> scores`; the real one is a
sentence-transformers CrossEncoder (`load_cross_encoder`), which reads at most
`reranker_max_tokens` = 512 tokens per pair (D-003): the end of a longer pair is cut off.
`chunks_over_limit` reports which chunks that affects.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Literal, Protocol

from app.baseline import Retriever
from app.retrieval.naive import ChunkRecord

TextField = Literal["text", "embed_text"]


class Scorer(Protocol):
    def predict(self, pairs: list[tuple[str, str]]) -> Sequence[float]: ...


class RerankingRetriever:
    """Asks the base retriever for `candidates` hits, reorders them by the scorer, returns
    the top k (ties keep the base order). The final cut to 5 is the caller's k."""

    def __init__(
        self, base: Retriever, scorer: Scorer, candidates: int, text_field: TextField = "text"
    ) -> None:
        self.base = base
        self.scorer = scorer
        self.candidates = candidates
        self.text_field = text_field  # "text" = body; "embed_text" = title + section + body

    def search(
        self,
        owner_id: str,
        collection_id: str,
        query: str,
        k: int,
        doc_ids: list[str] | None = None,
    ) -> list[tuple[ChunkRecord, float]]:
        pool = [
            c
            for c, _ in self.base.search(
                owner_id, collection_id, query, self.candidates, doc_ids=doc_ids
            )
        ]
        if not pool:
            return []
        scores = [
            float(s)
            for s in self.scorer.predict([(query, getattr(c, self.text_field)) for c in pool])
        ]
        ranked = sorted(zip(pool, scores, strict=True), key=lambda cs: -cs[1])  # stable
        return ranked[:k]


def load_cross_encoder(model: str, device: str, max_length: int):
    """The real scorer; local files only (the model is fetched by scripts/fetch_models.py)."""
    from sentence_transformers import CrossEncoder

    return CrossEncoder(model, device=device, max_length=max_length, local_files_only=True)


def median_question(questions: Sequence[str]) -> str:
    """The median question by character length (the lower middle one for an even count)."""
    ordered = sorted(questions, key=len)
    return ordered[(len(ordered) - 1) // 2]


def chunks_over_limit(
    question: str,
    chunks: Sequence[ChunkRecord],
    count_pair: Callable[[str, str], int],
    limit: int,
    text_field: TextField = "text",
) -> list[str]:
    """Ids of chunks whose (question, text) pair is longer than the reranker window."""
    return [c.chunk_id for c in chunks if count_pair(question, getattr(c, text_field)) > limit]
