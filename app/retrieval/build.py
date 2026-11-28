"""The retriever the settings describe (D-044 to D-047): vector, keyword or hybrid search,
optionally reranked. Moved here from eval/retrieval_eval.py before Phase 6 (D-051)."""

from __future__ import annotations

from app.baseline import Retriever
from app.config import Settings
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.rerank import RerankingRetriever, Scorer


def build_retriever(
    settings: Settings, vector: Retriever, keyword: Retriever, scorer: Scorer | None = None
) -> Retriever:
    if settings.retrieval_mode == "vector":
        base = vector
    elif settings.retrieval_mode == "keyword":
        base = keyword
    else:
        base = HybridRetriever(
            vector,
            keyword,
            settings.hybrid_candidates,
            settings.rrf_k,
            keyword_candidates=settings.fts_candidates,
        )
    if settings.reranker == "none":
        return base
    if scorer is None:
        raise ValueError("reranker 'cross_encoder' needs a scorer")
    return RerankingRetriever(base, scorer, settings.hybrid_candidates, settings.reranker_text)
