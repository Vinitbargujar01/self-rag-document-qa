"""Reciprocal rank fusion (Phase 3): score = sum over lists of 1 / (k + rank)."""

from __future__ import annotations

from collections.abc import Sequence


def rrf(ranked_lists: Sequence[Sequence[str]], k: int) -> list[tuple[str, float]]:
    """Fuse ranked id lists (rank 1 first). Ties keep the order of first appearance, reading
    the lists in the order given (vector first, then keyword)."""
    if k < 1:
        raise ValueError(f"rrf k must be at least 1, got {k}")
    scores: dict[str, float] = {}
    for ids in ranked_lists:
        for rank, item in enumerate(ids, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: -kv[1])  # stable: ties keep insertion order
