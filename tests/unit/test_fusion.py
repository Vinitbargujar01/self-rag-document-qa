"""Phase 3 step 3: reciprocal rank fusion and the hybrid retriever."""

from __future__ import annotations

import pytest

from app.retrieval.fusion import rrf
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.naive import ChunkRecord


def test_rrf_adds_one_over_k_plus_rank_per_list() -> None:
    fused = rrf([["a", "b", "c"], ["c", "a"]], k=60)
    assert [i for i, _ in fused] == ["a", "c", "b"]
    scores = dict(fused)
    assert scores["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert scores["c"] == pytest.approx(1 / 63 + 1 / 61)
    assert scores["b"] == pytest.approx(1 / 62)


def test_rrf_ties_keep_the_order_of_first_appearance() -> None:
    # equal scores: the vector list comes first, so its item wins the tie
    assert [i for i, _ in rrf([["a"], ["b"]], k=60)] == ["a", "b"]
    assert [i for i, _ in rrf([["b"], ["a"]], k=60)] == ["b", "a"]


def test_rrf_with_one_empty_list_keeps_the_other_order() -> None:
    assert rrf([["a", "b"], []], k=60) == [("a", 1 / 61), ("b", 1 / 62)]
    assert rrf([[], []], k=60) == []


def test_smaller_k_favors_a_single_top_rank() -> None:
    lists = [["x", "p", "q", "y"], ["r", "s", "t", "y"]]  # x: rank 1 once; y: rank 4 twice
    assert [i for i, _ in rrf(lists, k=1)][0] == "x"  # 1/2 > 2/5
    assert [i for i, _ in rrf(lists, k=60)][0] == "y"  # 2/64 > 1/61


def test_rrf_rejects_a_k_below_1() -> None:
    with pytest.raises(ValueError):
        rrf([["a"]], k=0)


# ------------------------------------------------------------------------- hybrid


def rec(cid: str) -> ChunkRecord:
    return ChunkRecord(cid, "local", "c1", "d1", "r.pdf", 0, cid, cid, ("R",), 1, None, None)


class Fixed:
    def __init__(self, ids: list[str]) -> None:
        self.ids = ids
        self.calls: list[tuple[str, int]] = []

    def search(self, owner_id, collection_id, query, k):
        self.calls.append((query, k))
        return [(rec(i), 1.0) for i in self.ids[:k]]


def test_hybrid_asks_both_for_the_candidate_pool_and_returns_top_k_fused() -> None:
    vector, keyword = Fixed(["a", "b", "c"]), Fixed(["c", "d"])
    hybrid = HybridRetriever(vector, keyword, candidates=25, rrf_k=60)
    hits = hybrid.search("local", "c1", "the question", 3)
    assert vector.calls == [("the question", 25)] and keyword.calls == [("the question", 25)]
    # c: 1/63 + 1/61; a: 1/61; b and d tie at 1/62, b appears first (vector list)
    assert [c.chunk_id for c, _ in hits] == ["c", "a", "b"]
    assert hits[0][1] == pytest.approx(1 / 63 + 1 / 61)


def test_hybrid_with_no_keyword_hits_is_the_vector_order() -> None:
    hybrid = HybridRetriever(Fixed(["a", "b"]), Fixed([]), candidates=25, rrf_k=60)
    assert [c.chunk_id for c, _ in hybrid.search("local", "c1", "q", 5)] == ["a", "b"]
