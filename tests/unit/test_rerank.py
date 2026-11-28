"""Phase 3 step 5: the reranker (a fake scorer here; the real cross-encoder is never loaded
in the offline suite)."""

from __future__ import annotations

from app.retrieval.naive import ChunkRecord
from app.retrieval.rerank import RerankingRetriever, chunks_over_limit, median_question


def rec(cid: str, text: str | None = None) -> ChunkRecord:
    t = text or f"text of {cid}"
    return ChunkRecord(cid, "local", "c1", "d1", "r.pdf", 0, t, t, ("R",), 1, None, None)


class Fixed:
    def __init__(self, ids: list[str]) -> None:
        self.ids = ids
        self.calls: list[tuple[str, int]] = []

    def search(self, owner_id, collection_id, query, k, doc_ids=None):
        self.calls.append((query, k))
        return [(rec(i), 1.0) for i in self.ids[:k]]


class FakeScorer:
    """Scores each (question, text) pair from a table keyed by chunk text."""

    def __init__(self, scores: dict[str, float]) -> None:
        self.scores = scores
        self.pairs: list[tuple[str, str]] = []

    def predict(self, pairs):
        self.pairs.extend(pairs)
        return [self.scores[text] for _, text in pairs]


SCORES = {"text of a": 0.1, "text of b": 0.9, "text of c": 0.5, "text of d": 0.7}


def test_reranker_orders_the_pool_by_score() -> None:
    retriever = RerankingRetriever(Fixed(["a", "b", "c", "d"]), FakeScorer(SCORES), 25)
    hits = retriever.search("local", "c1", "the question", 10)
    assert [c.chunk_id for c, _ in hits] == ["b", "d", "c", "a"]
    assert [s for _, s in hits] == [0.9, 0.7, 0.5, 0.1]


def test_base_retriever_is_asked_for_the_candidate_pool() -> None:
    base = Fixed(["a", "b"])
    RerankingRetriever(base, FakeScorer(SCORES), 25).search("local", "c1", "q?", 10)
    assert base.calls == [("q?", 25)]


def test_reranker_returns_at_most_k() -> None:
    retriever = RerankingRetriever(Fixed(["a", "b", "c", "d"]), FakeScorer(SCORES), 25)
    assert [c.chunk_id for c, _ in retriever.search("local", "c1", "q", 2)] == ["b", "d"]


def test_ties_keep_the_base_order() -> None:
    scorer = FakeScorer({"text of a": 0.5, "text of b": 0.5, "text of c": 0.9})
    retriever = RerankingRetriever(Fixed(["a", "b", "c"]), scorer, 25)
    assert [c.chunk_id for c, _ in retriever.search("local", "c1", "q", 10)] == ["c", "a", "b"]


def test_scorer_reads_the_question_with_each_chunk_text() -> None:
    scorer = FakeScorer(SCORES)
    RerankingRetriever(Fixed(["a", "c"]), scorer, 25).search("local", "c1", "Why?", 10)
    assert scorer.pairs == [("Why?", "text of a"), ("Why?", "text of c")]


def test_empty_pool_scores_nothing() -> None:
    scorer = FakeScorer(SCORES)
    assert RerankingRetriever(Fixed([]), scorer, 25).search("local", "c1", "q", 10) == []
    assert scorer.pairs == []


# ------------------------------------------------------- 512-token truncation (D-003)


def test_median_question_is_the_middle_one_by_length() -> None:
    assert median_question(["a", "abcde", "abc"]) == "abc"
    assert median_question(["aa", "a", "aaaa", "aaa"]) == "aa"  # even count: the lower one


def test_chunks_over_limit_counts_pairs_longer_than_the_window() -> None:
    chunks = [rec("x", "w " * 10), rec("y", "w " * 600), rec("z", "w " * 509)]

    def count_pair(question: str, text: str) -> int:  # 3 special tokens, like [CLS] q [SEP] t [SEP]
        return len(question.split()) + len(text.split()) + 3

    over = chunks_over_limit("one two", chunks, count_pair, limit=512)
    assert over == ["y", "z"]  # 2 + 509 + 3 = 514 > 512


# ------------------------------------------- tuning variant 1: score embed_text (owner)


def rec2(cid: str, text: str, embed_text: str) -> ChunkRecord:
    return ChunkRecord(
        cid, "local", "c1", "d1", "r.pdf", 0, text, embed_text, ("R",), 1, None, None
    )


class FixedRecords:
    def __init__(self, records: list[ChunkRecord]) -> None:
        self.records = records

    def search(self, owner_id, collection_id, query, k, doc_ids=None):
        return [(r, 1.0) for r in self.records[:k]]


def test_scorer_can_read_embed_text_instead_of_the_body() -> None:
    records = [rec2("a", "body a", "Title > A\nbody a"), rec2("b", "body b", "Title > B\nbody b")]
    scorer = FakeScorer({"Title > A\nbody a": 0.2, "Title > B\nbody b": 0.8})
    retriever = RerankingRetriever(FixedRecords(records), scorer, 25, text_field="embed_text")
    hits = retriever.search("local", "c1", "q", 10)
    assert scorer.pairs == [("q", "Title > A\nbody a"), ("q", "Title > B\nbody b")]
    assert [c.chunk_id for c, _ in hits] == ["b", "a"]


def test_body_text_stays_the_default() -> None:
    assert RerankingRetriever(Fixed([]), FakeScorer({}), 25).text_field == "text"


def test_chunks_over_limit_counts_the_text_the_reranker_reads() -> None:
    chunks = [rec2("x", "w", "w " * 600)]
    count = lambda q, t: len(t.split())  # noqa: E731
    assert chunks_over_limit("q", chunks, count, limit=512) == []
    assert chunks_over_limit("q", chunks, count, limit=512, text_field="embed_text") == ["x"]
