"""Pre-Phase-7 review finding 2: neighbor expansion and the context budget (D-046, D-051)
run in the app's graph, on the relevant chunks, before generation."""

from __future__ import annotations

from app.retrieval.context import make_context_builder
from app.retrieval.naive import ChunkRecord


def rec(i: int, doc: str = "d1", text: str = "w", owner: str = "u1") -> ChunkRecord:
    return ChunkRecord(f"{doc}-{i}", owner, "c1", doc, f"{doc}.txt", i, f"{text} {i}",
                       f"{text} {i}", ("S",), None, i, i)  # fmt: skip


CHUNKS = [rec(i) for i in range(5)] + [rec(i, "d2") for i in range(3)]


def loader(seen=None):
    def load(owner_id, collection_id):
        if seen is not None:
            seen.append((owner_id, collection_id))
        return [c for c in CHUNKS if c.owner_id == owner_id]

    return load


def build(expansion=True, budget=True, tokens=3000, seen=None):
    return make_context_builder(
        neighbor_expansion=expansion, window=1, context_budget=budget, budget_tokens=tokens,
        load_chunks=loader(seen), count_tokens=lambda text: 10,
    )  # fmt: skip


def ids(records):
    return [r.chunk_id for r in records]


def test_neighbors_are_added_in_document_order() -> None:
    seen = []
    out = build(budget=False, seen=seen)("u1", "c1", [CHUNKS[2]])
    assert ids(out) == ["d1-1", "d1-2", "d1-3"] and seen == [("u1", "c1")]


def test_strongest_first_and_second_strongest_last() -> None:
    relevant = [CHUNKS[0], CHUNKS[5 + 1], CHUNKS[4]]  # ranks 1, 2, 3
    out = build(expansion=False)("u1", "c1", relevant)
    assert ids(out) == ["d1-0", "d1-4", "d2-1"]


def test_the_budget_drops_the_weakest_groups() -> None:
    out = build(tokens=35)("u1", "c1", [CHUNKS[1], CHUNKS[5 + 1]])  # 3 + 3 chunks x 10
    assert ids(out) == ["d1-0", "d1-1", "d1-2"]


def test_summary_sentences_pass_through_unchanged() -> None:
    summary = ChunkRecord("sum:d1:0", "u1", "c1", "d1", "d1.txt", 0, "s", "s", (), None,
                          None, None)  # fmt: skip
    out = build()("u1", "c1", [summary, CHUNKS[2]])
    assert ids(out)[0] == "sum:d1:0" and "d1-0" not in ids(out)  # no neighbors for it
    assert set(ids(out)) == {"sum:d1:0", "d1-1", "d1-2", "d1-3"}


def test_both_off_returns_the_relevant_chunks_as_they_are() -> None:
    relevant = [CHUNKS[3], CHUNKS[0]]
    assert build(expansion=False, budget=False)("u1", "c1", relevant) == relevant
