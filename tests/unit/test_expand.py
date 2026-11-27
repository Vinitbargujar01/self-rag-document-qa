"""Phase 3 step 6: neighbor expansion. Each of the final 5 chunks becomes a group with the
chunks at chunk_index ± window in the same document, in document order; no chunk twice."""

from __future__ import annotations

from app.retrieval.expand import expand_groups, flatten
from app.retrieval.naive import ChunkRecord


def rec(doc: str, i: int) -> ChunkRecord:
    t = f"{doc}{i}"
    return ChunkRecord(t, "local", "c1", doc, f"{doc}.md", i, t, t, ("S",), None, None, None)


# document a: a0..a5, document b: b0..b2
ALL = [rec("a", i) for i in range(6)] + [rec("b", i) for i in range(3)]
BY_ID = {c.chunk_id: c for c in ALL}


def ids(groups) -> list[list[str]]:
    return [[c.chunk_id for c in g] for g in groups]


def pick(*names: str) -> list[ChunkRecord]:
    return [BY_ID[n] for n in names]


def test_each_chunk_gets_its_two_neighbors_in_document_order() -> None:
    assert ids(expand_groups(pick("a2"), ALL, window=1)) == [["a1", "a2", "a3"]]


def test_document_edges_have_one_neighbor() -> None:
    assert ids(expand_groups(pick("a0", "a5"), ALL, window=1)) == [["a0", "a1"], ["a4", "a5"]]


def test_neighbors_never_come_from_another_document() -> None:
    # b2 is the last chunk of b; a3 has chunk_index 3 but is in another document
    assert ids(expand_groups(pick("b2"), ALL, window=1)) == [["b1", "b2"]]


def test_groups_keep_the_rank_order() -> None:
    assert ids(expand_groups(pick("b1", "a3"), ALL, window=1)) == [
        ["b0", "b1", "b2"],
        ["a2", "a3", "a4"],
    ]


def test_a_shared_neighbor_appears_once_in_the_stronger_group() -> None:
    # a1 and a3 share neighbor a2; the stronger (first) group keeps it
    assert ids(expand_groups(pick("a1", "a3"), ALL, window=1)) == [
        ["a0", "a1", "a2"],
        ["a3", "a4"],
    ]


def test_a_retrieved_chunk_is_never_added_as_someone_else_neighbor() -> None:
    # a2 and a3 are both retrieved; each stays in its own group
    assert ids(expand_groups(pick("a2", "a3"), ALL, window=1)) == [["a1", "a2"], ["a3", "a4"]]


def test_window_zero_changes_nothing() -> None:
    assert ids(expand_groups(pick("a2", "b0"), ALL, window=0)) == [["a2"], ["b0"]]


def test_flatten_keeps_group_order() -> None:
    groups = expand_groups(pick("b1", "a0"), ALL, window=1)
    assert [c.chunk_id for c in flatten(groups)] == ["b0", "b1", "b2", "a0", "a1"]
