"""Phase 3 step 7: the context budget. Tokens are BGE tokens counted on the exact block the
generator is sent (`format_document`), not Gemini tokens. The weakest groups (a retrieved
chunk with its expansion neighbors) are dropped until the total fits; then the strongest
group goes first and the second strongest last (SPEC.md:59)."""

from __future__ import annotations

from app.baseline import build_messages, format_document
from app.config import Settings
from app.retrieval.context import apply_budget, order_strong_ends
from app.retrieval.naive import ChunkRecord
from eval.retrieval_eval import config_settings, context_builder


def rec(doc: str, i: int, words: int = 1) -> ChunkRecord:
    text = " ".join([f"{doc}{i}"] * words)
    cid = f"{doc}{i}"
    return ChunkRecord(
        cid, "local", "c1", doc, f"{doc}.md", i, text, text, ("S",), None, None, None
    )


def words(text: str) -> int:
    return len(text.split())


def ids(groups) -> list[list[str]]:
    return [[c.chunk_id for c in g] for g in groups]


# ------------------------------------------------------------- the text that is sent


def test_format_document_is_the_block_the_generator_is_sent() -> None:
    chunks = [rec("a", 0, 3), rec("b", 1, 2)]
    human = build_messages("Why?", [], chunks)[1][1]
    assert "\n\n".join(format_document(c) for c in chunks) in human
    assert format_document(chunks[0]) == (
        '<document id="a0" source="[a.md, § S]">\na0 a0 a0\n</document>'
    )


# ------------------------------------------------------------------------- budget


G = [[rec("a", 0, 10)], [rec("b", 0, 10)], [rec("c", 0, 10)], [rec("d", 0, 10)]]


def test_everything_fits_so_nothing_is_dropped() -> None:
    assert ids(apply_budget(G, lambda c: 10, budget=40)) == [["a0"], ["b0"], ["c0"], ["d0"]]


def test_the_weakest_groups_are_dropped_first() -> None:
    assert ids(apply_budget(G, lambda c: 10, budget=25)) == [["a0"], ["b0"]]


def test_a_group_is_dropped_with_its_neighbors() -> None:
    groups = [[rec("a", 0), rec("a", 1)], [rec("b", 0), rec("b", 1), rec("b", 2)]]
    assert ids(apply_budget(groups, lambda c: 10, budget=40)) == [["a0", "a1"]]


def test_a_lone_group_over_budget_keeps_only_its_retrieved_chunk() -> None:
    groups = [[rec("a", 0), rec("a", 1), rec("a", 2)]]
    assert ids(apply_budget(groups, lambda c: 10, budget=15, primaries=["a1"])) == [["a1"]]


def test_strongest_first_second_strongest_last() -> None:
    assert ids(order_strong_ends(G)) == [["a0"], ["c0"], ["d0"], ["b0"]]
    assert ids(order_strong_ends(G[:2])) == [["a0"], ["b0"]]
    assert ids(order_strong_ends(G[:1])) == [["a0"]]


# ------------------------------------------------------------- the context builder


ALL = [rec("a", i, 100) for i in range(5)]


def test_budget_config_counts_the_sent_block_and_fits() -> None:
    seen: list[str] = []

    def count(text: str) -> int:
        seen.append(text)
        return words(text)

    s = config_settings(Settings(), "hybrid_expand_budget").model_copy(
        update={"context_budget_tokens": 350}
    )
    final = [ALL[1], ALL[3]]  # groups [a0 a1 a2] and [a3 a4], about 100 tokens a chunk
    context = context_builder(s, ALL, count)(final)
    assert seen and all(t.startswith("<document") for t in seen)
    assert [c.chunk_id for c in context] == ["a0", "a1", "a2"]  # the weaker group dropped
    assert sum(count(format_document(c)) for c in context) <= 350


def test_expansion_without_budget_is_unchanged() -> None:
    s = config_settings(Settings(), "hybrid_expand")
    context = context_builder(s, ALL, words)([ALL[1], ALL[3]])
    assert [c.chunk_id for c in context] == ["a0", "a1", "a2", "a3", "a4"]


def test_budget_configs_and_defaults() -> None:
    assert Settings().context_budget is True  # the Phase 3 winner (D-046)
    s = config_settings(Settings(), "hybrid_expand_budget")
    assert (s.retrieval_mode, s.reranker, s.neighbor_expansion, s.context_budget) == (
        "hybrid",
        "none",
        True,
        True,
    )
    assert s.context_budget_tokens == 3000
    assert config_settings(Settings(), "hybrid_expand").context_budget is False
