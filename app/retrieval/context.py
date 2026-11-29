"""Context budget (Phase 3). A group is one retrieved chunk with its expansion neighbors;
groups arrive strongest first. The weakest groups are dropped, neighbors and all, until the
total fits the budget; a lone group still over the budget keeps only its retrieved chunk.
Then the strongest group goes first and the second strongest last (SPEC.md:59).

`count` returns BGE tokens for one chunk as it is sent (see `app.baseline.format_document`);
these are not Gemini tokens.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from app.retrieval.naive import ChunkRecord

Groups = list[list[ChunkRecord]]


def _total(groups: Sequence[Sequence[ChunkRecord]], count: Callable[[ChunkRecord], int]) -> int:
    return sum(count(c) for g in groups for c in g)


def apply_budget(
    groups: Sequence[Sequence[ChunkRecord]],
    count: Callable[[ChunkRecord], int],
    budget: int,
    primaries: Sequence[str] | None = None,
) -> Groups:
    """`primaries[i]` is the retrieved chunk id of group i."""
    kept = [list(g) for g in groups]
    while len(kept) > 1 and _total(kept, count) > budget:
        kept.pop()
    if kept and primaries and _total(kept, count) > budget:
        kept = [[c for c in kept[0] if c.chunk_id == primaries[0]]]
    return kept


def order_strong_ends(groups: Sequence[Sequence[ChunkRecord]]) -> Groups:
    """Strongest first, second strongest last, the rest in rank order between them."""
    out = [list(g) for g in groups]
    if len(out) < 3:
        return out
    return [out[0], *out[2:], out[1]]


ContextBuilder = Callable[[str, str, list[ChunkRecord]], list[ChunkRecord]]


def make_context_builder(
    *,
    neighbor_expansion: bool,
    window: int,
    context_budget: bool,
    budget_tokens: int,
    load_chunks: Callable[[str, str], Sequence[ChunkRecord]],
    count_tokens: Callable[[str], int],
) -> ContextBuilder:
    """The Phase 3 context (D-046) for the graph (D-051, wired after the pre-Phase-7
    review): the relevant chunks in rank order -> neighbors added, the budget applied, the
    strongest group first and the second strongest last. Summary sentences (overview
    answers, ids `sum:...`) get no neighbors. `load_chunks(owner_id, collection_id)`
    returns that collection's chunks, this owner's only."""
    from app.baseline import format_document  # app.baseline imports this package
    from app.retrieval.expand import expand_groups, flatten

    def build(owner_id: str, collection_id: str, relevant: list[ChunkRecord]) -> list[ChunkRecord]:
        if not relevant or not (neighbor_expansion or context_budget):
            return list(relevant)
        plain = [c for c in relevant if not c.chunk_id.startswith("sum:")]
        if neighbor_expansion and plain:
            expanded = iter(expand_groups(plain, load_chunks(owner_id, collection_id), window))
        else:
            expanded = iter([c] for c in plain)
        groups = [[c] if c.chunk_id.startswith("sum:") else next(expanded) for c in relevant]
        if context_budget:
            groups = apply_budget(
                groups,
                lambda c: count_tokens(format_document(c)),
                budget_tokens,
                [c.chunk_id for c in relevant],
            )
            groups = order_strong_ends(groups)
        return flatten(groups)

    return build
