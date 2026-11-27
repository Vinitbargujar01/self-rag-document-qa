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
