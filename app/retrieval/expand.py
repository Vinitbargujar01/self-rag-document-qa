"""Neighbor expansion (Phase 3): each retrieved chunk becomes a group with the chunks at
chunk_index ± window in the same document, in document order.

Rules: a retrieved chunk is never added as another chunk's neighbor; a neighbor shared by
two groups goes to the stronger (earlier) group only; groups keep the rank order. Hit@5 and
MRR are read before expansion, so only the context changes.
"""

from __future__ import annotations

from collections.abc import Sequence

from app.retrieval.naive import ChunkRecord


def expand_groups(
    ranked: Sequence[ChunkRecord], chunks: Sequence[ChunkRecord], window: int
) -> list[list[ChunkRecord]]:
    by_position = {(c.document_id, c.chunk_index): c for c in chunks}
    used = {c.chunk_id for c in ranked}
    groups = []
    for primary in ranked:
        group = [primary]
        for offset in range(-window, window + 1):
            if offset == 0:
                continue
            n = by_position.get((primary.document_id, primary.chunk_index + offset))
            if n is not None and n.chunk_id not in used:
                used.add(n.chunk_id)
                group.append(n)
        groups.append(sorted(group, key=lambda c: c.chunk_index))
    return groups


def flatten(groups: Sequence[Sequence[ChunkRecord]]) -> list[ChunkRecord]:
    return [c for g in groups for c in g]
