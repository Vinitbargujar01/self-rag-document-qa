"""Phase 2 metrics (D-038). Deterministic except where a judge verdict is an input."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import Any, Protocol

from eval.schema import Fact


class Located(Protocol):
    file_name: str
    section_path: tuple[str, ...]
    page: int | None
    line_start: int | None
    line_end: int | None


def locator_matches(chunk: Located, fact: Fact) -> bool:
    """D-019: same file and page (PDF), same section path (DOCX/MD), overlapping lines (TXT)."""
    if chunk.file_name != fact.file:
        return False
    if fact.page is not None:
        return chunk.page == fact.page
    if fact.lines is not None:
        if chunk.line_start is None or chunk.line_end is None:
            return False
        first, last = fact.lines
        return chunk.line_start <= last and first <= chunk.line_end
    return " > ".join(chunk.section_path) == fact.section


def _first_rank(ranked: Sequence[Located], facts: Sequence[Fact]) -> int | None:
    for i, chunk in enumerate(ranked, start=1):
        if any(locator_matches(chunk, f) for f in facts):
            return i
    return None


def hit_at_k(ranked: Sequence[Located], facts: Sequence[Fact], k: int) -> bool:
    return _first_rank(ranked[:k], facts) is not None


def reciprocal_rank(ranked: Sequence[Located], facts: Sequence[Fact]) -> float:
    rank = _first_rank(ranked, facts)
    return 1.0 / rank if rank else 0.0


def all_facts_covered(ranked: Sequence[Located], facts: Sequence[Fact], k: int) -> bool:
    top = ranked[:k]
    return all(any(locator_matches(c, f) for c in top) for f in facts)


def refusal_scores(rows: Iterable[tuple[bool, bool]]) -> dict[str, int]:
    """rows: (should_refuse, not_found) per question."""
    out = {"refused_correctly": 0, "should_refuse": 0, "false_refusals": 0, "should_answer": 0}
    for should_refuse, not_found in rows:
        if should_refuse:
            out["should_refuse"] += 1
            out["refused_correctly"] += bool(not_found)
        else:
            out["should_answer"] += 1
            out["false_refusals"] += bool(not_found)
    return out


def citation_validity(citations: Sequence[Any]) -> float | None:
    """Share of citations whose chunk was shown and whose quote is in it; None if none."""
    if not citations:
        return None
    return sum(1 for c in citations if c.in_context and c.quote_found) / len(citations)


def percentile(values: Sequence[float], p: float) -> float | None:
    """Linear interpolation between closest ranks (numpy's default)."""
    if not values:
        return None
    ordered = sorted(values)
    pos = (len(ordered) - 1) * p / 100
    low, high = math.floor(pos), math.ceil(pos)
    return ordered[low] + (ordered[high] - ordered[low]) * (pos - low)


def latency_summary(values: Sequence[float | None]) -> dict[str, Any]:
    """p50/p95 over known latencies; unknown ones (None) are left out and counted."""
    known = [v for v in values if v is not None]
    return {
        "p50": percentile(known, 50),
        "p95": percentile(known, 95),
        "used": len(known),
        "left_out": len(values) - len(known),
    }


def question_passes(
    qtype: str, not_found: bool, verdict: str | None, premise_rejected: bool | None
) -> bool | None:
    """D-038 pass rule (owner-approved 2026-11-26). None means not judged yet."""
    if qtype == "unanswerable":
        return bool(not_found)
    if verdict is None:
        return None
    if qtype == "trap":
        return verdict == "correct" and premise_rejected is True
    return verdict == "correct"


def verdict_counts(rows: Iterable[dict]) -> dict[str, dict[str, int]]:
    """Judge verdicts per question type, partials and unjudged counted separately."""
    out: dict[str, dict[str, int]] = {}
    for row in rows:
        counts = out.setdefault(
            row["type"], {"correct": 0, "partial": 0, "incorrect": 0, "unjudged": 0}
        )
        counts[row["verdict"] or "unjudged"] += 1
    return out


def unanswerable_judge_conflicts(rows: Iterable[dict]) -> list[str]:
    """Unanswerable questions where not_found is true but the judge says incorrect."""
    return [
        row["id"]
        for row in rows
        if row["type"] == "unanswerable" and row["not_found"] and row["verdict"] == "incorrect"
    ]


def agreement(pairs: Sequence[tuple[str, str]]) -> tuple[float | None, int]:
    """(share of equal verdicts, sample size). Report the size: 15 cases is a rough check."""
    if not pairs:
        return None, 0
    return sum(1 for a, b in pairs if a == b) / len(pairs), len(pairs)
