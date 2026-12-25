"""Per-document summary, map-reduce, where every sentence keeps its source locators.

Each chunk becomes a passage with a tag (S1, S2, ...) that maps to its locator: page for
PDF, section for DOCX/MD, line range for TXT (D-019). The model must return tags for each
sentence; code drops tags it was not shown and drops sentences left with no valid tag, so a
summary sentence can never cite a page the model didn't see.
Calls: one per batch (at most `max_summary_map_calls`), plus one reduce if there are
several batches. A short document is summarized in a single call.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from pydantic import BaseModel, Field

from app import prompts
from app.ingestion.chunk import Chunk
from app.llm import LLMClient
from app.textnorm import escape_document_tags

CHARS_PER_TOKEN = 4
DEFAULT_BATCH_TOKENS = 6000


class SummarySentence(BaseModel):
    text: str = Field(description="One short factual sentence taken from the passages.")
    sources: list[str] = Field(
        description="Tags of the passages this sentence comes from, such as S2. "
        "Only tags shown in the input."
    )


class SummaryOutput(BaseModel):
    sentences: list[SummarySentence] = Field(description="The summary sentences, in order.")


@dataclass
class SummaryResult:
    sentences: list[tuple[str, list[dict]]]  # (sentence, locators)
    llm_calls: int  # requests actually sent (cache hits excluded)
    llm_steps: int  # map + reduce steps, cached or not


def locator(chunk: Chunk, kind: str) -> dict:
    if kind == "pdf" and chunk.page is not None:
        return {"page": chunk.page}
    if kind == "txt" and chunk.line_start is not None:
        return {"lines": [chunk.line_start, chunk.line_end]}
    return {"section": chunk.section}


def locator_label(loc: dict) -> str:
    if "page" in loc:
        return f"p.{loc['page']}"
    if "lines" in loc:
        a, b = loc["lines"]
        return f"lines {a}-{b}" if a != b else f"line {a}"
    return f"§ {loc['section']}" if loc.get("section") else "§ (document)"


def plan_batches(chunks: Sequence[Chunk], max_calls: int, batch_tokens: int) -> list[list[int]]:
    """Split chunk indexes into contiguous batches; never more than max_calls batches."""
    total = sum(len(c.text) for c in chunks) / CHARS_PER_TOKEN
    size = max(batch_tokens, math.ceil(total / max(max_calls, 1)))
    batches: list[list[int]] = [[]]
    used = 0.0
    for i, c in enumerate(chunks):
        t = len(c.text) / CHARS_PER_TOKEN
        if batches[-1] and used + t > size and len(batches) < max_calls:
            batches.append([])
            used = 0.0
        batches[-1].append(i)
        used += t
    return [b for b in batches if b]


def _clean(output: SummaryOutput, allowed: set[str]) -> list[tuple[str, list[str]]]:
    kept = []
    for s in output.sentences:
        tags = [t.strip().strip("[]").upper() for t in s.sources]
        tags = list(dict.fromkeys(t for t in tags if t in allowed))
        if s.text.strip() and tags:
            kept.append((s.text.strip(), tags))
    return kept


def summarize_document(
    llm: LLMClient,
    title: str,
    kind: str,
    chunks: Sequence[Chunk],
    max_calls: int,
    batch_tokens: int = DEFAULT_BATCH_TOKENS,
) -> SummaryResult:
    if not chunks:
        return SummaryResult([], 0, 0)
    tags = {f"S{i + 1}": locator(c, kind) for i, c in enumerate(chunks)}
    title = escape_document_tags(" ".join(title.split()))
    steps = sent = 0
    partial: list[tuple[str, list[str]]] = []
    for batch in plan_batches(chunks, max_calls, batch_tokens):
        passages = "\n\n".join(
            f"[S{i + 1}] ({locator_label(tags[f'S{i + 1}'])})\n{chunks[i].text}" for i in batch
        )
        passages = escape_document_tags(passages)
        shown = {f"S{i + 1}" for i in batch}
        out, info = llm.structured(
            "summarizer",
            SummaryOutput,
            [
                ("system", prompts.SUMMARY_MAP_SYSTEM),
                ("human", prompts.SUMMARY_MAP_USER.format(title=title, passages=passages)),
            ],
            prompts.SUMMARY_MAP_VERSION,
            label="summary map",
            keep=lambda o, shown=shown: bool(_clean(o, shown)),
        )
        steps += 1
        sent += info.attempts  # this call's own requests; a cached answer is 0 (D-079)
        partial.extend(_clean(out, shown))
    final = partial
    if steps > 1 and partial:
        listing = "\n".join(f"- {text} [{', '.join(t)}]" for text, t in partial)
        used = {t for _, ts in partial for t in ts}
        out, info = llm.structured(
            "summarizer",
            SummaryOutput,
            [
                ("system", prompts.SUMMARY_REDUCE_SYSTEM),
                (
                    "human",
                    prompts.SUMMARY_REDUCE_USER.format(
                        title=title, sentences=escape_document_tags(listing)
                    ),
                ),
            ],
            prompts.SUMMARY_REDUCE_VERSION,
            label="summary reduce",
            keep=lambda o: bool(_clean(o, used)),
        )
        steps += 1
        sent += info.attempts
        final = _clean(out, used)
    sentences = []
    for text, ts in final:
        locs: list[dict] = []
        for t in ts:
            if tags[t] not in locs:
                locs.append(tags[t])
        sentences.append((text, locs))
    return SummaryResult(sentences, sent, steps)
