"""Phase 2 baseline: naive RAG (D-037). Retrieve top-k once, make one generator call,
check every citation in code (rule 17). No grading, verification, rewriting or fallback:
bad citations are flagged for the metrics, not removed."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, Field

from app.llm import LLMClient, Messages
from app.prompts import BASELINE_GEN_SYSTEM, BASELINE_GEN_USER, BASELINE_GEN_VERSION
from app.retrieval.naive import ChunkRecord
from app.textnorm import quote_in_text

History = list[tuple[str, str]]  # [(role, content), ...], oldest first


class Citation(BaseModel):
    chunk_id: str = Field(description="The id of a context passage the answer uses.")
    quote: str = Field(description="A short quote copied exactly from that passage.")


class BaselineAnswer(BaseModel):
    answer: str = Field(description="A direct answer first, then supporting detail.")
    citations: list[Citation] = Field(description="Every passage the answer uses.")
    not_found: bool = Field(description="True if the context does not answer the question.")


@dataclass
class ResolvedCitation:
    chunk_id: str
    quote: str
    in_context: bool  # the chunk was among the passages shown
    quote_found: bool  # the quote is in that chunk's text (normalized, D-011)
    file_name: str | None
    locator: str | None


@dataclass
class BaselineResult:
    question: str
    retrieval_query: str
    chunk_ids: list[str]
    scores: list[float]
    locators: list[str]
    answer: str
    not_found: bool
    citations: list[ResolvedCitation] = field(default_factory=list)
    cached: bool = False
    latency_ms: float | None = None  # None when answered from the cache
    input_tokens: int = 0
    output_tokens: int = 0
    prompt_version: str = BASELINE_GEN_VERSION


class Retriever(Protocol):
    def search(
        self,
        owner_id: str,
        collection_id: str,
        query: str,
        k: int,
        doc_ids: list[str] | None = None,
    ) -> list[tuple[ChunkRecord, float]]: ...


def format_locator(chunk: ChunkRecord) -> str:
    """Citation locator per format (D-019)."""
    kind = Path(chunk.file_name).suffix.lower()
    if kind == ".pdf" and chunk.page is not None:
        return f"[{chunk.file_name}, p.{chunk.page}]"
    if kind == ".txt" and chunk.line_start is not None:
        return f"[{chunk.file_name}, lines {chunk.line_start}–{chunk.line_end}]"
    return f"[{chunk.file_name}, § {' > '.join(chunk.section_path)}]"


def format_document(chunk: ChunkRecord) -> str:
    """One chunk exactly as the generator is sent it (also what the context budget counts)."""
    head = f'<document id="{chunk.chunk_id}" source="{format_locator(chunk)}">'
    return f"{head}\n{chunk.text}\n</document>"


def build_messages(question: str, history: History, chunks: list[ChunkRecord]) -> Messages:
    turns = "\n".join(f"{role}: {content}" for role, content in history) or "(none)"
    context = "\n\n".join(format_document(c) for c in chunks)
    human = BASELINE_GEN_USER.format(history=turns, question=question, context=context)
    return [("system", BASELINE_GEN_SYSTEM), ("human", human)]


def answer_from_hits(
    question: str, history: History, hits: list[tuple[ChunkRecord, float]], llm: LLMClient
) -> BaselineResult:
    chunks = [c for c, _ in hits]
    parsed, info = llm.structured(
        "generator",
        BaselineAnswer,
        build_messages(question, history, chunks),
        BASELINE_GEN_VERSION,
        label="baseline answer",
    )
    shown = {c.chunk_id: c for c in chunks}
    citations = []
    for cite in parsed.citations:
        chunk = shown.get(cite.chunk_id)
        citations.append(
            ResolvedCitation(
                chunk_id=cite.chunk_id,
                quote=cite.quote,
                in_context=chunk is not None,
                quote_found=chunk is not None and quote_in_text(cite.quote, chunk.text),
                file_name=chunk.file_name if chunk else None,
                locator=format_locator(chunk) if chunk else None,
            )
        )
    return BaselineResult(
        question=question,
        retrieval_query=question,
        chunk_ids=[c.chunk_id for c in chunks],
        scores=[s for _, s in hits],
        locators=[format_locator(c) for c in chunks],
        answer=parsed.answer,
        not_found=parsed.not_found,
        citations=citations,
        cached=info.cached,
        latency_ms=None if info.cached else info.duration_ms,
        input_tokens=info.input_tokens,
        output_tokens=info.output_tokens,
    )


def answer_question(
    question: str,
    history: History,
    retriever: Retriever,
    llm: LLMClient,
    owner_id: str,
    collection_id: str,
    k: int | None = None,
) -> BaselineResult:
    """Retrieve with the question alone (rule 1); history only goes into the prompt."""
    k = llm.settings.baseline_top_k if k is None else k
    hits = retriever.search(owner_id, collection_id, question, k)
    return answer_from_hits(question, history, hits, llm)
