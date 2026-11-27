"""Graph nodes: one small function each, state in, partial update out (SPEC.md:63).

Dependencies (the LLM client, the retriever, the document list) are passed as keyword
arguments and bound once in app/graph/build.py, so tests pass fakes.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field

from app.baseline import Retriever, format_locator
from app.graph.state import GraphState, TraceEntry
from app.llm import CallInfo, LLMClient, Messages
from app.prompts import (
    ANALYZE_SYSTEM,
    ANALYZE_USER,
    ANALYZE_VERSION,
    GENERATE_SYSTEM,
    GENERATE_USER,
    GENERATE_VERSION,
    ISREL_BATCH_SYSTEM,
    ISREL_BATCH_USER,
    ISREL_BATCH_VERSION,
    ISREL_CHUNK_SYSTEM,
    ISREL_CHUNK_USER,
    ISREL_CHUNK_VERSION,
    ISSUP_SYSTEM,
    ISSUP_USER,
    ISSUP_VERSION,
    ISUSE_SYSTEM,
    ISUSE_USER,
    ISUSE_VERSION,
    REVISE_SYSTEM,
    REVISE_USER,
    REVISE_VERSION,
)
from app.retrieval.naive import ChunkRecord
from app.textnorm import quote_in_text

ListDocuments = Callable[[str, str], list[dict]]  # (owner_id, collection_id) -> rows
GradingMode = Literal["batched", "per_chunk"]


class AnalyzeDecision(BaseModel):
    intent: Literal["chat", "lookup", "overview", "comparison"] = Field(
        description="One of chat, lookup, overview or comparison, chosen by the rules in the "
        "instructions."
    )
    reason: str = Field(description="One short sentence explaining the choice.")


def _entry(
    node: str, decision: str, reason: str, start: float, info: CallInfo | None = None
) -> TraceEntry:
    return _entry_calls(node, decision, reason, start, [info] if info else [])


def _entry_calls(
    node: str, decision: str, reason: str, start: float, infos: Sequence[CallInfo]
) -> TraceEntry:
    """One trace entry for a node that made any number of LLM calls (0 for none)."""
    return TraceEntry(
        node=node,
        decision=decision,
        reason=reason,
        duration_ms=round((time.perf_counter() - start) * 1000, 1),
        tokens=sum(i.input_tokens + i.output_tokens for i in infos),
        cost=sum(i.shadow_cost_usd for i in infos),
        cached=bool(infos) and all(i.cached for i in infos),
        waited_s=round(sum(w.seconds for i in infos for w in i.waits), 3),
    )


# ---------------------------------------------------------------------- analyze_query


def analyze_messages(question: str) -> Messages:
    return [("system", ANALYZE_SYSTEM), ("human", ANALYZE_USER.format(question=question))]


def analyze_query(state: GraphState, *, llm: LLMClient) -> dict:
    """The intent of the user's question (never of the search query: rule 1)."""
    start = time.perf_counter()
    decision, info = llm.structured(
        "analyze",
        AnalyzeDecision,
        analyze_messages(state["question"]),
        ANALYZE_VERSION,
        label="analyze_query",
    )
    return {
        "intent": decision.intent,
        "llm_calls": state.get("llm_calls", 0) + 1,
        "trace": [_entry("analyze_query", decision.intent, decision.reason, start, info)],
    }


# ------------------------------------------------------------------------ chat_answer

SOURCE_NOTE = "(Source: the collection's document list in the app database.)"


def chat_answer(state: GraphState, *, list_documents: ListDocuments) -> dict:
    """Greetings and questions about the app or the collection, answered from the database,
    never from model knowledge (SPEC.md:30; D-007: the answer names its source)."""
    start = time.perf_counter()
    docs = list_documents(state["owner_id"], state["collection_id"])
    selected = state.get("doc_ids")
    if selected is not None:
        docs = [d for d in docs if d["id"] in selected]
    if docs:
        names = ", ".join(f"{d['file_name']} ({d['status']})" for d in docs)
        count = f"{len(docs)} document{'s' if len(docs) != 1 else ''}"
        answer = (
            f"This collection has {count}: {names}. Ask a question about their content and "
            f"I will answer from them with citations. {SOURCE_NOTE}"
        )
    else:
        answer = (
            "This collection has no documents yet. Upload a file to ask questions about it. "
            f"{SOURCE_NOTE}"
        )
    return {
        "answer": answer,
        "citations": [],
        "trace": [_entry("chat_answer", "answered", f"{len(docs)} documents listed", start)],
    }


# --------------------------------------------------------------------------- retrieve

OWN_PATH_LATER: dict[str, str] = {
    "overview": "overview: its own path (stored summaries) comes in stage 4.8; lookup search used",
    "comparison": "comparison: its own path (one sub-question per document) comes in stage "
    "4.8; lookup search used",
}


def retrieve(state: GraphState, *, retriever: Retriever, k: int) -> dict:
    """Search with retrieval_query, which starts as the user's question (rule 1)."""
    start = time.perf_counter()
    hits = retriever.search(state["owner_id"], state["collection_id"], state["retrieval_query"], k)
    intent = state.get("intent") or "lookup"
    reason = OWN_PATH_LATER.get(intent, "hybrid search with retrieval_query")
    return {
        "docs": [c for c, _ in hits],
        "rerank_scores": [s for _, s in hits],
        "trace": [_entry("retrieve", f"{len(hits)} chunks", reason, start)],
    }


# ------------------------------------------------------------------ is_relevant (IsREL)


class ChunkRelevance(BaseModel):
    """One decision per chunk (SPEC.md:32), used by per_chunk grading."""

    is_relevant: bool = Field(
        description="Whether the passage is relevant to the question, by the rules in the "
        "instructions."
    )


class TagDecision(BaseModel):
    tag: str = Field(description="The passage's tag, copied as shown, for example C1.")
    is_relevant: bool = Field(
        description="Whether that passage is relevant to the question, by the rules in the "
        "instructions."
    )


class BatchRelevance(BaseModel):
    """All decisions in one call (D-001 batched mode)."""

    decisions: list[TagDecision] = Field(description="One decision for every passage shown.")


_TAG_TEXT = re.compile(r"<(/?)document", re.IGNORECASE)


def document_block(tag: str, chunk: ChunkRecord) -> str:
    """A chunk wrapped in <document> tags. Tag-like text inside the chunk is escaped, so a
    document can never close its own tag early or open a fake one (rule 19)."""
    body = _TAG_TEXT.sub(r"&lt;\1document", chunk.text)
    source = format_locator(chunk).replace('"', "&quot;")
    return f'<document tag="{tag}" source="{source}">\n{body}\n</document>'


def _tags(n: int) -> list[str]:
    return [f"C{i}" for i in range(1, n + 1)]


def isrel_batch_messages(question: str, chunks: Sequence[ChunkRecord]) -> Messages:
    passages = "\n\n".join(
        document_block(t, c) for t, c in zip(_tags(len(chunks)), chunks, strict=True)
    )
    human = ISREL_BATCH_USER.format(question=question, passages=passages)
    return [("system", ISREL_BATCH_SYSTEM), ("human", human)]


def isrel_chunk_messages(question: str, chunk: ChunkRecord) -> Messages:
    human = ISREL_CHUNK_USER.format(question=question, passage=document_block("C1", chunk))
    return [("system", ISREL_CHUNK_SYSTEM), ("human", human)]


@dataclass
class BatchGrade:
    flags: list[bool]  # per chunk, in the order the chunks were shown
    info: CallInfo
    missing: list[str] = field(default_factory=list)  # tags with no decision: relevant
    unknown: list[str] = field(default_factory=list)  # tags that were never shown
    duplicate: list[str] = field(default_factory=list)  # tags decided more than once

    @property
    def parse_ok(self) -> bool:
        """D-052: any missing, unknown or duplicate tag counts as a parse failure."""
        return not (self.missing or self.unknown or self.duplicate)


def grade_batched(question: str, chunks: Sequence[ChunkRecord], llm: LLMClient) -> BatchGrade:
    """One call for all chunks. A chunk left out is relevant (loose, rule 15; D-052); a tag
    decided twice is relevant if any of its decisions says so."""
    out, info = llm.structured(
        "isrel",
        BatchRelevance,
        isrel_batch_messages(question, chunks),
        ISREL_BATCH_VERSION,
        label="is_relevant batched",
    )
    return batch_grade(out, len(chunks), info)


def batch_grade(out: BatchRelevance, n: int, info: CallInfo) -> BatchGrade:
    """Maps a batched answer for n chunks back to their order (also used on cached answers
    by the 4.3 dry run)."""
    tags = _tags(n)
    seen: dict[str, list[bool]] = {}
    unknown: list[str] = []
    for d in out.decisions:
        tag = d.tag.strip()
        if tag in tags:
            seen.setdefault(tag, []).append(d.is_relevant)
        elif tag not in unknown:
            unknown.append(tag)
    return BatchGrade(
        flags=[any(seen.get(t, [True])) for t in tags],
        info=info,
        missing=[t for t in tags if t not in seen],
        unknown=unknown,
        duplicate=[t for t in tags if len(seen.get(t, [])) > 1],
    )


def grade_chunk(question: str, chunk: ChunkRecord, llm: LLMClient) -> tuple[bool, CallInfo]:
    out, info = llm.structured(
        "isrel",
        ChunkRelevance,
        isrel_chunk_messages(question, chunk),
        ISREL_CHUNK_VERSION,
        label="is_relevant per_chunk",
    )
    return out.is_relevant, info


def grade_per_chunk(
    question: str, chunks: Sequence[ChunkRecord], llm: LLMClient, workers: int
) -> list[tuple[bool, CallInfo]]:
    """One call per chunk, `workers` at a time (rule 12); results keep the chunks' order."""
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        return list(pool.map(lambda c: grade_chunk(question, c, llm), chunks))


def is_relevant(state: GraphState, *, llm: LLMClient, mode: GradingMode, workers: int) -> dict:
    """Keeps the chunks relevant to the user's question (never the search query: the answer
    is for the question). Routing on zero relevant chunks comes in stage 4.7."""
    start = time.perf_counter()
    docs = list(state.get("docs") or [])
    calls = state.get("llm_calls", 0)
    if not docs:
        entry = _entry_calls("is_relevant", "0 of 0 relevant", "no chunks to grade", start, [])
        return {"relevant_docs": [], "llm_calls": calls, "trace": [entry]}
    question = state["question"]
    if mode == "batched":
        grade = grade_batched(question, docs, llm)
        flags, infos = grade.flags, [grade.info]
        reason = "batched, one call"
        if grade.missing:
            reason += f"; missing {', '.join(grade.missing)} (counted relevant)"
        if grade.unknown or grade.duplicate:
            reason += f"; unknown {grade.unknown}, duplicate {grade.duplicate}"
        if not grade.parse_ok:
            reason += "; parse failure"
    elif mode == "per_chunk":
        results = grade_per_chunk(question, docs, llm, workers)
        flags, infos = [r for r, _ in results], [i for _, i in results]
        reason = f"per chunk, {len(docs)} calls, {workers} at a time"
    else:
        raise ValueError(f"unknown grading mode {mode!r}")
    relevant = [c for c, keep in zip(docs, flags, strict=True) if keep]
    decision = f"{len(relevant)} of {len(docs)} relevant"
    return {
        "relevant_docs": relevant,
        "llm_calls": calls + len(infos),
        "trace": [_entry_calls("is_relevant", decision, reason, start, infos)],
    }


# ------------------------------------------------------------ generate_from_context


class Source(BaseModel):
    tag: str = Field(description="The tag of a passage the statement uses, copied as shown.")
    quote: str = Field(
        description="Words copied exactly from that passage that support the statement."
    )


class Statement(BaseModel):
    text: str = Field(description="One short statement of the answer.")
    sources: list[Source] = Field(description="Every passage the statement uses, with a quote.")


class GeneratedAnswer(BaseModel):
    statements: list[Statement] = Field(
        description="The answer: the direct answer first, then supporting detail."
    )
    not_covered: list[str] = Field(
        description="Each part of the question the passages do not answer; empty if none."
    )


@dataclass
class ResolvedSource:
    tag: str  # as the model wrote it
    chunk_id: str | None  # None: the tag was never shown (4.4's code check fails it)
    quote: str
    locator: str | None  # D-019, built in code


@dataclass
class DraftStatement:
    """A generated statement with its sources mapped back to chunks. Unverified until the
    IsSUP code check and LLM check (4.4)."""

    text: str
    sources: list[ResolvedSource]


def generate_messages(question: str, chunks: Sequence[ChunkRecord]) -> Messages:
    passages = "\n\n".join(
        document_block(t, c) for t, c in zip(_tags(len(chunks)), chunks, strict=True)
    )
    human = GENERATE_USER.format(question=question, passages=passages)
    return [("system", GENERATE_SYSTEM), ("human", human)]


def resolve_statements(
    out: GeneratedAnswer, chunks: Sequence[ChunkRecord]
) -> tuple[list[DraftStatement], list[str]]:
    """Tags back to chunk ids and locators. An unknown tag stays as a source without a chunk
    (never dropped here); returns the statements and the unknown tags in first-seen order."""
    by_tag = dict(zip(_tags(len(chunks)), chunks, strict=True))
    unknown: list[str] = []
    statements = []
    for s in out.statements:
        sources = []
        for src in s.sources:
            tag = src.tag.strip()
            chunk = by_tag.get(tag)
            if chunk is None and tag not in unknown:
                unknown.append(tag)
            sources.append(
                ResolvedSource(
                    tag=tag,
                    chunk_id=chunk.chunk_id if chunk else None,
                    quote=src.quote,
                    locator=format_locator(chunk) if chunk else None,
                )
            )
        statements.append(DraftStatement(s.text, sources))
    return statements, unknown


def render_answer(statements: Sequence[DraftStatement], not_covered: Sequence[str]) -> str | None:
    """SPEC.md:59, built in code: statements in order (the direct answer first), each followed
    by its locators, then what the documents do not cover. None when there is nothing."""
    lines = []
    for s in statements:
        locators = list(dict.fromkeys(src.locator for src in s.sources if src.locator))
        lines.append(" ".join([s.text, *locators]))
    if not_covered:
        lines.append(f"The documents do not cover: {'; '.join(not_covered)}.")
    return "\n".join(lines) or None


def generate_from_context(state: GraphState, *, llm: LLMClient) -> dict:
    """Answers the user's question (never the search query) from the relevant chunks only.
    With no relevant chunk there is no call; routing that case is stage 4.7."""
    start = time.perf_counter()
    relevant = list(state.get("relevant_docs") or [])
    calls = state.get("llm_calls", 0)
    if not relevant:
        entry = _entry_calls(
            "generate_from_context",
            "skipped",
            "no relevant chunks, no call; routing to a rewrite comes in stage 4.7",
            start,
            [],
        )
        return {
            "statements": [],
            "not_covered": [],
            "answer": None,
            "llm_calls": calls,
            "trace": [entry],
        }
    out, info = llm.structured(
        "generator",
        GeneratedAnswer,
        generate_messages(state["question"], relevant),
        GENERATE_VERSION,
        label="generate_from_context",
    )
    statements, unknown = resolve_statements(out, relevant)
    reason = f"from {len(relevant)} relevant chunks; unverified until IsSUP (4.4)"
    if unknown:
        reason += f"; unknown tags {unknown}"
    no_source = [str(i) for i, s in enumerate(statements, 1)
                 if not any(src.chunk_id for src in s.sources)]  # fmt: skip
    if no_source:
        reason += f"; no valid source: statement {', '.join(no_source)}"
    return {
        "statements": statements,
        "not_covered": list(out.not_covered),
        "answer": render_answer(statements, out.not_covered),
        "llm_calls": calls + 1,
        "trace": [
            _entry("generate_from_context", f"{len(statements)} statements", reason, start, info)
        ],
    }


# --------------------------------------------------------------------- is_sup (IsSUP)


def code_check(
    statements: Sequence[DraftStatement], chunks: Sequence[ChunkRecord]
) -> list[DraftStatement | None]:
    """Rule 17 (D-011), before any LLM call: per statement, a copy keeping only its valid
    sources (the chunk was shown and the quote is in that chunk's text), or None when no
    source is valid. The input statements are never changed."""
    by_id = {c.chunk_id: c for c in chunks}
    out: list[DraftStatement | None] = []
    for s in statements:
        valid = [
            src
            for src in s.sources
            if src.chunk_id in by_id and quote_in_text(src.quote, by_id[src.chunk_id].text)
        ]
        out.append(DraftStatement(s.text, valid) if valid else None)
    return out


class SupportDecision(BaseModel):
    """The spec's {issup, unsupported_claims}, plus the tags of the statements they belong
    to (D-058), so code knows which statements are verified."""

    issup: Literal["fully_supported", "partially_supported", "no_support"] = Field(
        description="The overall verdict, set by the rules in the instructions."
    )
    unsupported_claims: list[str] = Field(
        description="Each unsupported claim, written as a short sentence; empty if none."
    )
    unsupported_statements: list[str] = Field(
        description="The tag (for example S2) of every statement with an unsupported claim."
    )


_STATEMENT_TEXT = re.compile(r"<(/?)(statement|document|source)", re.IGNORECASE)
_STATEMENT_TAG = re.compile(r"<(/?)statement", re.IGNORECASE)


def _escape_statement(text: str) -> str:
    return _STATEMENT_TEXT.sub(r"&lt;\1\2", text)


def issup_messages(
    question: str, checked: Sequence[tuple[str, DraftStatement]], chunks: Sequence[ChunkRecord]
) -> Messages:
    """Statements S1..Sn with the tags of the passages they cite; each cited passage once,
    tagged C1..Cm in first-cited order. Passages nobody cites are not shown."""
    by_id = {c.chunk_id: c for c in chunks}
    ctag: dict[str, str] = {}
    lines = []
    for stag, s in checked:
        for src in s.sources:
            if src.chunk_id not in ctag:
                ctag[src.chunk_id] = f"C{len(ctag) + 1}"
        cites = " ".join(dict.fromkeys(ctag[src.chunk_id] for src in s.sources))
        lines.append(f'<statement tag="{stag}" cites="{cites}">{_escape_statement(s.text)}'
                     "</statement>")  # fmt: skip
    # passage text can't fake a statement tag either (its own <document> tags are untouched)
    passages = "\n\n".join(
        _STATEMENT_TAG.sub(r"&lt;\1statement", document_block(tag, by_id[cid]))
        for cid, tag in ctag.items()
    )
    human = ISSUP_USER.format(question=question, statements="\n".join(lines), passages=passages)
    return [("system", ISSUP_SYSTEM), ("human", human)]


@dataclass
class SupportResult:
    issup: str
    verified: list[DraftStatement]
    unsupported_claims: list[str]
    info: CallInfo | None
    reason: str
    decision: SupportDecision | None = None  # the model's raw answer (None without a call)


def _statement_tag(raw: str) -> str:
    """S-tags as the model may write them: "S2", "s2", " S2 " or a bare "2"."""
    tag = raw.strip().upper()
    return f"S{tag}" if tag.isdigit() else tag


CODE_FAILURE = " (no cited quote was found in its passage)"


def _passing(statements, chunks) -> tuple[list[str], list[tuple[str, DraftStatement]]]:
    checked = code_check(statements, chunks)
    failed = [s.text + CODE_FAILURE for s, c in zip(statements, checked, strict=True) if c is None]
    passing = [c for c in checked if c is not None]
    return failed, [(f"S{i}", s) for i, s in enumerate(passing, 1)]


def issup_call_messages(
    question: str, statements: Sequence[DraftStatement], chunks: Sequence[ChunkRecord]
) -> Messages | None:
    """The messages support_check would send, or None when it makes no call."""
    if not statements:
        return None
    _, tagged = _passing(statements, chunks)
    return issup_messages(question, tagged, chunks) if tagged else None


def support_check(
    question: str,
    statements: Sequence[DraftStatement],
    chunks: Sequence[ChunkRecord],
    llm: LLMClient,
) -> SupportResult:
    """D-058: the code check, then one strict call on the statements that pass; code decides
    the verdict from the statements (the model's own verdict counts only when stricter)."""
    if not statements:
        return SupportResult("no_support", [], [], None, "no statements")
    failed, tagged = _passing(statements, chunks)
    if not tagged:
        reason = f"code check: 0 of {len(statements)} statements have a valid source; no call"
        return SupportResult("no_support", [], failed, None, reason)
    out, info = llm.structured(
        "issup",
        SupportDecision,
        issup_messages(question, tagged, chunks),
        ISSUP_VERSION,
        label="is_sup",
    )
    tags = {t for t, _ in tagged}
    listed = {_statement_tag(t) for t in out.unsupported_statements}
    unknown = sorted(listed - tags)
    verified = [s for t, s in tagged if t not in listed]
    # Strict (rule 3): any sign of an unsupported claim that can't be placed on a statement
    # verifies nothing, whatever the model's own verdict says.
    claims_unplaced = bool(out.unsupported_claims) and not listed & tags
    if (
        out.issup == "no_support"
        or (out.issup == "partially_supported" and not listed & tags)
        or unknown
        or claims_unplaced
    ):
        verified = []
    if len(verified) == len(statements):
        issup = "fully_supported"
    elif not verified:
        issup = "no_support"
    else:
        issup = "partially_supported"
    reason = (
        f"code check: {len(tagged)} of {len(statements)} passed; model: {out.issup}; "
        f"verified {len(verified)} of {len(statements)}"
    )
    if unknown:
        reason += f"; unknown statement tags {unknown}"
    claims = list(out.unsupported_claims) + failed
    return SupportResult(issup, verified, claims, info, reason, decision=out)


def is_sup(state: GraphState, *, llm: LLMClient) -> dict:
    """Checks the statements against the relevant chunks for the user's question; only the
    verified statements reach `answer` (rule 3)."""
    start = time.perf_counter()
    result = support_check(
        state["question"], state.get("statements") or [], state.get("relevant_docs") or [], llm
    )
    calls = state.get("llm_calls", 0) + (1 if result.info else 0)
    return {
        "issup": result.issup,
        "unsupported_claims": result.unsupported_claims,
        "verified_statements": result.verified,
        "answer": render_answer(result.verified, state.get("not_covered") or []),
        "llm_calls": calls,
        "trace": [_entry("is_sup", result.issup, result.reason, start, result.info)],
    }


# ---------------------------------------------------------------------- revise_answer


def revise_messages(
    question: str,
    statements: Sequence[DraftStatement],
    claims: Sequence[str],
    chunks: Sequence[ChunkRecord],
) -> Messages:
    """The current statements with the tags of the passages they cite, the unsupported
    claims, and every relevant passage tagged as in generation (C1..Cn)."""
    tags = dict(zip((c.chunk_id for c in chunks), _tags(len(chunks)), strict=True))
    lines = []
    for s in statements:
        # each source with its quote, so a kept statement needn't be re-quoted (review issue 3)
        sources = "".join(
            f'<source tag="{tags[x.chunk_id]}">{_escape_statement(x.quote)}</source>'
            for x in s.sources
            if x.chunk_id in tags
        )
        lines.append(f"<statement>{_escape_statement(s.text)}{sources}</statement>")
    human = REVISE_USER.format(
        question=question,
        statements="\n".join(lines),
        claims="\n".join(f"- {_escape_statement(c)}" for c in claims),
        # passage text can't fake a statement or source tag either (rule 19, review issue 4)
        passages="\n\n".join(
            _STATEMENT_TAG.sub(r"&lt;\1statement", document_block(t, c))
            for c, t in zip(chunks, _tags(len(chunks)), strict=True)
        ),  # fmt: skip
    )
    return [("system", REVISE_SYSTEM), ("human", human)]


def revise_answer(state: GraphState, *, llm: LLMClient) -> dict:
    """Fixes or removes only the unsupported claims (rule 5); the result is unverified until
    is_sup checks it again. revise_tries is global per question (D-002)."""
    start = time.perf_counter()
    relevant = list(state.get("relevant_docs") or [])
    claims = list(state.get("unsupported_claims") or [])
    out, info = llm.structured(
        "generator",
        GeneratedAnswer,
        revise_messages(state["question"], state.get("statements") or [], claims, relevant),
        REVISE_VERSION,
        label="revise_answer",
    )
    statements, unknown = resolve_statements(out, relevant)
    tries = state.get("revise_tries", 0) + 1
    n = len(claims)
    reason = (
        f"revision {tries}: {n} unsupported claim{'s' if n != 1 else ''}; unverified until is_sup"
    )
    if unknown:
        reason += f"; unknown tags {unknown}"
    return {
        "statements": statements,
        "not_covered": list(out.not_covered),
        "answer": None,
        "revise_tries": tries,
        "llm_calls": state.get("llm_calls", 0) + 1,
        "trace": [_entry("revise_answer", f"{len(statements)} statements", reason, start, info)],
    }


# --------------------------------------------------------------------- is_use (IsUSE)


class UseDecision(BaseModel):
    isuse: Literal["useful", "not_useful"] = Field(
        description="useful or not_useful, by the rules in the instructions."
    )
    reason: str = Field(description="One sentence explaining the choice.")


def isuse_messages(question: str, answer: str) -> Messages:
    human = ISUSE_USER.format(question=question, answer=_escape_statement(answer))
    return [("system", ISUSE_SYSTEM), ("human", human)]


def confidence_for(issup: str | None, verified: Sequence[DraftStatement]) -> str | None:
    """D-050, from verification only: fully supported with at least 2 distinct cited chunks
    is high, with 1 is medium. Everything else is decided in 4.7 (D-058)."""
    if issup != "fully_supported":
        return None
    cited = {src.chunk_id for s in verified for src in s.sources if src.chunk_id}
    if len(cited) >= 2:
        return "high"
    return "medium" if cited else None


def is_use(state: GraphState, *, llm: LLMClient) -> dict:
    """Whether the verified answer addresses the user's question; confidence is set only on
    the useful path."""
    start = time.perf_counter()
    answer = state.get("answer")
    calls = state.get("llm_calls", 0)
    if not answer:
        entry = _entry("is_use", "not_useful", "no verified answer; no call", start)
        return {"isuse": "not_useful", "use_reason": "no verified answer", "llm_calls": calls,
                "trace": [entry]}  # fmt: skip
    out, info = llm.structured(
        "isuse", UseDecision, isuse_messages(state["question"], answer), ISUSE_VERSION,
        label="is_use",
    )  # fmt: skip
    update = {
        "isuse": out.isuse,
        "use_reason": out.reason,
        "llm_calls": calls + 1,
        "trace": [_entry("is_use", out.isuse, out.reason, start, info)],
    }
    if out.isuse == "useful":
        update["confidence"] = confidence_for(
            state.get("issup"), state.get("verified_statements") or []
        )
    return update
