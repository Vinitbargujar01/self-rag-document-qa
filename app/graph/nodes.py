"""Graph nodes: one small function each, state in, partial update out (SPEC.md:63).

Dependencies (the LLM client, the retriever, the document list) are passed as keyword
arguments and bound once in app/graph/build.py, so tests pass fakes.
"""

from __future__ import annotations

import contextvars
import re
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field

from app.baseline import Retriever, format_locator
from app.graph.state import GraphState, TraceEntry, asked, reset_pass, time_is_up
from app.llm import CallInfo, LLMClient, Messages
from app.prompts import (
    ANALYZE_SYSTEM,
    ANALYZE_USER,
    ANALYZE_VERSION,
    CONDENSE_SYSTEM,
    CONDENSE_USER,
    CONDENSE_VERSION,
    GENERATE_PROMPTS,
    GENERATE_USER,
    ISREL_BATCH_PROMPTS,
    ISREL_BATCH_USER,
    ISREL_CHUNK_PROMPTS,
    ISREL_CHUNK_USER,
    ISSUP_SYSTEM,
    ISSUP_SYSTEM_V2,
    ISSUP_USER,
    ISSUP_V2_VERSION,
    ISSUP_VERSION,
    ISUSE_SYSTEM,
    ISUSE_USER,
    ISUSE_VERSION,
    REVISE_SYSTEM,
    REVISE_USER,
    REVISE_VERSION,
    REWRITE_SYSTEM,
    REWRITE_USER,
    REWRITE_VERSION,
    SPLIT_SYSTEM,
    SPLIT_USER,
    SPLIT_VERSION,
)
from app.retrieval.context import ContextBuilder
from app.retrieval.naive import ChunkRecord
from app.retrieval.overview import OverviewPaths, pick_summaries
from app.textnorm import escape_document_tags, normalize_for_match, quote_in_text

ListDocuments = Callable[[str, str], list[dict]]  # (owner_id, collection_id) -> rows
GradingMode = Literal["batched", "per_chunk"]


class AnalyzeDecision(BaseModel):
    intent: Literal["chat", "lookup", "overview", "comparison"] = Field(
        description="One of chat, lookup, overview or comparison, chosen by the rules in the "
        "instructions."
    )
    reason: str = Field(description="One short sentence explaining the choice.")


def count(n: int, word: str, plural: str | None = None) -> str:
    """'1 chunk', '2 chunks': trace text with the right singular or plural."""
    return f"{n} {word if n == 1 else plural or word + 's'}"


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


class CondenseDecision(BaseModel):
    standalone_question: str = Field(
        description="The user's last message rewritten so that it can be understood without "
        "the earlier turns, by the rules in the instructions."
    )
    reason: str = Field(description="One short sentence on what changed.")


CondenseOnError = Literal["raise", "continue"]


def _one_line(text: str) -> str:
    return " ".join(text.split())  # every whitespace run, newlines too, becomes one space


def condense_messages(question: str, history: Sequence[tuple[str, str]]) -> Messages:
    """History turns as one escaped line each (D-064, rule 19): a turn's own newlines can
    never start a fake turn."""
    lines = "\n".join(f"{role}: {_escape_statement(_one_line(text))}" for role, text in history)
    human = CONDENSE_USER.format(history=lines, question=_escape_statement(question))
    return [("system", CONDENSE_SYSTEM), ("human", human)]


def condense(
    state: GraphState, llm: LLMClient, on_error: CondenseOnError, max_chars: int
) -> tuple[dict, TraceEntry]:
    """The standalone question (D-064): one call, then names, numbers and codes the rewrite
    dropped are appended from the user's question only, never from history. A result
    over max_chars, or a failed call with on_error="continue", keeps the user's question."""
    start = time.perf_counter()
    question = state["question"]
    try:
        out, info = llm.structured(
            "condense", CondenseDecision,
            condense_messages(question, state.get("chat_history") or []), CONDENSE_VERSION,
            label="condense",
        )  # fmt: skip
    except Exception as exc:  # noqa: BLE001 - "raise" re-raises; "continue" is traced
        if on_error == "raise":
            raise
        reason = f"condense failed: {getattr(exc, 'provider_error', None) or exc}"[:300]
        return {}, _entry("condense", "failed", reason, start)
    standalone = _one_line(out.standalone_question) or question
    missing = missing_tokens(question, standalone)
    if missing:
        standalone = f"{standalone} {' '.join(missing)}"
    if len(standalone) > max_chars:
        reason = f"too long ({len(standalone)} > {max_chars} characters); question kept"
        return {}, _entry("condense", "failed", reason, start, info)
    decision = "unchanged" if standalone == _one_line(question) else "rewritten"
    reason = f'"{question}" -> "{standalone}"'
    if missing:
        reason += f"; kept from the question: {', '.join(missing)}"
    update = {
        "standalone_question": standalone,
        "retrieval_query": standalone,
        "queries_tried": [standalone],
    }
    return update, _entry("condense", decision, reason, start, info)


def analyze_query(
    state: GraphState,
    *,
    llm: LLMClient,
    on_condense_error: CondenseOnError = "raise",
    max_chars: int = 500,
) -> dict:
    """The intent of the question (never of the search query: rule 1). With history, the
    question is first condensed (D-064) and the intent is that of the standalone question;
    without history nothing changes."""
    calls = state.get("llm_calls", 0)
    update: dict = {}
    trace: list[TraceEntry] = []
    if state.get("chat_history"):
        update, entry = condense(state, llm, on_condense_error, max_chars)
        trace.append(entry)
        calls += 1
    start = time.perf_counter()
    decision, info = llm.structured(
        "analyze",
        AnalyzeDecision,
        analyze_messages(update.get("standalone_question") or state["question"]),
        ANALYZE_VERSION,
        label="analyze_query",
    )
    trace.append(_entry("analyze_query", decision.intent, decision.reason, start, info))
    return {**update, "intent": decision.intent, "llm_calls": calls + 1, "trace": trace}


# ------------------------------------------------------------------------ chat_answer

SOURCE_NOTE = "(Source: the collection's document list in the app database.)"
_THANKS = re.compile(r"\s*(many )?(thanks|thank you|thx)\b[^?]*", re.IGNORECASE)
WELCOME = "You're welcome. Ask another question about your documents whenever you like."


def chat_answer(state: GraphState, *, list_documents: ListDocuments) -> dict:
    """Greetings and questions about the app or the collection, answered from the database,
    never from model knowledge (SPEC.md:30; D-007: the answer names its source)."""
    start = time.perf_counter()
    if _THANKS.fullmatch(asked(state)):  # not the document list again (D-083)
        entry = _entry("chat_answer", "answered", "a thank-you", start)
        return {"answer": WELCOME, "citations": [], "trace": [entry]}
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


def _lookup(state: GraphState, retriever: Retriever, k: int) -> list[tuple[ChunkRecord, float]]:
    return retriever.search(
        state["owner_id"],
        state["collection_id"],
        state["retrieval_query"],
        k,
        doc_ids=state.get("doc_ids"),
    )


def _comparison_search(
    state: GraphState, subs: list[str], retriever: Retriever, k: int, start: float
) -> dict:
    """One search per sub-question, merged by chunk id in target order (rule 18)."""
    names = list(state.get("comparison_targets") or []) or [f"T{i + 1}" for i in range(len(subs))]
    merged: dict[str, tuple[ChunkRecord, float]] = {}
    counts = []
    for name, sub in zip(names, subs, strict=False):
        hits = retriever.search(
            state["owner_id"], state["collection_id"], sub, k, doc_ids=state.get("doc_ids")
        )
        counts.append(f"{name}: {len(hits)}")
        for c, score in hits:
            merged.setdefault(c.chunk_id, (c, score))
    reason = f"comparison: one search per target ({', '.join(counts)})"
    return {
        "docs": [c for c, _ in merged.values()],
        "rerank_scores": [s for _, s in merged.values()],
        "trace": [_entry("retrieve", count(len(merged), "chunk"), reason, start)],
    }


def retrieve(
    state: GraphState,
    *,
    retriever: Retriever,
    k: int,
    overview: OverviewPaths | None = None,
    comparison_k: int = 3,
) -> dict:
    """Search with retrieval_query, which starts as the asked question (rule 1, D-064). Overview
    questions use the stored summaries first (rule 18, 4.8); a rewrite pass always runs one
    lookup search (D-060)."""
    start = time.perf_counter()
    intent = state.get("intent") or "lookup"
    rewrite_pass = state.get("rewrite_tries", 0) > 0
    if intent == "overview" and overview is not None and not rewrite_pass:
        docs = overview.load_summaries(
            state["owner_id"], state["collection_id"], state.get("doc_ids")
        )
        pick = pick_summaries(
            asked(state), docs, overview.embedder,
            min_score=overview.min_score, margin=overview.margin, per_doc=overview.per_doc,
        )  # fmt: skip
        if pick.mode != "search":
            n = len(pick.records)
            scope = (state["owner_id"], state["collection_id"], state.get("doc_ids"))
            missing = overview.missing(*scope) if overview.missing else []
            return {
                "summaries_missing": missing if pick.mode == "collection" else [],
                "docs": pick.records,
                "rerank_scores": [],
                "trace": [_entry("retrieve", f"{n} summary sentences", pick.reason, start)],
            }
        reason = f"overview: {pick.reason}"
    elif intent == "comparison" and not rewrite_pass:
        subs = list(state.get("sub_questions") or [])
        if len(subs) >= 2:
            return _comparison_search(state, subs, retriever, comparison_k, start)
        reason = "comparison: fewer than 2 targets; lookup search"
    elif rewrite_pass and intent != "lookup":
        reason = f"{intent}: rewrite pass, one lookup search with retrieval_query"
    else:
        reason = "hybrid search with retrieval_query"
    hits = _lookup(state, retriever, k)
    return {
        "docs": [c for c, _ in hits],
        "rerank_scores": [s for _, s in hits],
        "trace": [_entry("retrieve", count(len(hits), "chunk"), reason, start)],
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


def document_block(tag: str, chunk: ChunkRecord) -> str:
    """A chunk wrapped in <document> tags. Tag-like text inside the chunk is escaped, so a
    document can never close its own tag early or open a fake one (rule 19)."""
    body = escape_document_tags(chunk.text)
    # the locator holds a heading and a file name, so it is untrusted text too (D-082)
    source = format_locator(chunk).replace('"', "&quot;").replace("<", "&lt;")
    return f'<document tag="{tag}" source="{source}">\n{body}\n</document>'


def _tags(n: int) -> list[str]:
    return [f"C{i}" for i in range(1, n + 1)]


# v1 as 4.2 ran it; v2 adds the premise rule (D-060); v3 extends it (D-083)
IsrelPrompt = Literal[1, 2, 3]


def isrel_version(mode: str, prompt: IsrelPrompt = 1) -> str:
    return (ISREL_BATCH_PROMPTS if mode == "batched" else ISREL_CHUNK_PROMPTS)[prompt][1]


def isrel_batch_messages(
    question: str, chunks: Sequence[ChunkRecord], prompt: IsrelPrompt = 1
) -> Messages:
    passages = "\n\n".join(
        document_block(t, c) for t, c in zip(_tags(len(chunks)), chunks, strict=True)
    )
    human = ISREL_BATCH_USER.format(question=question, passages=passages)
    return [("system", ISREL_BATCH_PROMPTS[prompt][0]), ("human", human)]


def isrel_chunk_messages(question: str, chunk: ChunkRecord, prompt: IsrelPrompt = 1) -> Messages:
    human = ISREL_CHUNK_USER.format(question=question, passage=document_block("C1", chunk))
    return [("system", ISREL_CHUNK_PROMPTS[prompt][0]), ("human", human)]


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


def grade_batched(
    question: str, chunks: Sequence[ChunkRecord], llm: LLMClient, prompt: IsrelPrompt = 1
) -> BatchGrade:
    """One call for all chunks. A chunk left out is relevant (loose, rule 15; D-052); a tag
    decided twice is relevant if any of its decisions says so."""
    out, info = llm.structured(
        "isrel",
        BatchRelevance,
        isrel_batch_messages(question, chunks, prompt),
        isrel_version("batched", prompt),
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


def grade_chunk(
    question: str, chunk: ChunkRecord, llm: LLMClient, prompt: IsrelPrompt = 1
) -> tuple[bool, CallInfo]:
    out, info = llm.structured(
        "isrel",
        ChunkRelevance,
        isrel_chunk_messages(question, chunk, prompt),
        isrel_version("per_chunk", prompt),
        label="is_relevant per_chunk",
    )
    return out.is_relevant, info


def grade_per_chunk(
    question: str,
    chunks: Sequence[ChunkRecord],
    llm: LLMClient,
    workers: int,
    prompt: IsrelPrompt = 1,
) -> list[tuple[bool, CallInfo]]:
    """One call per chunk, `workers` at a time (rule 12); results keep the chunks' order."""
    # Worker threads do not inherit the context (the question's call policy lives in it), so
    # each chunk's call runs in its own copy, made here on the calling thread (D-076).
    jobs = [(contextvars.copy_context(), chunk) for chunk in chunks]
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        return list(pool.map(lambda j: j[0].run(grade_chunk, question, j[1], llm, prompt), jobs))


def is_relevant(
    state: GraphState,
    *,
    llm: LLMClient,
    mode: GradingMode,
    workers: int,
    prompt: IsrelPrompt = 1,
    context: ContextBuilder | None = None,
) -> dict:
    """Keeps the chunks relevant to asked(state) (never the search query: the answer
    is for the question). Zero relevant chunks lead to a rewrite (rule 2, 4.7). With a
    context builder, the relevant chunks get their neighbors and the budget (D-046, D-051),
    so generation, IsSUP and revision all see the same context."""
    start = time.perf_counter()
    docs = list(state.get("docs") or [])
    calls = state.get("llm_calls", 0)
    if not docs:
        entry = _entry_calls("is_relevant", "0 of 0 relevant", "no chunks to grade", start, [])
        return {"relevant_docs": [], "llm_calls": calls, "trace": [entry]}
    question = asked(state)
    if mode == "batched":
        grade = grade_batched(question, docs, llm, prompt)
        flags, infos = grade.flags, [grade.info]
        reason = "batched, one call"
        if grade.missing:
            reason += f"; missing {', '.join(grade.missing)} (counted relevant)"
        if grade.unknown or grade.duplicate:
            reason += f"; unknown {grade.unknown}, duplicate {grade.duplicate}"
        if not grade.parse_ok:
            reason += "; parse failure"
    elif mode == "per_chunk":
        results = grade_per_chunk(question, docs, llm, workers, prompt)
        flags, infos = [r for r, _ in results], [i for _, i in results]
        reason = f"per chunk, {len(docs)} calls, {workers} at a time"
    else:
        raise ValueError(f"unknown grading mode {mode!r}")
    relevant = [c for c, keep in zip(docs, flags, strict=True) if keep]
    decision = f"{len(relevant)} of {len(docs)} relevant"
    if context is not None and relevant:
        relevant = context(state["owner_id"], state["collection_id"], relevant)
        reason += f"; context: {count(len(relevant), 'chunk')} after expansion and budget"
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


# v1 as 4.3 to 4.8 ran it; v2 corrects premises (D-062); v3 calculates and compares (D-083)
GeneratePrompt = Literal[1, 2, 3]


def generate_messages(
    question: str, chunks: Sequence[ChunkRecord], prompt: GeneratePrompt = 1
) -> Messages:
    passages = "\n\n".join(
        document_block(t, c) for t, c in zip(_tags(len(chunks)), chunks, strict=True)
    )
    human = GENERATE_USER.format(question=question, passages=passages)
    return [("system", GENERATE_PROMPTS[prompt][0]), ("human", human)]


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


def _plain(text: str) -> str:
    return normalize_for_match(text).rstrip(" ?.")


def _restates(item: str, question: str | None) -> bool:
    """T04 (D-060): a not-covered item that only repeats the question says nothing."""
    if not question:
        return False
    return _plain(item) == _plain(question)


def render_answer(
    statements: Sequence[DraftStatement],
    not_covered: Sequence[str],
    question: str | None = None,
) -> str | None:
    """SPEC.md:59, built in code: statements in order (the direct answer first), each followed
    by its locators, then what the documents do not cover (minus items that only restate the
    question). None when there is nothing."""
    lines = []
    for s in statements:
        locators = list(dict.fromkeys(src.locator for src in s.sources if src.locator))
        lines.append(" ".join([s.text, *locators]))
    missing = [n.strip().rstrip(".") for n in not_covered if not _restates(n, question)]
    if missing:
        lines.append(f"The documents do not cover: {'; '.join(missing)}.")
    return "\n".join(lines) or None


def generate_from_context(state: GraphState, *, llm: LLMClient, prompt: GeneratePrompt = 1) -> dict:
    """Answers asked(state) (never the search query) from the relevant chunks only.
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
        generate_messages(asked(state), relevant, prompt),
        GENERATE_PROMPTS[prompt][1],
        label="generate_from_context",
    )
    statements, unknown = resolve_statements(out, relevant)
    reason = f"from {count(len(relevant), 'relevant chunk')}; unverified until IsSUP (4.4)"
    if unknown:
        reason += f"; unknown tags {unknown}"
    no_source = [str(i) for i, s in enumerate(statements, 1)
                 if not any(src.chunk_id for src in s.sources)]  # fmt: skip
    if no_source:
        reason += f"; no valid source: statement {', '.join(no_source)}"
    return {
        "statements": statements,
        "not_covered": list(out.not_covered),
        "answer": render_answer(statements, out.not_covered, asked(state)),
        "llm_calls": calls + 1,
        "trace": [
            _entry(
                "generate_from_context", count(len(statements), "statement"), reason, start, info
            )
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


IssupPrompt = Literal[1, 2]  # v1 as 4.4 to 4.8 ran it; v2 accepts premise corrections (D-063)


def issup_messages(
    question: str,
    checked: Sequence[tuple[str, DraftStatement]],
    chunks: Sequence[ChunkRecord],
    prompt: IssupPrompt = 1,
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
    return [("system", ISSUP_SYSTEM_V2 if prompt == 2 else ISSUP_SYSTEM), ("human", human)]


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
ABSENCE_FAILURE = (
    " (says something is missing, which its passages can't prove: leave it out and name that"
    " part in not_covered)"
)

# "the passages do not mention X" (D-083, P06): IsSUP sees only the cited passages, so it can't
# know that X is missing. A correction ("...; they state Y") rests on Y and stays.
_ABSENCE = re.compile(
    r"\b(?:passages?|documents?|sources?|context)\s+(?:"
    r"(?:do(?:es)? not|don['\u2019]t|doesn['\u2019]t|never)\s+(?:\w+\s+)?"
    r"(?:mention|state|say|specify|contain|provide|include|describe|cover|give|explain|indicate"
    r"|report|list)"
    r"|(?:contains?|gives?|provides?|includes?)\s+no)\b",
    re.IGNORECASE,
)
_CORRECTION = re.compile(r"\binstead\b|\bcontradict|\bthey (?:say|state|specify)\b", re.IGNORECASE)


def claims_absence(text: str) -> bool:
    return bool(_ABSENCE.search(text)) and not _CORRECTION.search(text)


def _passing(statements, chunks) -> tuple[list[str], list[tuple[str, DraftStatement]]]:
    checked = code_check(statements, chunks)
    failed, passing = [], []
    for s, c in zip(statements, checked, strict=True):
        if c is None:
            failed.append(s.text + CODE_FAILURE)
        elif claims_absence(s.text):
            failed.append(s.text + ABSENCE_FAILURE)
        else:
            passing.append(c)
    return failed, [(f"S{i}", s) for i, s in enumerate(passing, 1)]


def issup_call_messages(
    question: str,
    statements: Sequence[DraftStatement],
    chunks: Sequence[ChunkRecord],
    prompt: IssupPrompt = 1,
) -> Messages | None:
    """The messages support_check would send, or None when it makes no call."""
    if not statements:
        return None
    _, tagged = _passing(statements, chunks)
    return issup_messages(question, tagged, chunks, prompt) if tagged else None


def support_check(
    question: str,
    statements: Sequence[DraftStatement],
    chunks: Sequence[ChunkRecord],
    llm: LLMClient,
    prompt: IssupPrompt = 1,
) -> SupportResult:
    """D-058: the code check, then one strict call on the statements that pass; code decides
    the verdict from the statements (the model's own verdict counts only when stricter)."""
    if not statements:
        return SupportResult("no_support", [], [], None, "no statements")
    failed, tagged = _passing(statements, chunks)
    if not tagged:
        reason = (
            f"code check: 0 of {count(len(statements), 'statement')} have a valid source; no call"
        )
        return SupportResult("no_support", [], failed, None, reason)
    out, info = llm.structured(
        "issup",
        SupportDecision,
        issup_messages(question, tagged, chunks, prompt),
        ISSUP_V2_VERSION if prompt == 2 else ISSUP_VERSION,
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


def is_sup(state: GraphState, *, llm: LLMClient, prompt: IssupPrompt = 1) -> dict:
    """Checks the statements against the relevant chunks for asked(state); only the
    verified statements reach `answer` (rule 3)."""
    start = time.perf_counter()
    result = support_check(
        asked(state),
        state.get("statements") or [],
        state.get("relevant_docs") or [],
        llm,
        prompt,
    )
    calls = state.get("llm_calls", 0) + (1 if result.info else 0)
    not_covered = list(state.get("not_covered") or [])
    update = {
        "issup": result.issup,
        "unsupported_claims": result.unsupported_claims,
        "answer": render_answer(result.verified, not_covered, asked(state)),
        "pass_verified": result.verified,
        "llm_calls": calls,
        "trace": [_entry("is_sup", result.issup, result.reason, start, result.info)],
    }
    # D-060: the best pass so far is global; a worse later pass never erases it
    if len(result.verified) >= len(state.get("verified_statements") or []):
        update |= {
            "verified_statements": result.verified,
            "verified_outcome": result.issup,
            "verified_not_covered": not_covered,
        }
    return update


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
        revise_messages(asked(state), state.get("statements") or [], claims, relevant),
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
        "trace": [
            _entry("revise_answer", count(len(statements), "statement"), reason, start, info)
        ],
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
    """Whether the verified answer addresses asked(state); confidence is set only on
    the useful path."""
    start = time.perf_counter()
    answer = state.get("answer")
    calls = state.get("llm_calls", 0)
    if not answer:
        entry = _entry("is_use", "not_useful", "no verified answer; no call", start)
        return {"isuse": "not_useful", "use_reason": "no verified answer", "llm_calls": calls,
                "trace": [entry]}  # fmt: skip
    out, info = llm.structured(
        "isuse", UseDecision, isuse_messages(asked(state), answer), ISUSE_VERSION,
        label="is_use",
    )  # fmt: skip
    update = {
        "isuse": out.isuse,
        "use_reason": out.reason,
        "llm_calls": calls + 1,
        "trace": [_entry("is_use", out.isuse, out.reason, start, info)],
    }
    if out.isuse == "useful":
        # D-062: confidence and the kept citations describe the pass that is shown
        shown = state.get("pass_verified")
        if shown is None:  # a state from before D-062 (older tests and runners)
            shown = state.get("verified_statements") or []
        update["answer_kind"] = "verified"
        update["confidence"] = confidence_for(state.get("issup"), shown)
        update["verified_statements"] = shown
        update["verified_outcome"] = state.get("issup")
        update["verified_not_covered"] = list(state.get("not_covered") or [])
    return update


# ------------------------------------------------------------------- rewrite_question


class RewriteDecision(BaseModel):
    retrieval_query: str = Field(
        description="The new search query, by the rules in the instructions."
    )
    reason: str = Field(description="One short sentence on what changed.")


Trigger = Literal["zero_relevant", "no_support", "not_useful"]

_TOKEN = re.compile(r"[^\W_](?:(?:[^\W_]|[.\-/])*[^\W_])?")  # any script's letters
_SENTENCE_END = re.compile(r"[.?!]\s*$")


def rewrite_trigger(state: GraphState) -> Trigger:
    """Why the last pass failed, computed in code (D-060): the rewriter never sees why in
    the model's own words."""
    if not state.get("relevant_docs"):
        return "zero_relevant"
    if state.get("issup") != "fully_supported":
        return "no_support"
    return "not_useful"


def protected_tokens(text: str) -> list[str]:
    """Names, numbers and codes the rewrite must keep (SPEC.md:37): tokens with a digit,
    all-caps tokens of 2+ letters, and capitalized words that do not start a sentence."""
    out: list[str] = []
    for m in _TOKEN.finditer(text):
        tok = m.group()
        starts = m.start() == 0 or bool(_SENTENCE_END.search(text[: m.start()]))
        keep = (
            any(c.isdigit() for c in tok)
            or (len(tok) >= 2 and tok.isupper())
            or (len(tok) >= 2 and tok[0].isupper() and not starts)
        )
        if keep and tok not in out:
            out.append(tok)
    return out


def _has_token(token: str, text: str) -> bool:
    # a hyphen before the token is a word break ("post-July" keeps "July"); after it, it is
    # part of a longer code ("AB-12-C" is not "AB-12")
    return re.search(rf"(?<!\w){re.escape(token)}(?![\w-])", text, re.IGNORECASE) is not None


def missing_tokens(question: str, query: str) -> list[str]:
    """The question's protected tokens that the query leaves out (SPEC.md:37)."""
    return [t for t in protected_tokens(question) if not _has_token(t, query)]


def rewrite_messages(question: str, queries_tried: Sequence[str], trigger: str) -> Messages:
    queries = "\n".join(f"- {_escape_statement(q)}" for q in queries_tried) or "- (none)"
    human = REWRITE_USER.format(
        question=_escape_statement(question), queries=queries, trigger=trigger
    )
    return [("system", REWRITE_SYSTEM), ("human", human)]


def rewrite_question(state: GraphState, *, llm: LLMClient) -> dict:
    """A new retrieval_query from the question, the queries tried and the trigger only
    (rule 9); clears every per-pass field before the next pass (D-010)."""
    start = time.perf_counter()
    question = asked(state)
    tried = list(state.get("queries_tried") or [question])
    trigger = rewrite_trigger(state)
    out, info = llm.structured(
        "rewrite", RewriteDecision, rewrite_messages(question, tried, trigger), REWRITE_VERSION,
        label="rewrite_question",
    )  # fmt: skip
    query = " ".join(out.retrieval_query.split()) or question
    missing = missing_tokens(question, query)
    if missing:
        query = f"{query} {' '.join(missing)}"
    reason = f"{trigger}: {out.reason}"
    if missing:
        reason += f"; kept from the question: {', '.join(missing)}"
    return {
        **reset_pass(),
        "retrieval_query": query,
        "rewrite_tries": state.get("rewrite_tries", 0) + 1,
        "queries_tried": [*tried, query],
        "llm_calls": state.get("llm_calls", 0) + 1,
        "trace": [_entry("rewrite_question", trigger, reason, start, info)],
    }


# --------------------------------------------------------------------------- fallback

TIME_UP_NOTE = (
    "Time ran out before the usefulness check. Every statement above is supported by the "
    "documents; the check that the answer fully addresses the question did not run."
)
NOT_FOUND = "The documents in this collection do not answer this question. Searched for: {queries}."
TOO_SLOW = (
    "This question took longer than the time limit ({seconds} s), and nothing was verified in "
    "time. Try again, or ask about fewer documents."
)


def fallback(
    state: GraphState, *, max_revisions: int, now: Callable[[], float] = time.monotonic
) -> dict:
    """The last step when a cap, the call limit or the time limit is reached (SPEC.md:38,
    D-075). No LLM call: it shows only the best pass's verified statements (rule 3), or a
    not-found message that says what was searched (D-007), or, when time ran out with
    nothing verified, a message saying so (answer kind "timeout"). Confidence (D-060): medium
    for a partial answer that hit the revision cap, low for everything else."""
    start = time.perf_counter()
    verified = list(state.get("verified_statements") or [])
    out_of_time = time_is_up(state, now)
    if not verified and out_of_time:
        seconds = f"{state.get('time_limit_s', 0):.0f}"
        return {
            "answer": TOO_SLOW.format(seconds=seconds),
            "answer_kind": "timeout",
            "confidence": "low",
            "trace": [_entry("fallback", "timeout", "time limit reached; nothing verified", start)],
        }
    if verified:
        answer = render_answer(verified, state.get("verified_not_covered") or [], asked(state))
        at_cap = (
            state.get("verified_outcome") == "partially_supported"
            and state.get("revise_tries", 0) >= max_revisions
        )
        kind, confidence = "partial", "medium" if at_cap else "low"
        reason = f"{count(len(verified), 'verified statement')} shown"
        if out_of_time:
            reason = f"time limit reached; {reason}"
            if state.get("verified_outcome") == "fully_supported":
                answer = (
                    f"{answer}\n\n{TIME_UP_NOTE}"  # not "partly" supported: only IsUSE is missing
                )
    else:
        tried = list(dict.fromkeys(state.get("queries_tried") or [asked(state)]))
        answer = NOT_FOUND.format(queries="; ".join(f'"{q}"' for q in tried))
        kind, confidence = "not_found", "low"
        reason = f"nothing verified; {count(len(tried), 'query', 'queries')} tried"
    return {
        "answer": answer,
        "answer_kind": kind,
        "confidence": confidence,
        "trace": [_entry("fallback", kind, reason, start)],
    }


# ------------------------------------------------------------------- split_comparison


class Target(BaseModel):
    name: str = Field(description="The target's short name, by the rules in the instructions.")
    sub_question: str = Field(
        description="A standalone question about this target only, by the rules in the "
        "instructions."
    )


class ComparisonSplit(BaseModel):
    targets: list[Target] = Field(description="The things the question compares, in order.")


def split_messages(question: str) -> Messages:
    return [
        ("system", SPLIT_SYSTEM),
        ("human", SPLIT_USER.format(question=_escape_statement(question))),
    ]


def split_comparison(state: GraphState, *, llm: LLMClient, max_targets: int) -> dict:
    """A comparison question becomes one sub-question per target (rule 18, D-060). It sees
    only asked(state). Fewer than 2 targets: the retrieve step runs one lookup."""
    start = time.perf_counter()
    out, info = llm.structured(
        "splitter", ComparisonSplit, split_messages(asked(state)), SPLIT_VERSION,
        label="split_comparison",
    )  # fmt: skip
    names: list[str] = []
    subs: list[str] = []
    seen: set[str] = set()
    for t in out.targets:
        key = normalize_for_match(t.name)
        if not key or key in seen or not t.sub_question.strip():
            continue
        seen.add(key)
        names.append(t.name.strip())
        subs.append(t.sub_question.strip())
    names, subs = names[:max_targets], subs[:max_targets]
    if len(subs) < 2:
        decision, reason, subs = "1 target", "fewer than 2 targets; one lookup search", []
    else:
        decision, reason = f"{len(subs)} targets", "; ".join(names)
    return {
        "comparison_targets": names,
        "sub_questions": subs,
        "llm_calls": state.get("llm_calls", 0) + 1,
        "trace": [_entry("split_comparison", decision, reason, start, info)],
    }
