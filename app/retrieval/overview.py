"""Overview path (stage 4.8, rule 18, D-060): an overview question is answered from the
stored document summaries. Which summary is chosen in code, by local embeddings: no LLM
request. Summary sentences become chunk-like records, so the grader, generation and the
IsSUP code check work on them unchanged; their citations use the stored locators."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from app.ingestion.embed import Embedder
from app.retrieval.naive import ChunkRecord


@dataclass(frozen=True)
class SummaryDoc:
    document_id: str
    owner_id: str
    collection_id: str
    file_name: str
    sentences: list[tuple[int, str, list[dict]]]  # (idx, text, locators)


LoadSummaries = Callable[[str, str, list[str] | None], list[SummaryDoc]]


@dataclass(frozen=True)
class OverviewPaths:
    load_summaries: LoadSummaries
    embedder: Embedder
    min_score: float  # settings.overview_min_score
    margin: float  # settings.overview_margin
    per_doc: int  # settings.overview_sentences_per_doc
    # names of the documents in scope that have no summary; None (runners) = not looked up
    missing: Callable[[str, str, list[str] | None], list[str]] | None = None


@dataclass(frozen=True)
class OverviewPick:
    mode: Literal["document", "collection", "search"]
    records: list[ChunkRecord]
    reason: str


def summary_record(doc: SummaryDoc, idx: int) -> ChunkRecord:
    """One summary sentence as a chunk-like record, placed by its first locator (D-019)."""
    i, text, locators = next(s for s in doc.sentences if s[0] == idx)
    loc = locators[0] if locators else {}
    page = loc.get("page")
    lines = loc.get("lines") or [None, None]
    section = loc.get("section") or ""
    path = (
        tuple(section)
        if isinstance(section, list)
        else tuple(p.strip() for p in section.split(">") if p.strip())
    )
    return ChunkRecord(
        chunk_id=f"sum:{doc.document_id}:{i}",
        owner_id=doc.owner_id,
        collection_id=doc.collection_id,
        document_id=doc.document_id,
        file_name=doc.file_name,
        chunk_index=i,
        text=text,
        embed_text=text,
        section_path=path,
        page=page,
        line_start=lines[0],
        line_end=lines[1],
    )


# The question points at the whole collection, not at one document (D-083).
_WHOLE_COLLECTION = re.compile(
    r"\b(these|those|all|my|our|the|both)\s+((of\s+)?(the|these|my|our)\s+)?(uploaded\s+)?"
    r"(documents|docs|files|collection)\b|\beverything\b",
    re.IGNORECASE,
)


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(x * x for x in b)) or 1.0
    return sum(x * y for x, y in zip(a, b, strict=True)) / (na * nb)


def _title(file_name: str) -> str:
    return Path(file_name).stem.replace("_", " ").replace("-", " ")


def document_scores(question: str, docs: Sequence[SummaryDoc], embedder: Embedder) -> list[float]:
    """Per document: the best similarity of the question with its title or any of its
    summary sentences."""
    q = embedder.embed_query(question)
    out = []
    for d in docs:
        texts = [_title(d.file_name), *(t for _, t, _ in d.sentences)]
        out.append(max(_cosine(q, v) for v in embedder.embed_documents(texts)))
    return out


def pick_summaries(
    question: str,
    docs: Sequence[SummaryDoc],
    embedder: Embedder,
    *,
    min_score: float,
    margin: float,
    per_doc: int,
) -> OverviewPick:
    """document: one clear best match; collection: the question names no document;
    search: no summaries, or two documents match about equally (AQ28, D-060), unless the
    question asks about all the documents: then it is the collection (D-083)."""
    docs = [d for d in docs if d.sentences]
    if not docs:
        return OverviewPick("search", [], "no document summaries are ready; lookup search")
    scores = document_scores(question, docs, embedder)
    order = sorted(range(len(docs)), key=lambda i: -scores[i])
    best = order[0]
    second = scores[order[1]] if len(order) > 1 else -1.0
    shown = ", ".join(f"{docs[i].file_name} {scores[i]:.2f}" for i in order)
    clear = scores[best] - second >= margin
    whole = not clear and _WHOLE_COLLECTION.search(question)
    if scores[best] < min_score or whole:
        records = [summary_record(d, i) for d in docs for i, _, _ in d.sentences[:per_doc]]
        why = "asks about all documents" if whole else "no document matches"
        return OverviewPick("collection", records, f"collection: {why} ({shown})")
    if clear:
        d = docs[best]
        records = [summary_record(d, i) for i, _, _ in d.sentences]
        return OverviewPick("document", records, f"document {d.file_name} ({shown})")
    return OverviewPick("search", [], f"ambiguous match ({shown}); lookup search")


def service_summaries(service) -> LoadSummaries:
    """The real loader: ready documents with a done summary, through the service's owner
    and collection checks (rule 20); a pending or failed summary is skipped."""

    def load(owner_id: str, collection_id: str, doc_ids: list[str] | None) -> list[SummaryDoc]:
        out = []
        for row in service.list_documents(owner_id, collection_id):
            if row["status"] != "ready" or row.get("summary_status") != "done":
                continue
            if doc_ids is not None and row["id"] not in doc_ids:
                continue
            sentences = [
                (i, text, locs)
                for i, (text, locs) in enumerate(service.summary(owner_id, row["id"]))
            ]
            out.append(SummaryDoc(row["id"], owner_id, collection_id, row["file_name"], sentences))
        return out

    return load


def missing_summaries(service) -> Callable[[str, str, list[str] | None], list[str]]:
    """The ready documents service_summaries leaves out, so an answer about the whole
    collection can say what it does not cover (D-082)."""

    def names(owner_id: str, collection_id: str, doc_ids: list[str] | None) -> list[str]:
        return [
            row["file_name"]
            for row in service.list_documents(owner_id, collection_id)
            if row["status"] == "ready"
            and row.get("summary_status") != "done"
            and (doc_ids is None or row["id"] in doc_ids)
        ]

    return names


def sqlite_summaries(con) -> LoadSummaries:
    """A read-only loader for stage runners (D-037): the same rule as service_summaries
    (ready documents with a done summary, owner and collection filtered), straight from
    SQLite, so a run never opens storage for writing."""

    def load(owner_id: str, collection_id: str, doc_ids: list[str] | None) -> list[SummaryDoc]:
        rows = con.execute(
            "SELECT id, file_name FROM documents WHERE owner_id = ? AND collection_id = ?"
            " AND status = 'ready' AND summary_status = 'done' ORDER BY created_at",
            (owner_id, collection_id),
        ).fetchall()
        out = []
        for d in rows:
            if doc_ids is not None and d["id"] not in doc_ids:
                continue
            sentences = con.execute(
                "SELECT idx, text, locators FROM summary_sentences"
                " WHERE document_id = ? AND owner_id = ? ORDER BY idx",
                (d["id"], owner_id),
            ).fetchall()
            out.append(SummaryDoc(d["id"], owner_id, collection_id, d["file_name"],
                                  [(r["idx"], r["text"], json.loads(r["locators"]))
                                   for r in sentences]))  # fmt: skip
        return out

    return load
