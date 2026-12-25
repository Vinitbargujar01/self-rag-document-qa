"""Ingestion service: collections, uploads, background jobs, listing, parse reports, delete.

Job steps run in order, and the last finished step is saved after each one:
    pending -> chunked -> embedded -> indexed (document ready, searchable) -> summarized
A failed summary never fails the document: it stays ready with summary "pending" and is
retried automatically inside the daily budget (D-034).
Every step is idempotent (delete-then-insert or upsert by stable id), so retrying after a
crash resumes from the last saved step and never creates duplicates (rule 10).
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import uuid
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from app.config import Settings
from app.ingestion.chunk import Chunk, Chunker, Tokenizer
from app.ingestion.embed import Embedder
from app.ingestion.parse import parse_with_timeout
from app.ingestion.summarize import DEFAULT_BATCH_TOKENS, plan_batches, summarize_document
from app.ingestion.validate import UploadRejectedError, validate_with_timeout
from app.keys import redact
from app.llm import PACIFIC, BudgetExceededError, LLMClient, ProviderUnavailableError
from app.storage.db import Database, dumps, now
from app.storage.files import FileStore
from app.storage.vectors import VectorStore

log = logging.getLogger(__name__)

STEPS = ("pending", "chunked", "embedded", "indexed", "summarized")
# The job ends at "indexed" (document ready); "summarized" is recorded when the summary,
# which is retried separately, succeeds (D-034).


class NotFoundError(LookupError):
    """Unknown id, or an id that belongs to another owner (deliberately indistinguishable)."""


class DuplicateCollectionError(RuntimeError):
    """This owner already has a collection with that name (D-079)."""


class _DuplicateUploadError(Exception):
    """Internal: the same file was stored by an upload that finished first (D-079)."""

    def __init__(self, document_id: str) -> None:
        self.document_id = document_id


class DocumentNotReadyError(ValueError):
    """The document is not indexed yet (or failed), so it cannot be summarized (D-079)."""


class CollectionNeedsReindexError(RuntimeError):
    pass


@dataclass
class UploadResult:
    document_id: str
    status: str  # "queued" | "duplicate"
    kind: str
    notes: list[str]


class IngestionService:
    def __init__(
        self,
        settings: Settings,
        db: Database,
        vectors: VectorStore,
        files: FileStore,
        embedder: Embedder,
        tokenizer: Tokenizer,
        llm: LLMClient | None,
        after_step: Callable[[str, str], None] | None = None,
        clock: Callable[[], float] = now,
        auto_summarize: bool = True,
    ) -> None:
        self.s = settings
        # D-066: False in the app, where a summary runs only when the owner asks for it
        self.auto_summarize = auto_summarize
        self.db = db
        self.vectors = vectors
        self.files = files
        self.embedder = embedder
        self.llm = llm
        self.chunker = Chunker(
            tokenizer,
            settings.chunk_target_tokens,
            settings.chunk_max_tokens,
            settings.chunk_overlap_ratio,
        )
        self.after_step = after_step  # test hook: called with (document_id, step)
        self._now = clock  # wall-clock seconds; injectable for tests
        self._runner: ThreadPoolExecutor | None = None
        # D-066: a job, a summary and a delete of one document never overlap (the API can
        # send a delete while the job runs; it then waits, and leaves nothing behind)
        self._doc_locks: dict[str, threading.RLock] = {}
        self._doc_locks_guard = threading.Lock()

    def _doc_lock(self, document_id: str) -> threading.RLock:
        with self._doc_locks_guard:
            return self._doc_locks.setdefault(document_id, threading.RLock())

    # ------------------------------------------------------------------ collections
    def _settings_snapshot(self) -> dict:
        return {
            "embedding_model": self.embedder.name,
            "chunk_target_tokens": self.s.chunk_target_tokens,
            "chunk_max_tokens": self.s.chunk_max_tokens,
            "chunk_overlap_ratio": self.s.chunk_overlap_ratio,
            "pipeline_version": self.s.pipeline_version,
        }

    def create_collection(self, owner_id: str, name: str) -> str:
        cid = uuid.uuid4().hex
        snap = self._settings_snapshot()
        with self.db.tx() as con:
            if con.execute(
                "SELECT 1 FROM collections WHERE owner_id = ? AND name = ?", (owner_id, name)
            ).fetchone():
                raise DuplicateCollectionError(f"a collection named {name!r} already exists")
            con.execute(
                "INSERT INTO collections (id, owner_id, name, embedding_model, chunk_target_tokens,"
                " chunk_max_tokens, chunk_overlap_ratio, pipeline_version, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (cid, owner_id, name, *snap.values(), now()),
            )
        return cid

    def list_collections(self, owner_id: str) -> list[dict]:
        """This owner's collections, oldest first (Phase 6)."""
        rows = self.db.query(
            "SELECT id, name, created_at, needs_reindex FROM collections WHERE owner_id = ?"
            " ORDER BY created_at, rowid",
            (owner_id,),
        )
        return [dict(r) for r in rows]

    def get_or_create_collection(self, owner_id: str, name: str) -> str:
        row = self.db.one(
            "SELECT id FROM collections WHERE owner_id = ? AND name = ?", (owner_id, name)
        )
        return row["id"] if row else self.create_collection(owner_id, name)

    def _collection(self, owner_id: str, collection_id: str):
        row = self.db.one(
            "SELECT * FROM collections WHERE id = ? AND owner_id = ?", (collection_id, owner_id)
        )
        if row is None:
            raise NotFoundError("collection not found")
        return row

    def check_collection(self, owner_id: str, collection_id: str) -> list[str]:
        """Return the settings that differ from the collection's; flag it for re-indexing."""
        row = self._collection(owner_id, collection_id)
        diffs = [k for k, v in self._settings_snapshot().items() if row[k] != v]
        if diffs and not row["needs_reindex"]:
            with self.db.tx() as con:
                con.execute(
                    "UPDATE collections SET needs_reindex = 1 WHERE id = ?", (collection_id,)
                )
        return diffs

    # ---------------------------------------------------------------------- uploads
    def upload(self, owner_id: str, collection_id: str, filename: str, data: bytes) -> UploadResult:
        self._collection(owner_id, collection_id)
        diffs = self.check_collection(owner_id, collection_id)
        if diffs:
            raise CollectionNeedsReindexError(f"collection settings changed ({', '.join(diffs)})")
        checked = validate_with_timeout(filename, data, self.s)
        digest = hashlib.sha256(data).hexdigest()
        existing = self.db.one(
            "SELECT id, status FROM documents WHERE collection_id = ? AND owner_id = ?"
            " AND sha256 = ?",
            (collection_id, owner_id, digest),
        )
        if existing and existing["status"] == "failed":  # the user is trying again (D-082)
            self._end(
                existing["id"], {"status": "queued", "attempts": 0, "error": None},
                {"status": "processing", "error": None},
            )  # fmt: skip
            return UploadResult(existing["id"], "queued", checked.kind, checked.notes)
        if existing:
            return UploadResult(existing["id"], "duplicate", checked.kind, checked.notes)
        count = self.db.one(
            "SELECT COUNT(*) AS n FROM documents WHERE collection_id = ? AND owner_id = ?",
            (collection_id, owner_id),
        )["n"]
        if count >= self.s.max_docs_per_collection:
            raise UploadRejectedError("too_many_documents", "collection document limit reached")
        stored = self.files.save(owner_id, collection_id, data)
        doc_id = uuid.uuid4().hex
        display_name = Path(filename).name[:255] or "upload"
        report = {"validation_notes": checked.notes, "pages": checked.page_count}
        t = now()
        try:
            with self.db.tx() as con:
                # Checked again inside the write lock: another upload may have finished since
                # the checks above (D-079). Either way the file saved above is removed.
                raced = con.execute(
                    "SELECT id FROM documents WHERE collection_id = ? AND owner_id = ?"
                    " AND sha256 = ?",
                    (collection_id, owner_id, digest),
                ).fetchone()
                if raced:
                    raise _DuplicateUploadError(raced["id"])
                held = con.execute(
                    "SELECT COUNT(*) AS n FROM documents WHERE collection_id = ? AND owner_id = ?",
                    (collection_id, owner_id),
                ).fetchone()["n"]
                if held >= self.s.max_docs_per_collection:
                    raise UploadRejectedError(
                        "too_many_documents", "collection document limit reached"
                    )
                con.execute(
                    "INSERT INTO documents (id, owner_id, collection_id, file_name, stored_name,"
                    " sha256, kind, size_bytes, status, parse_report, created_at, updated_at)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'processing', ?, ?, ?)",
                    (
                        doc_id,
                        owner_id,
                        collection_id,
                        display_name,
                        stored,
                        digest,
                        checked.kind,
                        checked.size_bytes,
                        dumps(report),
                        t,
                        t,
                    ),
                )
                con.execute(
                    "INSERT INTO jobs (document_id, owner_id, collection_id, status, step,"
                    " updated_at) VALUES (?, ?, ?, 'queued', 'pending', ?)",
                    (doc_id, owner_id, collection_id, t),
                )
        except _DuplicateUploadError as dup:
            self.files.delete(owner_id, collection_id, stored)
            return UploadResult(dup.document_id, "duplicate", checked.kind, checked.notes)
        except BaseException:
            self.files.delete(owner_id, collection_id, stored)
            raise
        return UploadResult(doc_id, "queued", checked.kind, checked.notes)

    # ------------------------------------------------------------------------- jobs
    def _set_job(self, doc_id: str, **fields) -> None:
        sets = ", ".join(f"{k} = ?" for k in fields)
        with self.db.tx() as con:
            con.execute(
                f"UPDATE jobs SET {sets}, updated_at = ? WHERE document_id = ?",
                (*fields.values(), now(), doc_id),
            )

    def _set_doc(self, doc_id: str, **fields) -> None:
        sets = ", ".join(f"{k} = ?" for k in fields)
        with self.db.tx() as con:
            con.execute(
                f"UPDATE documents SET {sets}, updated_at = ? WHERE id = ?",
                (*fields.values(), now(), doc_id),
            )

    def _end(self, doc_id: str, job: dict, doc: dict) -> None:
        """The job's and the document's status in one transaction, so a stop in between can
        never leave a finished job with a document that is still "processing" (D-082)."""
        t = now()
        with self.db.tx() as con:
            for table, key, fields in (("jobs", "document_id", job), ("documents", "id", doc)):
                sets = ", ".join(f"{k} = ?" for k in fields)
                con.execute(
                    f"UPDATE {table} SET {sets}, updated_at = ? WHERE {key} = ?",
                    (*fields.values(), t, doc_id),
                )

    def _load_chunks(self, doc_id: str) -> list[Chunk]:
        rows = self.db.query(
            "SELECT * FROM chunks WHERE document_id = ? ORDER BY chunk_index", (doc_id,)
        )
        return [
            Chunk(
                r["id"],
                doc_id,
                r["chunk_index"],
                r["text"],
                r["embed_text"],
                r["kind"],
                tuple(json.loads(r["section_path"])),
                r["page"],
                r["line_start"],
                r["line_end"],
                r["token_count"],
            )
            for r in rows
        ]

    def run_job(self, document_id: str) -> str:
        """Run (or resume) one document's job. Returns the document status."""
        with self._doc_lock(document_id):
            return self._run_job(document_id)

    def _run_job(self, document_id: str) -> str:
        doc = self.db.one("SELECT * FROM documents WHERE id = ?", (document_id,))
        job = self.db.one("SELECT * FROM jobs WHERE document_id = ?", (document_id,))
        if doc is None or job is None:
            raise NotFoundError("document not found")
        if job["status"] == "done":
            return doc["status"]
        if job["attempts"] >= self.s.max_job_attempts:
            if doc["status"] not in ("ready", "failed"):
                # The process died during the last allowed attempt, so nothing ended the job
                # (review of group 8.1): end it now instead of leaving "processing" forever.
                message = (
                    "processing stopped too many times; delete the document and upload it again"
                )
                failed = {"status": "failed", "error": message}
                self._end(document_id, failed, failed)
                return "failed"
            return doc["status"]
        self._set_job(document_id, status="running", attempts=job["attempts"] + 1, error=None)
        self._set_doc(document_id, status="processing", error=None)
        step = job["step"]
        try:  # everything from here on ends the job as done or failed, never stuck (D-075)
            report = json.loads(doc["parse_report"] or "{}")
            owner, cid = doc["owner_id"], doc["collection_id"]
            if STEPS.index(step) < STEPS.index("chunked"):
                chunks, title = self._step_parse_chunk(doc, report)
                step = self._done(document_id, "chunked")
            else:
                chunks, title = self._load_chunks(document_id), doc["title"] or doc["file_name"]
            if STEPS.index(step) < STEPS.index("embedded"):
                vecs = self.embedder.embed_documents([c.embed_text for c in chunks])
                self.vectors.upsert(
                    cid,
                    [c.chunk_id for c in chunks],
                    vecs,
                    [self._vector_meta(doc, c) for c in chunks],
                )
                step = self._done(document_id, "embedded")
            if STEPS.index(step) < STEPS.index("indexed"):
                with self.db.tx() as con:
                    con.execute("DELETE FROM chunks_fts WHERE document_id = ?", (document_id,))
                    con.executemany(
                        "INSERT INTO chunks_fts (text, chunk_id, owner_id, collection_id,"
                        " document_id) VALUES (?, ?, ?, ?, ?)",
                        [(c.embed_text, c.chunk_id, owner, cid, document_id) for c in chunks],
                    )
                step = self._done(document_id, "indexed")
            report["chunks"] = len(chunks)
        except Exception as exc:
            log.exception("job for document %s failed at step after '%s'", document_id, step)
            message = redact(f"{type(exc).__name__}: {exc}")[:500]
            failed = {"status": "failed", "error": message}
            self._end(document_id, failed, failed)
            return "failed"
        # Indexed means searchable: the document is ready even if its summary isn't (D-034).
        ready = {"status": "ready", "parse_report": dumps(report)}
        if STEPS.index(step) >= STEPS.index("summarized"):
            self._end(document_id, {"status": "done"}, ready)
            return "ready"
        if not self.auto_summarize:  # D-066: nothing is sent; the Summarize button asks
            ready |= {
                "summary_status": "skipped",  # the documents CHECK allows no new status
                "summary_error": "not requested",
                "summary_next_at": None,
            }
            self._end(document_id, {"status": "done"}, ready)
            return "ready"
        ready |= {"summary_status": "pending", "summary_next_at": self._now()}
        self._end(document_id, {"status": "done"}, ready)
        self.summarize_now(document_id, title=title, chunks=chunks)
        return "ready"

    # ------------------------------------------------------------------- summaries
    def _summary_estimate(self, chunks: list[Chunk]) -> int:
        batches = len(plan_batches(chunks, self.s.max_summary_map_calls, DEFAULT_BATCH_TOKENS))
        return batches + (1 if batches > 1 else 0)

    def summary_estimate(self, owner_id: str, document_id: str) -> int:
        """Requests one summary attempt of this document sends at most (retries not counted)."""
        self._document(owner_id, document_id)
        return self._summary_estimate(self._load_chunks(document_id))

    def _budget_allows(self, estimate: int) -> bool:
        assert self.llm is not None
        model = self.llm.model_for("summarizer")
        remaining = self.llm.daily_budget(model) - self.llm.requests_today(model)  # this key
        return remaining - estimate >= self.s.summary_budget_reserve

    def summarize_now(
        self, document_id: str, title: str | None = None, chunks: list[Chunk] | None = None
    ) -> str:
        with self._doc_lock(document_id):
            return self._summarize_now(document_id, title, chunks)

    def _summarize_now(
        self, document_id: str, title: str | None = None, chunks: list[Chunk] | None = None
    ) -> str:
        """Try one document's summary now. Never raises; returns the new summary status.

        - success: "done" (job step becomes "summarized")
        - transient failure: "pending", retried later with exponential backoff
        - after max_summary_attempts failures: "failed" (manual retry only)
        - not enough daily budget, or the provider circuit is open: "pending" without
          counting an attempt, and nothing is sent
        """
        doc = self.db.one("SELECT * FROM documents WHERE id = ?", (document_id,))
        if doc is None:
            raise NotFoundError("document not found")
        if self.llm is None:
            self._set_doc(document_id, summary_status="skipped", summary_next_at=None)
            return "skipped"
        chunks = chunks if chunks is not None else self._load_chunks(document_id)
        title = title or doc["title"] or doc["file_name"]
        if not self._budget_allows(self._summary_estimate(chunks)):
            self._set_doc(
                document_id,
                summary_error="waiting for daily budget",
                summary_next_at=next_pacific_midnight(self._now()),
            )
            return "pending"
        try:
            fields = self._step_summarize(doc, title, chunks)
        except (BudgetExceededError, ProviderUnavailableError) as exc:  # nothing was sent
            retry_at = (
                next_pacific_midnight(self._now())
                if isinstance(exc, BudgetExceededError)
                else self._now() + self.s.summary_retry_delay_seconds
            )
            self._set_doc(document_id, summary_error=_short(exc), summary_next_at=retry_at)
            return "pending"
        except Exception as exc:
            attempts = doc["summary_attempts"] + 1
            failed = attempts >= self.s.max_summary_attempts
            delay = min(self.s.summary_retry_delay_seconds * 2 ** (attempts - 1), 24 * 3600)
            log.warning("summary of %s failed (attempt %d): %s", document_id, attempts, exc)
            self._set_doc(
                document_id,
                summary_status="failed" if failed else "pending",
                summary_error=_short(exc),
                summary_attempts=attempts,
                summary_next_at=None if failed else self._now() + delay,
            )
            return "failed" if failed else "pending"
        report = json.loads(doc["parse_report"] or "{}")
        report.update(fields)
        self._set_doc(
            document_id,
            parse_report=dumps(report),
            summary_status="done",
            summary_error=None,
            summary_next_at=None,
        )
        self._done(document_id, "summarized")
        return "done"

    def run_due_summaries(self) -> dict[str, str]:
        """Automatic retry: summaries whose retry time has come, oldest first.

        Stops early when the budget or the provider says "not now", so an outage or a
        nearly used-up day costs nothing more.
        """
        rows = self.db.query(
            "SELECT id FROM documents WHERE status = 'ready' AND summary_status = 'pending'"
            " AND (summary_next_at IS NULL OR summary_next_at <= ?) ORDER BY summary_next_at",
            (self._now(),),
        )
        results: dict[str, str] = {}
        for r in rows:
            results[r["id"]] = self.summarize_now(r["id"])
            after = self.db.one("SELECT summary_error FROM documents WHERE id = ?", (r["id"],))
            if results[r["id"]] != "done" and after and _is_wait(after["summary_error"]):
                break
        return results

    def retry_summary(self, owner_id: str, document_id: str) -> str:
        """Manual retry: resets the attempt count. Still respects the daily budget."""
        doc = self._document(owner_id, document_id)
        if doc["status"] != "ready":
            raise DocumentNotReadyError("document is not indexed yet")
        self._set_doc(document_id, summary_status="pending", summary_attempts=0)
        return self.summarize_now(document_id)

    def _done(self, document_id: str, step: str) -> str:
        self._set_job(document_id, step=step)
        if self.after_step:
            self.after_step(document_id, step)
        return step

    def _step_parse_chunk(self, doc, report: dict) -> tuple[list[Chunk], str]:
        path = self.files.path(doc["owner_id"], doc["collection_id"], doc["stored_name"])
        parsed = parse_with_timeout(path, doc["kind"], self.s.parse_timeout_seconds)
        title = parsed.title
        if not title or title == doc["stored_name"]:  # no title: never the random stored name
            title = Path(doc["file_name"]).stem or doc["file_name"]
        chunks = self.chunker.chunk(doc["id"], title, parsed.blocks)
        report.update(
            {
                "kind": parsed.kind,
                "title": title,
                "pages": parsed.page_count,
                "empty_pages": parsed.empty_pages,
                "tables": parsed.table_count,
                "headings": parsed.heading_count,
                "blocks": len(parsed.blocks),
                "chunks": len(chunks),
                "max_chunk_tokens": max((c.token_count for c in chunks), default=0),
                "warnings": parsed.warnings,
            }
        )
        if not chunks:
            raise ValueError("no extractable text in this document")
        with self.db.tx() as con:
            con.execute("DELETE FROM chunks WHERE document_id = ?", (doc["id"],))
            con.executemany(
                "INSERT INTO chunks (id, owner_id, collection_id, document_id, file_name,"
                " chunk_index, text, embed_text, kind, section_path, page, line_start, line_end,"
                " token_count) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        c.chunk_id,
                        doc["owner_id"],
                        doc["collection_id"],
                        doc["id"],
                        doc["file_name"],
                        c.chunk_index,
                        c.text,
                        c.embed_text,
                        c.kind,
                        json.dumps(list(c.section_path)),
                        c.page,
                        c.line_start,
                        c.line_end,
                        c.token_count,
                    )
                    for c in chunks
                ],
            )
            con.execute(
                "UPDATE documents SET title = ?, parse_report = ? WHERE id = ?",
                (title, dumps(report), doc["id"]),
            )
        return chunks, title

    def _step_summarize(self, doc, title: str, chunks: list[Chunk]) -> dict:
        if self.llm is None:
            return {"summary_sentences": 0, "summary_skipped": "no LLM client configured"}
        result = summarize_document(
            self.llm, title, doc["kind"], chunks, self.s.max_summary_map_calls
        )
        if not result.sentences:  # a failed attempt, so Summarize stays available (D-082)
            raise ValueError("the model gave no usable summary sentences")
        with self.db.tx() as con:
            con.execute("DELETE FROM summary_sentences WHERE document_id = ?", (doc["id"],))
            con.execute("DELETE FROM summaries WHERE document_id = ?", (doc["id"],))
            con.execute(
                "INSERT INTO summaries (document_id, owner_id, collection_id, llm_calls,"
                " created_at) VALUES (?, ?, ?, ?, ?)",
                (doc["id"], doc["owner_id"], doc["collection_id"], result.llm_calls, now()),
            )
            con.executemany(
                "INSERT INTO summary_sentences (document_id, owner_id, collection_id, idx, text,"
                " locators) VALUES (?, ?, ?, ?, ?, ?)",
                [
                    (doc["id"], doc["owner_id"], doc["collection_id"], i, text, dumps(locs))
                    for i, (text, locs) in enumerate(result.sentences)
                ],
            )
        return {
            "summary_sentences": len(result.sentences),
            "summary_llm_requests": result.llm_calls,
            "summary_llm_steps": result.llm_steps,
        }

    @staticmethod
    def _vector_meta(doc, c: Chunk) -> dict:
        meta = {
            "owner_id": doc["owner_id"],
            "collection_id": doc["collection_id"],
            "document_id": doc["id"],
            "file_name": doc["file_name"],
            "chunk_index": c.chunk_index,
            "section": c.section,
        }
        for key in ("page", "line_start", "line_end"):
            value = getattr(c, key)
            if value is not None:
                meta[key] = value
        return meta

    def recover(self) -> int:
        """After a crash: jobs left 'running' go back to 'queued', and so do ended jobs whose
        document still says 'processing' (left by versions before D-082). Returns how many."""
        rows = self.db.query("SELECT document_id FROM jobs WHERE status = 'running'")
        for r in rows:
            self._set_job(r["document_id"], status="queued")
        ended = self.db.query(
            "SELECT j.document_id FROM jobs j JOIN documents d ON d.id = j.document_id"
            " WHERE j.status IN ('done', 'failed') AND d.status = 'processing'"
        )
        for r in ended:
            self._set_job(r["document_id"], status="queued", attempts=0)
        return len(rows) + len(ended)

    def retry(self, owner_id: str, document_id: str) -> str:
        self._document(owner_id, document_id)
        self._set_job(document_id, status="queued", attempts=0)
        return self.run_job(document_id)

    def process_pending(self) -> dict[str, str]:
        """Run queued/failed jobs, then any summaries whose automatic retry is due."""
        rows = self.db.query(
            "SELECT document_id FROM jobs WHERE status IN ('queued', 'failed') ORDER BY updated_at"
        )
        results = {r["document_id"]: self.run_job(r["document_id"]) for r in rows}
        self.run_due_summaries()
        return results

    def submit(self, document_id: str) -> Future:
        """Run a job in the background (one worker thread; jobs run one at a time)."""
        if self._runner is None:
            self._runner = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ingest")
        return self._runner.submit(self.run_job, document_id)

    # ---------------------------------------------------------------- list / report
    def _document(self, owner_id: str, document_id: str):
        row = self.db.one(
            "SELECT * FROM documents WHERE id = ? AND owner_id = ?", (document_id, owner_id)
        )
        if row is None:
            raise NotFoundError("document not found")
        return row

    def list_documents(self, owner_id: str, collection_id: str) -> list[dict]:
        self._collection(owner_id, collection_id)
        rows = self.db.query(
            "SELECT d.id, d.file_name, d.kind, d.status, d.error, d.size_bytes, d.title,"
            " d.summary_status,"
            " (SELECT COUNT(*) FROM chunks c WHERE c.document_id = d.id) AS chunks"
            " FROM documents d WHERE d.owner_id = ? AND d.collection_id = ? ORDER BY d.created_at",
            (owner_id, collection_id),
        )
        return [dict(r) for r in rows]

    def parse_report(self, owner_id: str, document_id: str) -> dict:
        doc = self._document(owner_id, document_id)
        job = self.db.one("SELECT step, attempts FROM jobs WHERE document_id = ?", (document_id,))
        report = json.loads(doc["parse_report"] or "{}")
        report.update(
            {
                "file_name": doc["file_name"],
                "status": doc["status"],
                "error": doc["error"],
                "summary_status": doc["summary_status"],
                "summary_error": doc["summary_error"],
                "summary_attempts": doc["summary_attempts"],
                "summary_next_at": doc["summary_next_at"],
                "step": job["step"] if job else None,
                "attempts": job["attempts"] if job else None,
            }
        )
        return report

    def collection_of(self, owner_id: str, document_id: str) -> str:
        """The id of the collection a document of this owner is in (NotFoundError otherwise)."""
        return self._document(owner_id, document_id)["collection_id"]

    def summary(self, owner_id: str, document_id: str) -> list[tuple[str, list[dict]]]:
        self._document(owner_id, document_id)
        rows = self.db.query(
            "SELECT text, locators FROM summary_sentences WHERE document_id = ? AND owner_id = ?"
            " ORDER BY idx",
            (document_id, owner_id),
        )
        return [(r["text"], json.loads(r["locators"])) for r in rows]

    # ----------------------------------------------------------------------- delete
    def delete_document(self, owner_id: str, document_id: str) -> None:
        """Remove the file, chunks, vectors, keyword rows, summary and job (rule 21). Waits for
        a running job or summary of this document to finish first."""
        with self._doc_lock(document_id):
            self._delete_document(owner_id, document_id)
        with self._doc_locks_guard:
            self._doc_locks.pop(document_id, None)

    def _delete_document(self, owner_id: str, document_id: str) -> None:
        doc = self._document(owner_id, document_id)
        cid = doc["collection_id"]
        self.vectors.delete_document(owner_id, cid, document_id)
        # The file goes before the rows: if this fails, the document is still listed and the
        # delete can be run again (D-082).
        self.files.delete(owner_id, cid, doc["stored_name"])
        with self.db.tx() as con:
            con.execute(
                "DELETE FROM chunks_fts WHERE document_id = ? AND owner_id = ?",
                (document_id, owner_id),
            )
            for table in ("summary_sentences", "summaries", "chunks", "jobs"):
                con.execute(
                    f"DELETE FROM {table} WHERE document_id = ? AND owner_id = ?",
                    (document_id, owner_id),
                )
            con.execute(
                "DELETE FROM documents WHERE id = ? AND owner_id = ?", (document_id, owner_id)
            )

    # ------------------------------------------------- minimal search (for tests/demo)
    def vector_search(
        self, owner_id: str, collection_id: str, query: str, k: int = 5
    ) -> list[tuple[str, float]]:
        self._collection(owner_id, collection_id)
        return self.vectors.query(owner_id, collection_id, self.embedder.embed_query(query), k)

    def keyword_search(
        self, owner_id: str, collection_id: str, query: str, k: int = 5
    ) -> list[tuple[str, float]]:
        self._collection(owner_id, collection_id)
        return self.db.keyword_search(owner_id, collection_id, query, k)


def _short(exc: Exception) -> str:
    return redact(f"{type(exc).__name__}: {exc}")[:500]


def _is_wait(error: str | None) -> bool:
    """True for 'not now' outcomes where nothing was sent (budget, open circuit)."""
    return bool(error) and (
        error == "waiting for daily budget"
        or error.startswith(("BudgetExceededError", "ProviderUnavailableError"))
    )


def next_pacific_midnight(ts: float) -> float:
    """Unix time of the next midnight in Pacific time, when the daily quota resets."""
    local = datetime.fromtimestamp(ts, PACIFIC)
    midnight = datetime.combine(local.date() + timedelta(days=1), datetime.min.time(), PACIFIC)
    return midnight.timestamp() + 60


def build_service(
    settings: Settings, with_llm: bool = True, auto_summarize: bool = True, llm=None
) -> IngestionService:
    """The real wiring: SQLite + Chroma + files under settings.storage_dir, BGE, Gemini."""
    from app.ingestion.chunk import get_tokenizer
    from app.ingestion.embed import BgeEmbedder
    from app.llm import get_llm_client
    from app.storage.vectors import ChromaStore

    root = settings.storage_dir
    return IngestionService(
        settings,
        Database(root / "app.sqlite"),
        ChromaStore(root / "chroma"),
        FileStore(root / "files"),
        BgeEmbedder(settings.embedding_model),
        get_tokenizer(settings.embedding_model),
        (llm or get_llm_client()) if with_llm else None,
        auto_summarize=auto_summarize,
    )
