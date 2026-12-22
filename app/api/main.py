"""The HTTP API (Phase 6, D-066).

Started by `scripts/run_app.sh` (uvicorn, factory `create_from_env`, bound to 127.0.0.1); it
sends no request until a question is asked or a summary is requested.

Only the app's own UI may call it: every request carries the per-run token from
`<storage_dir>/.token` in `X-SelfRAG-Token`, the Host header must be 127.0.0.1 or localhost,
and no cross-origin request is allowed. The owner id comes from settings, never from a request.
A question streams Server-Sent Events: `trace` per graph node, then `answer` after the
exchange is stored (SPEC.md:42); a failure after streaming began is an `error` event and
nothing is stored.
"""

from __future__ import annotations

import dataclasses
import hmac
import json
import logging
import os
import re
import secrets
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel
from starlette.middleware.trustedhost import TrustedHostMiddleware

from app.chat import DocumentNotInCollectionError
from app.config import PROJECT_ROOT, Settings, get_settings
from app.ingestion.embed import ModelsMissingError, ensure_local_models
from app.ingestion.service import (
    CollectionNeedsReindexError,
    DocumentNotReadyError,
    DuplicateCollectionError,
    NotFoundError,
)
from app.ingestion.validate import UploadRejectedError
from app.keys import KeyBusyError, KeyCheck, RedactingFilter, check_key, redact, remember
from app.llm import BudgetExceededError, NoApiKeyError, ProviderRequestError, RateLimitedError
from app.quickcheck import quick_check_estimate, run_quick_check
from app.storage.chats import ConversationNotFoundError
from app.wiring import AppServices, build_app_services

log = logging.getLogger(__name__)

TOKEN_HEADER = "X-SelfRAG-Token"
ALLOWED_HOSTS = ["127.0.0.1", "localhost"]
KeyChecker = Callable[[str, Settings], KeyCheck]
APP_ROLES = ("analyze", "condense", "isrel", "generator", "issup", "isuse", "rewrite",
             "splitter", "summarizer")  # fmt: skip  # the roles the app's calls use

ERROR_STATUS: list[tuple[type[BaseException], int]] = [
    (NotFoundError, 404),
    (ConversationNotFoundError, 404),
    (DocumentNotInCollectionError, 422),
    (UploadRejectedError, 422),
    (CollectionNeedsReindexError, 409),
    (DuplicateCollectionError, 409),
    (DocumentNotReadyError, 409),
    (KeyBusyError, 409),
    (NoApiKeyError, 428),
    (BudgetExceededError, 429),
    (RateLimitedError, 503),  # includes ProviderUnavailableError
    (ProviderRequestError, 502),  # Google refused the request; its own code is in the body
]


def status_for(exc: BaseException) -> int:
    for cls, code in ERROR_STATUS:
        if isinstance(exc, cls):
            return code
    return 500


def error_body(exc: BaseException) -> dict:
    body = {"error": type(exc).__name__, "message": redact(str(exc))[:500]}
    if getattr(exc, "provider_status", None) is not None:
        body["provider_status"] = exc.provider_status
    return body


class NewCollection(BaseModel):
    name: str


class NewConversation(BaseModel):
    first_question: str


class FeedbackIn(BaseModel):
    """A thumbs up or down on an answer; null clears it (Phase 8, D-075). The field is required."""

    value: Literal["up", "down"] | None


class Question(BaseModel):
    question: str
    doc_ids: list[str] | None = None


class KeyIn(BaseModel):
    key: str


def sse(event: str, data: dict) -> str:
    # ASCII only: a raw U+2028, U+2029 or U+0085 is a line break for the reader (D-082)
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def create_app(
    services: AppServices, token: str, *, key_checker: KeyChecker = check_key
) -> FastAPI:
    settings, keys, ingestion, chats = (
        services.settings, services.keys, services.ingestion, services.chats
    )  # fmt: skip
    owner = settings.default_owner_id

    def require_token(request: Request) -> None:
        sent = request.headers.get(TOKEN_HEADER, "")
        if not hmac.compare_digest(sent.encode(), token.encode()):
            raise HTTPException(status_code=403, detail="missing or wrong app token")

    app = FastAPI(
        title="Self-RAG",
        dependencies=[Depends(require_token)],
        docs_url=None,  # nothing answers without the token (review fix 6)
        redoc_url=None,
        openapi_url=None,
    )
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=ALLOWED_HOSTS)

    for cls, _ in ERROR_STATUS + [(Exception, 500)]:

        @app.exception_handler(cls)
        async def _handle(request: Request, exc: Exception) -> JSONResponse:
            code = status_for(exc)
            if code == 500:
                log.exception("unexpected error: %s", redact(str(exc)))
            return JSONResponse(error_body(exc), status_code=code)

    @app.exception_handler(RequestValidationError)
    async def _invalid(request: Request, exc: RequestValidationError) -> JSONResponse:
        # never echo the request body: it may hold a key (D-066)
        fields = [{"loc": list(e.get("loc", ())), "msg": e.get("msg", "")} for e in exc.errors()]
        return JSONResponse(
            {"error": "RequestValidationError", "message": "invalid request", "fields": fields},
            status_code=422,
        )

    def clean_question(text: str) -> str:
        """Refuse an empty or overlong question before any model call (D-079)."""
        text = text.strip()
        if not text or len(text) > settings.max_question_chars:
            raise HTTPException(
                status_code=422,
                detail=f"A question needs 1 to {settings.max_question_chars} characters.",
            )
        return text

    def need_key() -> None:
        if keys.current().secret is None:
            raise NoApiKeyError("no API key: add one in the key panel (nothing was sent)")

    # ------------------------------------------------------------------ status and key
    @app.get("/health")
    def health() -> dict:
        return {"ok": True, "key": keys.status()}

    @app.get("/settings/api-key")
    def get_key() -> dict:
        return keys.status()

    @app.put("/settings/api-key")
    def put_key(body: KeyIn):
        if keys.busy:
            raise KeyBusyError("a question or summary is running; try again in a moment")
        if len(body.key.strip()) < settings.min_credential_chars:  # a typo, not a key (D-079)
            return JSONResponse(
                {"error": "KeyTooShort", "message": "this is too short to be an API key",
                 "missing_models": []},
                status_code=422,
            )  # fmt: skip
        remember(body.key)  # redacted everywhere from now on, even if the check fails
        result = key_checker(body.key, settings)
        if not result.ok:
            return JSONResponse(
                {"error": "KeyCheckFailed", "message": redact(result.message),
                 "missing_models": result.missing_models},
                status_code=422,
            )  # fmt: skip
        keys.set(body.key)
        return keys.status()

    @app.delete("/settings/api-key")
    def delete_key() -> dict:
        keys.clear()
        return keys.status()

    @app.get("/usage")
    def usage() -> dict:
        active = keys.current()
        models = sorted({services.llm.model_for(r) for r in APP_ROLES})
        rows = []
        for model in models:
            used = (
                0
                if active.secret is None
                else services.llm.usage.requests_today(model, active.counter)
            )
            rows.append({"model": model, "requests_today": used,
                         "budget": services.llm.daily_budget(model)})  # fmt: skip
        return {"key": keys.status(), "models": rows}

    # ------------------------------------------------------------------ collections
    @app.get("/collections")
    def list_collections() -> list[dict]:
        return ingestion.list_collections(owner)

    @app.post("/collections")
    def create_collection(body: NewCollection) -> dict:
        name = body.name.strip()
        if not name:
            raise HTTPException(status_code=422, detail="the collection name is empty")
        return {"id": ingestion.create_collection(owner, name[:120]), "name": name[:120]}

    @app.get("/collections/{cid}/documents")
    def list_documents(cid: str) -> list[dict]:
        return ingestion.list_documents(owner, cid)

    @app.post("/collections/{cid}/documents")
    async def upload(cid: str, request: Request, filename: str = Query(..., max_length=255)):
        limit = settings.max_file_bytes
        declared = request.headers.get("content-length")
        if declared and declared.isdigit() and int(declared) > limit:
            raise HTTPException(status_code=413, detail=f"file larger than {limit} bytes")
        data = bytearray()
        async for part in request.stream():
            data += part
            if len(data) > limit:
                raise HTTPException(status_code=413, detail=f"file larger than {limit} bytes")
        from starlette.concurrency import run_in_threadpool

        result = await run_in_threadpool(ingestion.upload, owner, cid, filename, bytes(data))
        if result.status == "queued":
            ingestion.submit(result.document_id)
        return dataclasses.asdict(result)

    @app.get("/documents/{doc_id}/report")
    def report(doc_id: str) -> dict:
        return ingestion.parse_report(owner, doc_id)

    @app.delete("/documents/{doc_id}")
    def delete_document(doc_id: str) -> dict:
        return services.delete_document(owner, doc_id)

    @app.get("/documents/{doc_id}/summary-estimate")
    def summary_estimate(doc_id: str) -> dict:
        estimate = ingestion.summary_estimate(owner, doc_id)
        return {"estimate": estimate, "max_requests": estimate * (1 + settings.max_llm_retries)}

    @app.post("/documents/{doc_id}/summarize")
    def summarize(doc_id: str) -> dict:
        ingestion.parse_report(owner, doc_id)  # 404 for another owner's, before any check
        need_key()
        with keys.hold():
            return {"summary_status": ingestion.retry_summary(owner, doc_id)}

    # ------------------------------------------------------------------ chat
    @app.get("/collections/{cid}/conversations")
    def list_conversations(cid: str) -> list[dict]:
        ingestion.list_documents(owner, cid)  # 404 for an unknown or foreign collection
        return chats.store.list_conversations(owner, cid)

    @app.post("/collections/{cid}/conversations")
    def start_conversation(cid: str, body: NewConversation) -> dict:
        return {"id": chats.start(owner, cid, clean_question(body.first_question))}

    @app.get("/conversations/{conv_id}/messages")
    def messages(conv_id: str) -> list[dict]:
        return [dataclasses.asdict(t) for t in chats.store.turns(owner, conv_id)]

    @app.put("/messages/{message_id}/feedback")
    def set_feedback(message_id: str, body: FeedbackIn) -> dict:
        chats.store.set_feedback(owner, message_id, body.value)
        return {"id": message_id, "feedback": body.value}

    @app.get("/documents/{doc_id}/quick-check-estimate")
    def quick_check_estimate_for(doc_id: str) -> dict:
        ready = bool(ingestion.summary(owner, doc_id))  # 404 for a document that is not ours
        return {**quick_check_estimate(settings), "summary_ready": ready}

    @app.post("/documents/{doc_id}/quick-check")
    def quick_check(doc_id: str) -> dict:
        sentences = ingestion.summary(owner, doc_id)  # 404 before anything else (rule 20)
        need_key()  # 428: nothing is sent
        if not sentences:
            raise HTTPException(status_code=409, detail="Make the summary first")
        with services.quick_check_lock:  # one check per document at a time (D-076)
            if services.questions_running:
                raise HTTPException(
                    status_code=409,
                    detail=(
                        "A question is running. Wait for it to finish, then run the quick check."
                    ),
                )
            if doc_id in services.quick_check_running:
                raise HTTPException(
                    status_code=409, detail="A quick check of this document is already running."
                )
            services.quick_check_running.add(doc_id)
        try:
            with keys.hold():  # one key for the whole check
                rows = run_quick_check(
                    llm=services.llm,
                    graph=services.graph,
                    lookup=chats.lookup,
                    summary=" ".join(text for text, _ in sentences),
                    owner_id=owner,
                    collection_id=ingestion.collection_of(owner, doc_id),
                    document_id=doc_id,
                    n=settings.quick_check_questions,
                    deadline_s=settings.question_time_limit_seconds,
                    recursion_limit=settings.recursion_limit,
                )
        finally:
            with services.quick_check_lock:
                services.quick_check_running.discard(doc_id)
        return {"rows": rows}

    @app.post("/conversations/{conv_id}/ask")
    def ask(conv_id: str, body: Question):
        chats.store.conversation(owner, conv_id)  # 404 before anything else
        question = clean_question(body.question)
        need_key()
        with services.quick_check_lock:  # a question and a quick check never run together
            if services.quick_check_running:
                raise HTTPException(
                    status_code=409,
                    detail="A quick check is running. Wait for it to finish, then ask again.",
                )
            services.questions_running += 1
        stack = ExitStack()

        def question_done() -> None:
            with services.quick_check_lock:
                services.questions_running -= 1

        stack.callback(question_done)
        stack.enter_context(keys.hold())  # one key for the whole question
        events = chats.ask_stream(owner, conv_id, question, body.doc_ids)
        try:
            first = next(events)  # validation errors and a first-call failure become HTTP codes
        except BaseException:
            stack.close()
            raise
        return StreamingResponse(
            event_stream(first, events, stack.close), media_type="text/event-stream"
        )

    return app


def _events(first, events, release: Callable[[], None]) -> Iterator[str]:
    try:
        for kind, payload in _chain(first, events):
            if kind == "trace":
                yield sse("trace", payload)
            else:
                yield sse("answer", dataclasses.asdict(payload))
    except Exception as exc:  # noqa: BLE001 - streamed to the client, nothing stored
        log.warning("question failed: %s", redact(str(exc)))
        yield sse("error", {"status": status_for(exc), **error_body(exc)})
    finally:
        release()


def event_stream(first, events, release: Callable[[], None]) -> Iterator[str]:
    """The SSE body. Started here, so its `finally` (which releases the key) runs however the
    response ends: read to the end, closed, or dropped unread on a client disconnect (review
    fix 1: a generator that never started never runs its `finally`)."""
    inner = _events(first, events, release)
    head = next(inner)
    return _chain(head, inner)


def _chain(first, rest):
    yield first
    yield from rest


# ---------------------------------------------------------------------- real server


def write_token(folder: Path) -> str:
    """A fresh per-run token in <storage_dir>/.token, readable only by this user."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / ".token"
    token = secrets.token_urlsafe(32)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as fh:
        fh.write(token)
    os.chmod(path, 0o600)
    return token


def check_app_storage(settings: Settings) -> None:
    """The app never runs on the benchmark storage (D-066; review fix 4)."""
    if Path(settings.storage_dir).resolve() == (PROJECT_ROOT / "storage").resolve():
        raise RuntimeError(
            "the app must not use storage/ (the benchmark); set SELFRAG_STORAGE_DIR=appdata "
            "(seed it once with scripts/seed_app_storage.py) or start it with scripts/run_app.sh"
        )


_FILENAME_QUERY = re.compile(r"(filename=)[^\s&\"]+")


class FileNameFilter(logging.Filter):
    """An upload puts the file name in the URL's query, and the web server's access log prints
    the request line. This masks the value, so the server log never keeps the name of a file
    (rule 21: nothing about a deleted document stays behind)."""

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        clean = _FILENAME_QUERY.sub(r"\1***", message)
        if clean != message:
            record.msg, record.args = clean, None
        return True


def install_redaction() -> None:
    root = logging.getLogger()
    if not root.handlers:
        logging.basicConfig(level=logging.INFO)
    for name in ("", "uvicorn", "uvicorn.error", "uvicorn.access"):
        for handler in logging.getLogger(name).handlers:
            handler.addFilter(RedactingFilter())
            handler.addFilter(FileNameFilter())


def create_from_env() -> FastAPI:
    """uvicorn --factory entry point: real services from settings, a fresh token, and
    recovery of interrupted jobs. Sends no request (summaries only on request)."""
    settings = get_settings()
    try:  # a missing model is one plain line, not a stack trace from the first upload (D-075)
        ensure_local_models(settings.embedding_model)
    except ModelsMissingError as exc:
        raise SystemExit(str(exc)) from None
    install_redaction()
    check_app_storage(settings)
    services = build_app_services(settings)
    token = write_token(settings.storage_dir)
    recovered = services.ingestion.recover()
    queued = services.ingestion.db.query("SELECT document_id FROM jobs WHERE status = 'queued'")
    for row in queued:
        services.ingestion.submit(row["document_id"])
    log.info(
        "app ready: storage %s, %d jobs recovered, %d queued, key source %s",
        settings.storage_dir, recovered, len(queued), services.keys.status()["source"],
    )  # fmt: skip
    return create_app(services, token)
