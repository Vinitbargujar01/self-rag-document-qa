"""The API key the app sends requests with (Phase 6, D-066).

Source order: a key entered in the UI, then the environment key (GOOGLE_API_KEY, loaded only
through `uv run --env-file .env`), then none. The key lives only in this process's memory: it
is never written to disk, the database, a log, the trace or a response. Everything outside
this module sees only its key id (the first 16 hex characters of its SHA-256).

A key change is refused while LLM work holds the key (`hold()`), so one question or one
summary always runs on one key.
"""

from __future__ import annotations

import hashlib
import logging
import os
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass

from pydantic import SecretStr

KEY_ID_CHARS = 16
MASK = "***"

_secrets: set[str] = set()  # every key this process has seen, for redaction
_secrets_lock = threading.Lock()


def key_id(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()[:KEY_ID_CHARS]


def _remember(key: str) -> None:
    with _secrets_lock:
        _secrets.add(key)


def remember(key: str) -> None:
    """Register a submitted key for redaction before anything else sees it."""
    key = (key or "").strip()
    if key:
        _remember(key)


def redact(text: str) -> str:
    """Replace every key this process has seen with ***."""
    with _secrets_lock:
        known = sorted(_secrets, key=len, reverse=True)
    for secret in known:
        if secret and secret in text:
            text = text.replace(secret, MASK)
    return text


def clean_record(record: logging.LogRecord, clean: Callable[[str], str]) -> None:
    """Cleans a log record's message. The arguments are cleaned one by one and kept, because
    uvicorn's access formatter reads them (D-082); if that is not enough to clean the whole
    message, the message is replaced and the arguments are dropped."""
    message = record.getMessage()
    cleaned = clean(message)
    if cleaned == message:
        return
    if isinstance(record.args, tuple):
        args = record.args
        record.args = tuple(clean(a) if isinstance(a, str) else a for a in args)
        if record.getMessage() == cleaned:
            return
    record.msg, record.args = cleaned, None


class RedactingFilter(logging.Filter):
    """A logging filter that removes known keys from a record's final message."""

    def filter(self, record: logging.LogRecord) -> bool:
        clean_record(record, redact)
        if record.exc_info:  # tracebacks too (review fix 3)
            record.exc_text = redact(logging.Formatter().formatException(record.exc_info))
            record.exc_info = None
        elif record.exc_text:
            record.exc_text = redact(record.exc_text)
        return True


class KeyBusyError(RuntimeError):
    """A question or summary is running; the key cannot change until it ends."""


@dataclass(frozen=True)
class ActiveKey:
    secret: SecretStr | None
    key_id: str | None
    source: str  # "ui" | "env" | "none"
    counter: str | None  # None = the environment key's counter (the old usage table)


def _env_key() -> str | None:
    return os.environ.get("GOOGLE_API_KEY") or None


class ApiKeys:
    def __init__(self, env: Callable[[], str | None] = _env_key) -> None:
        self._env = env
        self._ui: SecretStr | None = None
        self._lock = threading.Lock()
        self._holds = 0

    def _env_secret(self) -> str | None:
        value = (self._env() or "").strip() or None
        if value:
            _remember(value)
        return value

    def set(self, key: str) -> str:
        """Use this key from the next call on; returns its key id. The caller checks the key
        first (`check_key`)."""
        key = (key or "").strip()
        if not key:
            raise ValueError("the API key is empty")
        _remember(key)
        with self._lock:
            if self._holds:
                raise KeyBusyError("a question or summary is running; try again in a moment")
            self._ui = SecretStr(key)
        return key_id(key)

    def clear(self) -> None:
        """Drop the UI key: back to the environment key, or none."""
        with self._lock:
            if self._holds:
                raise KeyBusyError("a question or summary is running; try again in a moment")
            self._ui = None

    def current(self) -> ActiveKey:
        with self._lock:
            ui = self._ui
        env = self._env_secret()
        if ui is not None:
            value = ui.get_secret_value()
            counter = None if value == env else key_id(value)
            return ActiveKey(ui, key_id(value), "ui", counter)
        if env:
            return ActiveKey(SecretStr(env), key_id(env), "env", None)
        return ActiveKey(None, None, "none", None)

    def status(self) -> dict:
        active = self.current()
        return {"source": active.source, "key_id": active.key_id}

    @contextmanager
    def hold(self) -> Iterator[None]:
        """Keep the key fixed while a question or summary runs."""
        with self._lock:
            self._holds += 1
        try:
            yield
        finally:
            with self._lock:
                self._holds -= 1

    @property
    def busy(self) -> bool:
        with self._lock:
            return self._holds > 0


# ------------------------------------------------------------------ key check

ModelLister = Callable[[str], list[str]]  # key -> model names that support generateContent


@dataclass(frozen=True)
class KeyCheck:
    ok: bool
    message: str
    missing_models: list[str]


KEY_CHECK_TIMEOUT_MS = 15_000  # a key check never hangs the panel


def google_lister(key: str) -> list[str]:
    """Google's model listing with this key (no generation request; scripts/list_models.py)."""
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=KEY_CHECK_TIMEOUT_MS))
    out = []
    for model in client.models.list():
        if "generateContent" in (model.supported_actions or []):
            out.append((model.name or "").removeprefix("models/"))
    return out


def check_key(key: str, settings, lister: ModelLister = google_lister) -> KeyCheck:
    """Is this key usable for every configured model? Never raises; the message never
    contains the key."""
    from app.config import ROLE_MODEL_FIELDS
    from app.llm import provider_error

    key = (key or "").strip()
    if not key:
        return KeyCheck(False, "the API key is empty", [])
    _remember(key)
    try:
        available = set(lister(key))
    except Exception as exc:  # noqa: BLE001 - reported to the owner, never raised
        return KeyCheck(False, redact(provider_error(exc)), [])
    wanted = sorted({getattr(settings, f) for f in ROLE_MODEL_FIELDS})
    missing = [m for m in wanted if m not in available]
    if missing:
        return KeyCheck(False, f"this key cannot use: {', '.join(missing)}", missing)
    return KeyCheck(True, "key works for every configured model", [])
