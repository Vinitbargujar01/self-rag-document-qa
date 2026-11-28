"""Free-tier-safe LLM client (decisions D-004, D-021).

Every structured call goes through, in order:
1. the on-disk response cache: a hit spends no request;
2. the daily budget: stops at `daily_budget_fraction` of the model's requests/day;
3. the per-model limiter: requests/minute and input tokens/minute, sliding 60 s window;
4. a concurrency semaphore;
5. the provider call, retried with exponential backoff on rate-limit and server errors.
Every wait is reported as a WaitEvent so the trace can show when a rate limit slowed a request.
Every request sent, and every call the breaker or budget blocked, gets a row in `llm_attempts`
(D-036). That log only observes: `usage` stays the request counter and the budget's source.
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
import re
import sqlite3
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, Protocol, TypeVar
from zoneinfo import ZoneInfo

from pydantic import BaseModel

from app.config import Settings, get_settings

log = logging.getLogger(__name__)

Role = Literal[
    "analyze",
    "condense",
    "isrel",
    "generator",
    "issup",
    "isuse",
    "rewrite",
    "splitter",
    "summarizer",
    "judge",
]
Messages = list[tuple[str, str]]  # [("system" | "human", text), ...]
T = TypeVar("T", bound=BaseModel)
PACIFIC = ZoneInfo("America/Los_Angeles")


class BudgetExceededError(RuntimeError):
    """The daily request budget for a model is used up (resets at midnight Pacific)."""


class RateLimitedError(RuntimeError):
    """The provider kept refusing (rate limit or overload) after all retries."""


class ProviderUnavailableError(RateLimitedError):
    """The circuit breaker is open for this model: nothing was sent (no request spent)."""


class StructuredOutputError(ValueError):
    """The provider answered, but its structured output did not parse (a request was spent).
    Never retried and never opens the breaker; 4.2 runners record it as a result (D-052)."""


@dataclass
class WaitEvent:
    model: str
    reason: Literal["rpm", "tpm", "backoff"]
    seconds: float


@dataclass
class CallInfo:
    model: str
    cached: bool
    input_tokens: int = 0
    output_tokens: int = 0
    attempts: int = 0
    waits: list[WaitEvent] = field(default_factory=list)
    duration_ms: float = 0.0
    shadow_cost_usd: float = 0.0


class Clock(Protocol):
    def time(self) -> float: ...

    def sleep(self, seconds: float) -> None: ...


class RealClock:
    def time(self) -> float:
        return time.monotonic()

    def sleep(self, seconds: float) -> None:
        time.sleep(seconds)


def estimate_tokens(messages: Messages) -> int:
    """Pre-call estimate of input tokens: ~4 characters per token, plus a 20% margin."""
    chars = sum(len(text) for _, text in messages)
    return int(chars / 4 * 1.2) + 16


# --------------------------------------------------------------------------- limiter


class RateLimiter:
    """Sliding-window limiter for one model: requests/minute and input tokens/minute."""

    WINDOW = 60.0

    def __init__(self, model: str, rpm: int, tpm: int, clock: Clock) -> None:
        self.model, self.rpm, self.tpm, self.clock = model, rpm, tpm, clock
        self._events: deque[tuple[float, int]] = deque()
        self._lock = threading.Lock()

    def acquire(self, tokens: int) -> list[WaitEvent]:
        if tokens > self.tpm:
            raise ValueError(f"request of ~{tokens} tokens exceeds {self.model}'s {self.tpm} TPM")
        waits: list[WaitEvent] = []
        while True:
            with self._lock:
                now = self.clock.time()
                while self._events and now - self._events[0][0] >= self.WINDOW:
                    self._events.popleft()
                used = sum(t for _, t in self._events)
                if len(self._events) < self.rpm and used + tokens <= self.tpm:
                    self._events.append((now, tokens))
                    return waits
                if len(self._events) >= self.rpm:
                    reason: Literal["rpm", "tpm"] = "rpm"
                    wait = self.WINDOW - (now - self._events[0][0])
                else:
                    reason = "tpm"
                    # wait until enough old tokens leave the window
                    freed, wait = 0, 0.0
                    for ts, t in self._events:
                        freed += t
                        wait = self.WINDOW - (now - ts)
                        if used - freed + tokens <= self.tpm:
                            break
            wait = max(wait, 0.01)
            waits.append(WaitEvent(self.model, reason, wait))
            log.info("rate limit (%s) on %s: waiting %.1f s", reason, self.model, wait)
            self.clock.sleep(wait)

    def correct(self, estimated: int, actual: int) -> None:
        """Replace the newest estimate with the provider-reported input token count."""
        with self._lock:
            for i in range(len(self._events) - 1, -1, -1):
                ts, t = self._events[i]
                if t == estimated:
                    self._events[i] = (ts, actual)
                    return


# ----------------------------------------------------------------- budget and cache


class UsageStore:
    """SQLite: daily request counters per model, and the response cache."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._con = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._con.execute("PRAGMA journal_mode=WAL")
        self._lock = threading.Lock()
        self._con.executescript(
            """
            CREATE TABLE IF NOT EXISTS usage (
                day TEXT NOT NULL, model TEXT NOT NULL,
                requests INTEGER NOT NULL DEFAULT 0,
                input_tokens INTEGER NOT NULL DEFAULT 0,
                output_tokens INTEGER NOT NULL DEFAULT 0,
                cache_hits INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (day, model));
            CREATE TABLE IF NOT EXISTS llm_cache (
                key TEXT PRIMARY KEY, model TEXT NOT NULL, response TEXT NOT NULL,
                input_tokens INTEGER NOT NULL, output_tokens INTEGER NOT NULL,
                created_at REAL NOT NULL);
            CREATE TABLE IF NOT EXISTS llm_attempts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                call_id TEXT NOT NULL,
                attempt INTEGER NOT NULL,
                ts_utc TEXT NOT NULL, ts_pt TEXT NOT NULL, day_pt TEXT NOT NULL,
                model TEXT NOT NULL, label TEXT NOT NULL, output_mode TEXT NOT NULL,
                input_chars INTEGER NOT NULL,
                input_tokens INTEGER, output_tokens INTEGER,
                outcome TEXT NOT NULL CHECK (outcome IN ('ok', 'failed', 'blocked')),
                blocked TEXT CHECK (blocked IN ('circuit', 'budget')),
                sent INTEGER NOT NULL,
                status_code INTEGER,
                error TEXT,
                duration_ms INTEGER);
            CREATE INDEX IF NOT EXISTS llm_attempts_day ON llm_attempts (day_pt, model);
            """
        )

    @staticmethod
    def today(now: datetime | None = None) -> str:
        return (now or datetime.now(PACIFIC)).astimezone(PACIFIC).date().isoformat()

    def _bump(self, model: str, column: str, amount: int = 1) -> None:
        with self._lock:
            self._con.execute(
                f"INSERT INTO usage (day, model, {column}) VALUES (?, ?, ?) "
                f"ON CONFLICT (day, model) DO UPDATE SET {column} = {column} + excluded.{column}",
                (self.today(), model, amount),
            )

    def requests_today(self, model: str) -> int:
        with self._lock:
            row = self._con.execute(
                "SELECT requests FROM usage WHERE day = ? AND model = ?", (self.today(), model)
            ).fetchone()
        return row[0] if row else 0

    def record_request(self, model: str) -> None:
        self._bump(model, "requests")

    def record_tokens(self, model: str, input_tokens: int, output_tokens: int) -> None:
        self._bump(model, "input_tokens", input_tokens)
        self._bump(model, "output_tokens", output_tokens)

    def record_cache_hit(self, model: str) -> None:
        self._bump(model, "cache_hits")

    def usage_rows(self, day: str | None = None) -> list[tuple]:
        with self._lock:
            return self._con.execute(
                "SELECT day, model, requests, input_tokens, output_tokens, cache_hits FROM usage "
                "WHERE (? IS NULL OR day = ?) ORDER BY day, model",
                (day, day),
            ).fetchall()

    def record_attempt(self, **fields) -> None:
        """One row of the attempt log (D-036). Timestamps are wall-clock, UTC and Pacific."""
        now = datetime.now(UTC)
        fields.setdefault("ts_utc", now.isoformat(timespec="milliseconds"))
        fields.setdefault("ts_pt", now.astimezone(PACIFIC).isoformat(timespec="milliseconds"))
        fields.setdefault("day_pt", self.today(now))
        columns = ", ".join(fields)
        marks = ", ".join("?" for _ in fields)
        with self._lock:
            self._con.execute(
                f"INSERT INTO llm_attempts ({columns}) VALUES ({marks})", tuple(fields.values())
            )

    def attempt_rows(self, day: str | None = None) -> list[dict]:
        with self._lock:
            cur = self._con.execute(
                "SELECT * FROM llm_attempts WHERE (? IS NULL OR day_pt = ?) ORDER BY id",
                (day, day),
            )
            names = [d[0] for d in cur.description]
            return [dict(zip(names, row, strict=True)) for row in cur.fetchall()]

    def cache_get(self, key: str) -> tuple[str, int, int] | None:
        with self._lock:
            row = self._con.execute(
                "SELECT response, input_tokens, output_tokens FROM llm_cache WHERE key = ?", (key,)
            ).fetchone()
        return tuple(row) if row else None

    def cache_put(self, key: str, model: str, response: str, inp: int, out: int) -> None:
        with self._lock:
            self._con.execute(
                "INSERT OR REPLACE INTO llm_cache VALUES (?, ?, ?, ?, ?, ?)",
                (key, model, response, inp, out, time.time()),
            )


def cache_key(
    model: str, messages: Messages, temperature: float, schema: type[BaseModel], prompt_version: str
) -> str:
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "schema": schema.model_json_schema(),
        "prompt_version": prompt_version,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


# ------------------------------------------------------------------------- backends


class Backend(Protocol):
    def invoke_structured(
        self, model: str, schema: type[T], messages: Messages, temperature: float
    ) -> tuple[T, int, int]:
        """Return (parsed object, input tokens, output tokens)."""
        ...


class GeminiBackend:
    """langchain-google-genai; reads GOOGLE_API_KEY from the environment at call time."""

    def __init__(self, timeout: float) -> None:
        self.timeout = timeout
        self._models: dict[tuple[str, str], object] = {}

    def _runnable(self, model: str, schema: type[BaseModel], temperature: float):
        from langchain_google_genai import ChatGoogleGenerativeAI

        key = (model, schema.__name__)
        if key not in self._models:
            llm = ChatGoogleGenerativeAI(
                model=model, temperature=temperature, max_retries=0, timeout=self.timeout
            )
            self._models[key] = llm.with_structured_output(
                schema, method=self.output_mode(model), include_raw=True
            )
        return self._models[key]

    def output_mode(self, model: str) -> str:
        """The structured-output method sent for this model (logged per attempt, D-036)."""
        # Gemma on the Gemini API documents function calling, not JSON schema mode.
        return "function_calling" if model.startswith("gemma") else "json_schema"

    def invoke_structured(self, model, schema, messages, temperature):
        result = self._runnable(model, schema, temperature).invoke(messages)
        if result.get("parsing_error") or result.get("parsed") is None:
            raise StructuredOutputError(
                f"structured output did not parse: {result.get('parsing_error')}"
            )
        usage = getattr(result["raw"], "usage_metadata", None) or {}
        return (
            result["parsed"],
            int(usage.get("input_tokens", 0)),
            int(usage.get("output_tokens", 0)),
        )


def _status_source(exc: BaseException) -> tuple[BaseException, int | None]:
    """The exception that carries the HTTP status, and that status (None if there is none).

    LangChain wraps the SDK error, so the cause chain is searched for an exception that
    carries an HTTP status code (google.genai APIError has .code, .status and .message).
    """
    seen: BaseException | None = exc
    found: BaseException | None = None
    while seen is not None and found is None:
        if isinstance(getattr(seen, "code", None) or getattr(seen, "status_code", None), int):
            found = seen
        seen = seen.__cause__ or seen.__context__
    source = found or exc
    code = getattr(source, "code", None) or getattr(source, "status_code", None)
    if not isinstance(code, int):
        match = re.match(r"\s*(\d{3})\b", str(source))
        code = int(match.group(1)) if match else None
    return source, code


def provider_status(exc: BaseException) -> int | None:
    """The provider's HTTP status code for an error, e.g. 503 or 429; None if not found."""
    return _status_source(exc)[1]


def provider_error(exc: BaseException, limit: int = 300) -> str:
    """Google's own status and message, e.g. 'HTTP 503 UNAVAILABLE: This model is ...'."""
    source, code = _status_source(exc)
    status = getattr(source, "status", None)
    message = getattr(source, "message", None) or str(source)
    head = (
        "HTTP " + " ".join(str(x) for x in (code, status) if x) if code else type(source).__name__
    )
    text = re.sub(r"\s+", " ", str(message)).strip()
    return f"{head}: {text}"[:limit]


def is_retryable(exc: Exception) -> bool:
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    text = str(exc)
    if code in (429, 500, 502, 503, 504):
        return True
    return any(s in text for s in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE"))


# --------------------------------------------------------------------------- client


class LLMClient:
    def __init__(
        self,
        settings: Settings,
        usage: UsageStore,
        backend: Backend,
        clock: Clock | None = None,
        on_wait: Callable[[WaitEvent], None] | None = None,
    ) -> None:
        self.settings = settings
        self.usage = usage
        self.backend = backend
        self.clock = clock or RealClock()
        self.on_wait = on_wait
        self._limiters: dict[str, RateLimiter] = {}
        self._limiters_lock = threading.Lock()
        self._semaphore = threading.BoundedSemaphore(settings.max_llm_concurrency)
        self._rng = random.Random(0)
        self._open_until: dict[str, float] = {}  # circuit breaker per model
        self.requests_sent = 0  # this process, all models
        self.cache_hits = 0

    def model_for(self, role: Role) -> str:
        return getattr(self.settings, f"{role}_model")

    def _limiter(self, model: str) -> RateLimiter:
        with self._limiters_lock:
            if model not in self._limiters:
                rpm, tpm, _ = self.settings.model_limits[model]
                rpm = max(1, rpm - self.settings.rate_limit_margin)  # D-041
                self._limiters[model] = RateLimiter(model, rpm, tpm, self.clock)
            return self._limiters[model]

    def daily_budget(self, model: str) -> int:
        return int(self.settings.model_limits[model][2] * self.settings.daily_budget_fraction)

    def _wait(self, info: CallInfo, events: list[WaitEvent]) -> None:
        info.waits.extend(events)
        if self.on_wait:
            for event in events:
                self.on_wait(event)

    def _attempt_logger(self, model: str, label: str, messages: Messages) -> Callable[..., None]:
        """A writer for this call's attempt-log rows (D-036). Best effort: never raises."""
        if not self.settings.llm_attempt_log_enabled:
            return lambda **_: None
        mode_of = getattr(self.backend, "output_mode", None)
        common = {
            "call_id": uuid.uuid4().hex,
            "model": model,
            "label": label,
            "output_mode": mode_of(model) if callable(mode_of) else "unknown",
            "input_chars": sum(len(text) for _, text in messages),
        }

        def write(**fields) -> None:
            try:
                self.usage.record_attempt(**common, **fields)
            except Exception as exc:  # noqa: BLE001 - the log must never change a call
                log.warning("attempt log write failed: %s", exc)

        return write

    def structured(
        self,
        role: Role,
        schema: type[T],
        messages: Messages,
        prompt_version: str,
        label: str | None = None,
    ) -> tuple[T, CallInfo]:
        model = self.model_for(role)
        temperature = self.settings.temperature
        info = CallInfo(model=model, cached=False)
        log_attempt = self._attempt_logger(model, label or role, messages)
        start = self.clock.time()
        key = cache_key(model, messages, temperature, schema, prompt_version)
        if self.settings.llm_cache_enabled:
            hit = self.usage.cache_get(key)
            if hit:
                response, inp, out = hit
                self.usage.record_cache_hit(model)
                self.cache_hits += 1
                info.cached, info.input_tokens, info.output_tokens = True, inp, out
                return schema.model_validate_json(response), info

        open_until = self._open_until.get(model, 0.0)
        if self.clock.time() < open_until:
            log_attempt(attempt=0, outcome="blocked", blocked="circuit", sent=0)
            raise ProviderUnavailableError(
                f"{model}: provider unavailable; paused for "
                f"{open_until - self.clock.time():.0f} s more (no request sent)"
            )
        budget = self.daily_budget(model)
        estimate = estimate_tokens(messages)
        delay = self.settings.backoff_base_seconds
        while True:
            if self.usage.requests_today(model) >= budget:
                log_attempt(attempt=0, outcome="blocked", blocked="budget", sent=0)
                raise BudgetExceededError(
                    f"{model}: daily budget of {budget} requests reached "
                    "(resets at midnight Pacific time)"
                )
            self._wait(info, self._limiter(model).acquire(estimate))
            info.attempts += 1
            self.usage.record_request(model)  # counted when sent, even if it fails
            self.requests_sent += 1
            sent_at = self.clock.time()
            try:
                with self._semaphore:
                    parsed, inp, out = self.backend.invoke_structured(
                        model, schema, messages, temperature
                    )
                log_attempt(
                    attempt=info.attempts,
                    outcome="ok",
                    sent=1,
                    input_tokens=inp,
                    output_tokens=out,
                    duration_ms=round((self.clock.time() - sent_at) * 1000),
                )
                break
            except Exception as exc:
                log_attempt(
                    attempt=info.attempts,
                    outcome="failed",
                    sent=1,
                    status_code=provider_status(exc),
                    error=provider_error(exc),
                    duration_ms=round((self.clock.time() - sent_at) * 1000),
                )
                if not is_retryable(exc) or info.attempts > self.settings.max_llm_retries:
                    if is_retryable(exc):
                        self._open_until[model] = (
                            self.clock.time() + self.settings.circuit_cooldown_seconds
                        )
                        error = RateLimitedError(
                            f"{model}: {provider_error(exc)} (gave up after "
                            f"{info.attempts} attempts; pausing calls for "
                            f"{self.settings.circuit_cooldown_seconds:.0f} s)"
                        )
                        error.provider_error = provider_error(exc)
                        raise error from exc
                    raise
                wait = min(delay, self.settings.backoff_max_seconds)
                wait *= 1 + self._rng.random() * 0.25  # jitter
                self._wait(info, [WaitEvent(model, "backoff", wait)])
                log.warning(
                    "%s: retryable error (%s); backing off %.1f s", model, provider_error(exc), wait
                )
                self.clock.sleep(wait)
                delay *= 2

        if inp:
            self._limiter(model).correct(estimate, inp)
        self.usage.record_tokens(model, inp, out)
        info.input_tokens, info.output_tokens = inp, out
        info.duration_ms = (self.clock.time() - start) * 1000
        info.shadow_cost_usd = (
            inp * self.settings.shadow_price_input_per_m
            + out * self.settings.shadow_price_output_per_m
        ) / 1e6
        if self.settings.llm_cache_enabled:
            self.usage.cache_put(key, model, parsed.model_dump_json(), inp, out)
        return parsed, info


_client: LLMClient | None = None
_client_lock = threading.Lock()


def get_llm_client() -> LLMClient:
    """Process-wide client with the real Gemini backend (needs GOOGLE_API_KEY at call time)."""
    global _client
    with _client_lock:
        if _client is None:
            s = get_settings()
            _client = LLMClient(
                s, UsageStore(s.storage_dir / "llm.sqlite"), GeminiBackend(s.llm_timeout_seconds)
            )
        return _client
