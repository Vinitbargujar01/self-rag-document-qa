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

import contextvars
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
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, Protocol, TypeVar
from zoneinfo import ZoneInfo

from pydantic import BaseModel

from app.config import Settings, get_settings
from app.keys import ApiKeys, redact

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


class ProviderUnreachableError(RateLimitedError):
    """The provider could not be reached at all (no internet, DNS, a refused connection), after
    all retries. Not an outage: the circuit breaker stays closed (D-082)."""


class NoApiKeyError(RuntimeError):
    """No API key is set (UI or environment): nothing was sent (D-066)."""


class DeadlineReachedError(RuntimeError):
    """The question's time limit was reached, so the call (or its next retry) was not started
    (Phase 8 follow-up, D-076). It is not a provider failure: nothing is blamed on the provider
    and the circuit breaker is not opened."""


@dataclass(frozen=True)
class CallPolicy:
    """What applies to the model calls of one graph step (D-076): the seconds left before the
    question's deadline (None = no deadline) and a retry count that replaces the setting."""

    remaining_s: Callable[[], float | None] | None = None
    max_retries: int | None = None


_POLICY: contextvars.ContextVar[CallPolicy | None] = contextvars.ContextVar(
    "call_policy", default=None
)


def current_call_policy() -> CallPolicy | None:
    return _POLICY.get()


class CallTally:
    """How many model calls finished inside one `call_policy` block, on any thread of it. A node
    that is refused part-way uses it to report the calls it did make (D-076)."""

    def __init__(self) -> None:
        self.count = 0
        self._lock = threading.Lock()

    def add(self) -> None:
        with self._lock:
            self.count += 1


_TALLY: contextvars.ContextVar[CallTally | None] = contextvars.ContextVar(
    "call_tally", default=None
)


@contextmanager
def call_policy(policy: CallPolicy | None) -> Iterator[CallTally]:
    """Apply `policy` to the model calls made inside the block, on this thread (and on copies of
    its context). It is always reset on exit (set and reset in one call, so it cannot leak into
    another question or step, and another thread, such as a background summary, never sees it).
    Yields a tally of the calls that finished inside the block."""
    tally = CallTally()
    token, tally_token = _POLICY.set(policy), _TALLY.set(tally)
    try:
        yield tally
    finally:
        _POLICY.reset(token)
        _TALLY.reset(tally_token)


def _tally_call() -> None:
    tally = _TALLY.get()
    if tally is not None:
        tally.add()


def _seconds_left(policy: CallPolicy | None) -> float | None:
    if policy is None or policy.remaining_s is None:
        return None
    return policy.remaining_s()


class ProviderRequestError(RuntimeError):
    """The provider refused a request with a non-retryable error (app mode, D-066): the
    message is Google's status and text with any key redacted; `provider_status` is its code."""

    def __init__(self, message: str, provider_status: int | None) -> None:
        super().__init__(message)
        self.provider_status = provider_status


class CacheScopeError(RuntimeError):
    """The cache to clear is the shared usage file (the benchmark's saved answers and the
    request counter live there), so clearing it is refused (D-075)."""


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
        self.path = Path(path)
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
            CREATE TABLE IF NOT EXISTS key_usage (
                day TEXT NOT NULL, key_id TEXT NOT NULL, model TEXT NOT NULL,
                requests INTEGER NOT NULL DEFAULT 0,
                input_tokens INTEGER NOT NULL DEFAULT 0,
                output_tokens INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (day, key_id, model));
            """
        )
        columns = {r[1] for r in self._con.execute("PRAGMA table_info(llm_attempts)")}
        if "key_id" not in columns:  # D-066: which key an attempt used (never the key)
            self._con.execute("ALTER TABLE llm_attempts ADD COLUMN key_id TEXT")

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

    def _bump_key(self, counter: str, model: str, column: str, amount: int = 1) -> None:
        with self._lock:
            self._con.execute(
                f"INSERT INTO key_usage (day, key_id, model, {column}) VALUES (?, ?, ?, ?) "
                f"ON CONFLICT (day, key_id, model) DO UPDATE SET {column} = {column} + "
                f"excluded.{column}",
                (self.today(), counter, model, amount),
            )

    def requests_today(self, model: str, counter: str | None = None) -> int:
        """Requests sent today on one key: counter None is the environment key (D-066)."""
        with self._lock:
            if counter is None:
                row = self._con.execute(
                    "SELECT requests FROM usage WHERE day = ? AND model = ?", (self.today(), model)
                ).fetchone()
            else:
                row = self._con.execute(
                    "SELECT requests FROM key_usage WHERE day = ? AND key_id = ? AND model = ?",
                    (self.today(), counter, model),
                ).fetchone()
        return row[0] if row else 0

    def record_request(self, model: str, counter: str | None = None) -> None:
        if counter is None:
            self._bump(model, "requests")
        else:
            self._bump_key(counter, model, "requests")

    def record_tokens(
        self, model: str, input_tokens: int, output_tokens: int, counter: str | None = None
    ) -> None:
        if counter is None:
            self._bump(model, "input_tokens", input_tokens)
            self._bump(model, "output_tokens", output_tokens)
        else:
            self._bump_key(counter, model, "input_tokens", input_tokens)
            self._bump_key(counter, model, "output_tokens", output_tokens)

    def record_cache_hit(self, model: str) -> None:
        self._bump(model, "cache_hits")

    def usage_rows(self, day: str | None = None) -> list[tuple]:
        with self._lock:
            return self._con.execute(
                "SELECT day, model, requests, input_tokens, output_tokens, cache_hits FROM usage "
                "WHERE (? IS NULL OR day = ?) ORDER BY day, model",
                (day, day),
            ).fetchall()

    def key_usage_rows(self, day: str | None = None) -> list[tuple]:
        """(day, key_id, model, requests, input_tokens, output_tokens) for UI keys (D-066)."""
        with self._lock:
            return self._con.execute(
                "SELECT day, key_id, model, requests, input_tokens, output_tokens FROM key_usage "
                "WHERE (? IS NULL OR day = ?) ORDER BY day, key_id, model",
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

    def clear_cache(self) -> int:
        """Delete every cached response (not the counters). Returns how many rows went."""
        with self._lock:
            return self._con.execute("DELETE FROM llm_cache").rowcount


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
    """langchain-google-genai. Without `api_key` it reads GOOGLE_API_KEY from the environment
    at call time; with one (D-066), that key is sent and its models are cached apart."""

    def __init__(self, timeout: float) -> None:
        self.timeout = timeout
        # (model, schema) for the environment key, as before; (key_id, model, schema) per key
        self._models: dict[tuple, object] = {}
        self._models_lock = threading.Lock()

    def _runnable(self, model: str, schema: type[BaseModel], temperature: float, api_key=None):
        from langchain_google_genai import ChatGoogleGenerativeAI

        from app.keys import key_id

        if api_key is None:
            key: tuple = (model, schema.__name__)
        else:
            key = (key_id(api_key.get_secret_value()), model, schema.__name__)
        with self._models_lock:
            cached = self._models.get(key)
        if cached is None:
            extra = {"google_api_key": api_key} if api_key is not None else {}
            llm = ChatGoogleGenerativeAI(
                model=model, temperature=temperature, max_retries=0, timeout=self.timeout,
                **extra,
            )  # fmt: skip
            cached = llm.with_structured_output(
                schema, method=self.output_mode(model), include_raw=True
            )
            with self._models_lock:
                self._models[key] = cached
        return cached

    def output_mode(self, model: str) -> str:
        """The structured-output method sent for this model (logged per attempt, D-036)."""
        # Gemma on the Gemini API documents function calling, not JSON schema mode.
        return "function_calling" if model.startswith("gemma") else "json_schema"

    def invoke_structured(self, model, schema, messages, temperature, api_key=None):
        result = self._runnable(model, schema, temperature, api_key).invoke(messages)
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
    return redact(f"{head}: {text}")[:limit]


def network_error(exc: BaseException) -> Literal["timeout", "connection"] | None:
    """A failure below HTTP, so without a status: the call timed out, or the connection could
    not be made or was dropped (D-082). LangChain passes the HTTP library's own exceptions on,
    so the cause chain is searched for them; they are recognised by class name, because the
    SDK's HTTP library is not one of this project's direct dependencies."""
    seen: BaseException | None = exc
    while seen is not None:
        names = {c.__name__ for c in type(seen).__mro__}
        if "ConnectTimeout" in names:  # never connected, so Google was not reached
            return "connection"
        if names & {"TimeoutException", "TimeoutError"}:
            return "timeout"
        if names & {"TransportError", "ConnectionError"}:
            return "connection"
        seen = seen.__cause__ or seen.__context__
    return None


def is_retryable(exc: Exception) -> bool:
    if isinstance(exc, StructuredOutputError):  # its text quotes the model's output (D-079)
        return False
    status = provider_status(exc)
    if status is not None:  # the status decides, never digits inside the message (D-082)
        return status in (429, 500, 502, 503, 504)
    if network_error(exc) is not None:
        return True
    text = str(exc)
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
        keys: ApiKeys | None = None,
        cache_store: UsageStore | None = None,
    ) -> None:
        self.keys = keys  # None: the backend reads the environment, as before D-066
        self.settings = settings
        self.usage = usage
        # D-069: the cache may live in its own file; counting, limits and attempts stay on usage
        if cache_store is None and settings.llm_cache_path is not None:
            cache_store = UsageStore(Path(settings.llm_cache_path))
        self.cache_store = cache_store or usage
        self.backend = backend
        self.clock = clock or RealClock()
        self.on_wait = on_wait
        self._limiters: dict[tuple[str | None, str], RateLimiter] = {}
        self._limiters_lock = threading.Lock()
        self._semaphore = threading.BoundedSemaphore(settings.max_llm_concurrency)
        # budget check and count are one step for this process's threads; two processes on one
        # usage file can still both pass at budget - 1 (D-079)
        self._budget_lock = threading.Lock()
        self._rng = random.Random(0)
        self._open_until: dict[tuple[str | None, str], float] = {}  # breaker per (key, model)
        self.requests_sent = 0  # this process, all models
        self.cache_hits = 0
        self._cache_epoch = 0  # bumped by clear_cache; a call started earlier skips its cache write

    def clear_cache(self) -> int:
        """Empty this client's cache (the app's own file, D-075). A call that was running while
        this happened does not write its answer afterwards (D-076). Refused when the cache is the
        shared usage file, which also holds the benchmark's saved answers."""
        same_file = self.cache_store.path.resolve() == self.usage.path.resolve()
        if self.cache_store is self.usage or same_file:
            raise CacheScopeError("the cache is the shared usage file; refusing to clear it")
        self._cache_epoch += 1
        return self.cache_store.clear_cache()

    def cache_get(self, key: str) -> tuple[str, int, int] | None:
        """The cached response for a key, from the cache this client uses (dry runs too)."""
        if not self.settings.llm_cache_enabled:
            return None
        return self.cache_store.cache_get(key)

    def model_for(self, role: Role) -> str:
        return getattr(self.settings, f"{role}_model")

    def _limiter(self, model: str, counter: str | None = None) -> RateLimiter:
        with self._limiters_lock:
            if (counter, model) not in self._limiters:
                rpm, tpm, _ = self.settings.model_limits[model]
                rpm = max(1, rpm - self.settings.rate_limit_margin)  # D-041
                self._limiters[(counter, model)] = RateLimiter(model, rpm, tpm, self.clock)
            return self._limiters[(counter, model)]

    def requests_today(self, model: str) -> int:
        """Requests sent today on the active key (the environment counter without keys)."""
        counter = self.keys.current().counter if self.keys is not None else None
        return self.usage.requests_today(model, counter)

    def daily_budget(self, model: str) -> int:
        return int(self.settings.model_limits[model][2] * self.settings.daily_budget_fraction)

    def _wait(self, info: CallInfo, events: list[WaitEvent]) -> None:
        info.waits.extend(events)
        if self.on_wait:
            for event in events:
                self.on_wait(event)

    def _attempt_logger(
        self, model: str, label: str, messages: Messages, kid: str | None = None
    ) -> Callable[..., None]:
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
        if kid is not None:
            common["key_id"] = kid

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
        keep: Callable[[T], bool] | None = None,
    ) -> tuple[T, CallInfo]:
        """One structured answer. An answer that `keep` refuses is returned but never saved, so
        asking again sends a new request instead of repeating it (D-082)."""
        model = self.model_for(role)
        temperature = self.settings.temperature
        info = CallInfo(model=model, cached=False)
        start = self.clock.time()
        key = cache_key(model, messages, temperature, schema, prompt_version)
        if self.settings.llm_cache_enabled:
            hit = self.cache_store.cache_get(key)
            saved = schema.model_validate_json(hit[0]) if hit else None
            if hit and (keep is None or keep(saved)):
                _, inp, out = hit
                self.usage.record_cache_hit(model)
                self.cache_hits += 1
                info.cached, info.input_tokens, info.output_tokens = True, inp, out
                _tally_call()
                return saved, info

        epoch = self._cache_epoch
        policy = _POLICY.get()  # after the cache lookup: a cached answer costs nothing (D-076)
        retries = (
            policy.max_retries
            if policy is not None and policy.max_retries is not None
            else self.settings.max_llm_retries
        )
        active = self.keys.current() if self.keys is not None else None
        if active is not None and active.secret is None:
            raise NoApiKeyError("no API key: add one in the app's key panel (nothing was sent)")
        counter = active.counter if active is not None else None
        log_attempt = self._attempt_logger(
            model, label or role, messages, active.key_id if active is not None else None
        )
        call_key = {"api_key": active.secret} if active is not None else {}
        open_until = self._open_until.get((counter, model), 0.0)
        if self.clock.time() < open_until:
            log_attempt(attempt=0, outcome="blocked", blocked="circuit", sent=0)
            raise ProviderUnavailableError(
                f"{model}: provider unavailable; paused for "
                f"{open_until - self.clock.time():.0f} s more (no request sent)"
            )
        budget = self.daily_budget(model)

        def refuse_if_over_budget() -> None:
            if self.usage.requests_today(model, counter) >= budget:
                log_attempt(attempt=0, outcome="blocked", blocked="budget", sent=0)
                raise BudgetExceededError(
                    f"{model}: daily budget of {budget} requests reached "
                    "(resets at midnight Pacific time)"
                )

        estimate = estimate_tokens(messages)
        delay = self.settings.backoff_base_seconds
        while True:
            left = _seconds_left(policy)
            if left is not None and left <= 0:  # no new attempt, rate wait or budget check
                raise DeadlineReachedError(
                    "the question's time limit was reached before the call; nothing was sent"
                )
            refuse_if_over_budget()  # before any rate-limit wait
            self._wait(info, self._limiter(model, counter).acquire(estimate))
            left = _seconds_left(policy)
            if left is not None and left <= 0:  # the rate-limit wait used up the time
                raise DeadlineReachedError(
                    "the question's time limit was reached while waiting for the rate limit; "
                    "nothing was sent"
                )
            with self._budget_lock:  # calls on other threads cannot pass the check meanwhile
                refuse_if_over_budget()
                info.attempts += 1
                self.usage.record_request(model, counter)  # counted when sent, even if it fails
                self.requests_sent += 1
            sent_at = self.clock.time()
            try:
                with self._semaphore:
                    parsed, inp, out = self.backend.invoke_structured(
                        model, schema, messages, temperature, **call_key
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
                retryable = is_retryable(exc)
                give_up = not retryable or info.attempts > retries
                if not give_up:
                    wait = min(delay, self.settings.backoff_max_seconds)
                    wait *= 1 + self._rng.random() * 0.25  # jitter
                    left = _seconds_left(policy)
                    give_up = left is not None and left <= wait  # the retry could not start in time
                if give_up:
                    if retryable:
                        # Only the setting's whole retry budget opens the breaker; a retry cut
                        # short by the deadline or a call that is never retried does not (D-076).
                        # No connection is not an outage: nothing to wait out (D-082).
                        unreachable = network_error(exc) == "connection"
                        opened = not unreachable and info.attempts > self.settings.max_llm_retries
                        if opened:
                            self._open_until[(counter, model)] = (
                                self.clock.time() + self.settings.circuit_cooldown_seconds
                            )
                        pause = (
                            f"; pausing calls for {self.settings.circuit_cooldown_seconds:.0f} s"
                            if opened
                            else ""
                        )
                        kind = ProviderUnreachableError if unreachable else RateLimitedError
                        error = kind(
                            f"{model}: {provider_error(exc)} (gave up after "
                            f"{info.attempts} attempts{pause})"
                        )
                        error.provider_error = provider_error(exc)
                        raise error from exc
                    if self.keys is not None and not isinstance(exc, StructuredOutputError):
                        # app mode: never pass on raw provider text (review fix 3)
                        raise ProviderRequestError(
                            provider_error(exc), provider_status(exc)
                        ) from None
                    raise
                self._wait(info, [WaitEvent(model, "backoff", wait)])
                log.warning(
                    "%s: retryable error (%s); backing off %.1f s", model, provider_error(exc), wait
                )
                self.clock.sleep(wait)
                delay *= 2

        if inp:
            self._limiter(model, counter).correct(estimate, inp)
        self.usage.record_tokens(model, inp, out, counter)
        info.input_tokens, info.output_tokens = inp, out
        info.duration_ms = (self.clock.time() - start) * 1000
        info.shadow_cost_usd = (
            inp * self.settings.shadow_price_input_per_m
            + out * self.settings.shadow_price_output_per_m
        ) / 1e6
        usable = keep is None or keep(parsed)
        if self.settings.llm_cache_enabled and epoch == self._cache_epoch and usable:
            self.cache_store.cache_put(key, model, parsed.model_dump_json(), inp, out)
        _tally_call()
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
                s, UsageStore(s.usage_db_path), GeminiBackend(s.llm_timeout_seconds)
            )
        return _client
