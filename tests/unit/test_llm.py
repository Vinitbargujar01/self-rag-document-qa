"""LLM client: limiter, daily budget, cache, retries. Fake clock and backend; no network."""

from datetime import UTC, datetime

import pytest
from pydantic import BaseModel

from app.llm import (
    BudgetExceededError,
    LLMClient,
    ProviderUnavailableError,
    RateLimitedError,
    RateLimiter,
    UsageStore,
    cache_key,
)
from tests.conftest import FakeClock

MODEL = "gemini-3.5-flash-lite"


class Answer(BaseModel):
    value: str


class ScriptedBackend:
    def __init__(self, errors: list[Exception] | None = None) -> None:
        self.errors = list(errors or [])
        self.calls = 0

    def invoke_structured(self, model, schema, messages, temperature):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return schema(value=messages[-1][1].upper()), 40, 5


def client(settings, backend, clock=None, **overrides):
    s = settings.model_copy(update=overrides)
    return LLMClient(s, UsageStore(s.storage_dir / "llm.sqlite"), backend, clock or FakeClock())


def test_rpm_limit_waits_for_the_window() -> None:
    clock = FakeClock()
    limiter = RateLimiter(MODEL, rpm=2, tpm=10_000, clock=clock)
    assert limiter.acquire(10) == [] and limiter.acquire(10) == []
    waits = limiter.acquire(10)
    assert [w.reason for w in waits] == ["rpm"]
    assert waits[0].seconds == pytest.approx(60.0)


def test_tpm_limit_waits_until_tokens_leave_the_window() -> None:
    clock = FakeClock()
    limiter = RateLimiter(MODEL, rpm=100, tpm=100, clock=clock)
    limiter.acquire(60)
    clock.t += 10
    limiter.acquire(30)
    waits = limiter.acquire(60)
    assert waits[0].reason == "tpm"
    assert waits[0].seconds == pytest.approx(50.0)  # the first 60 tokens expire at t+60


def test_request_larger_than_tpm_is_refused() -> None:
    with pytest.raises(ValueError):
        RateLimiter(MODEL, rpm=10, tpm=100, clock=FakeClock()).acquire(500)


def test_daily_budget_stops_before_the_limit(settings) -> None:
    c = client(
        settings,
        ScriptedBackend(),
        llm_cache_enabled=False,
        model_limits={MODEL: (1000, 10**9, 10)},
    )
    for i in range(9):  # 90% of 10
        c.structured("summarizer", Answer, [("human", f"q{i}")], "v1")
    with pytest.raises(BudgetExceededError):
        c.structured("summarizer", Answer, [("human", "one more")], "v1")
    assert c.usage.requests_today(MODEL) == 9


def test_cache_hit_spends_no_request(settings) -> None:
    backend = ScriptedBackend()
    c = client(settings, backend)
    first, info1 = c.structured("summarizer", Answer, [("human", "hello")], "v1")
    second, info2 = c.structured("summarizer", Answer, [("human", "hello")], "v1")
    assert first == second and backend.calls == 1
    assert not info1.cached and info2.cached
    assert c.usage.requests_today(MODEL) == 1


def test_cache_key_includes_prompt_version_and_schema(settings) -> None:
    class Other(BaseModel):
        value: str
        extra: int = 0

    backend = ScriptedBackend()
    c = client(settings, backend)
    c.structured("summarizer", Answer, [("human", "x")], "v1")
    c.structured("summarizer", Answer, [("human", "x")], "v2")
    c.structured("summarizer", Other, [("human", "x")], "v1")
    assert backend.calls == 3


def test_cache_survives_a_new_client(settings) -> None:
    backend = ScriptedBackend()
    client(settings, backend).structured("summarizer", Answer, [("human", "x")], "v1")
    client(settings, backend).structured("summarizer", Answer, [("human", "x")], "v1")
    assert backend.calls == 1


def test_rate_limit_error_retries_with_backoff(settings) -> None:
    clock = FakeClock()
    backend = ScriptedBackend([Exception("429 RESOURCE_EXHAUSTED"), Exception("503 UNAVAILABLE")])
    seen = []
    c = client(settings, backend, clock)
    c.on_wait = seen.append
    _, info = c.structured("summarizer", Answer, [("human", "x")], "v1")
    assert info.attempts == 3
    assert [w.reason for w in info.waits] == ["backoff", "backoff"]
    assert info.waits[1].seconds > info.waits[0].seconds  # exponential
    assert seen == info.waits
    assert c.usage.requests_today(MODEL) == 3  # every attempt counts against the quota


def test_gives_up_after_max_retries(settings) -> None:
    backend = ScriptedBackend([Exception("429")] * 10)
    c = client(settings, backend, max_llm_retries=2)
    with pytest.raises(RateLimitedError):
        c.structured("summarizer", Answer, [("human", "x")], "v1")
    assert backend.calls == 3


def test_other_errors_are_not_retried(settings) -> None:
    backend = ScriptedBackend([ValueError("bad schema")])
    with pytest.raises(ValueError):
        client(settings, backend).structured("summarizer", Answer, [("human", "x")], "v1")
    assert backend.calls == 1


def test_day_rolls_over_at_midnight_pacific() -> None:
    assert UsageStore.today(datetime(2026, 11, 26, 7, 30, tzinfo=UTC)) == "2026-11-25"
    assert UsageStore.today(datetime(2026, 11, 26, 8, 30, tzinfo=UTC)) == "2026-11-26"


def test_shadow_cost_and_tokens_are_reported(settings) -> None:
    _, info = client(settings, ScriptedBackend()).structured(
        "summarizer", Answer, [("human", "x")], "v1"
    )
    assert (info.input_tokens, info.output_tokens) == (40, 5)
    assert info.shadow_cost_usd == pytest.approx((40 * 0.30 + 5 * 2.50) / 1e6)


def test_circuit_breaker_stops_spending_during_an_outage(settings) -> None:
    clock = FakeClock()
    backend = ScriptedBackend([Exception("503 UNAVAILABLE")] * 20)
    c = client(settings, backend, clock, max_llm_retries=3, circuit_cooldown_seconds=300)
    with pytest.raises(RateLimitedError):
        c.structured("summarizer", Answer, [("human", "a")], "v1")
    assert backend.calls == 4  # 1 attempt + 3 retries
    with pytest.raises(ProviderUnavailableError):
        c.structured("summarizer", Answer, [("human", "b")], "v1")
    assert backend.calls == 4 and c.usage.requests_today(MODEL) == 4  # nothing more sent
    clock.t += 301
    backend.errors.clear()
    out, _ = c.structured("summarizer", Answer, [("human", "c")], "v1")
    assert out.value == "C"  # breaker closes after the cooldown


class FakeSDKError(Exception):
    """Shaped like google.genai.errors.APIError: .code, .status, .message."""

    def __init__(self, code: int, status: str, message: str) -> None:
        super().__init__(f"{code} {status}. {{'error': {{'message': '{message}'}}}}")
        self.code, self.status, self.message = code, status, message


def wrapped(code: int, status: str, message: str) -> Exception:
    """Like langchain_google_genai: a wrapper without .code, raised from the SDK error."""
    try:
        try:
            raise FakeSDKError(code, status, message)
        except FakeSDKError as inner:
            raise RuntimeError(f"{code} {status}. wrapped by the integration") from inner
    except RuntimeError as outer:
        return outer


def test_provider_error_text_is_kept(settings) -> None:
    error = wrapped(503, "UNAVAILABLE", "This model is currently experiencing high demand.")
    c = client(settings, ScriptedBackend([error]), max_llm_retries=0)
    with pytest.raises(RateLimitedError) as err:
        c.structured("summarizer", Answer, [("human", "x")], "v1")
    expected = "HTTP 503 UNAVAILABLE: This model is currently experiencing high demand."
    assert err.value.provider_error == expected
    assert expected in str(err.value)
    assert "gave up after 1 attempts" in str(err.value)


def test_provider_error_from_plain_message() -> None:
    from app.llm import provider_error

    assert provider_error(Exception("429 RESOURCE_EXHAUSTED quota exceeded")).startswith(
        "HTTP 429: 429 RESOURCE_EXHAUSTED"
    )
    assert provider_error(ValueError("no status here")) == "ValueError: no status here"
    assert len(provider_error(Exception("503 " + "x" * 1000))) == 300


def test_a_different_retrieved_passage_is_never_served_from_the_cache(settings) -> None:
    """Pre-Phase-7 review (A4): the cache replays only an identical prompt, so the same
    question over other passages (another collection, owner or document) is a new call."""
    backend = ScriptedBackend()
    c = client(settings, backend)
    for passage in ("<document>alpha</document>", "<document>beta</document>"):
        c.structured("summarizer", Answer, [("human", f"Q? {passage}")], "v1")
    assert backend.calls == 2


# ---------------------------------------------- Phase 7 (D-069): a separate cache file


def test_a_separate_cache_starts_empty_and_keeps_the_counter(settings) -> None:
    backend = ScriptedBackend()
    first = client(settings, backend, llm_cache_path=settings.storage_dir / "b.sqlite")
    first.structured("summarizer", Answer, [("human", "x")], "v1")
    first.structured("summarizer", Answer, [("human", "x")], "v1")
    assert backend.calls == 1  # the second call came from file B
    assert first.usage.requests_today(MODEL) == 1  # the counter stays in the usage file
    assert first.usage.cache_get(cache_key(MODEL, [("human", "x")], settings.temperature,
                                           Answer, "v1")) is None  # fmt: skip
    other = client(settings, backend, llm_cache_path=settings.storage_dir / "c.sqlite")
    other.structured("summarizer", Answer, [("human", "x")], "v1")
    assert backend.calls == 2  # file C is empty: sent again


def test_no_cache_path_keeps_todays_behaviour(settings) -> None:
    backend = ScriptedBackend()
    c = client(settings, backend)
    c.structured("summarizer", Answer, [("human", "x")], "v1")
    key = cache_key(MODEL, [("human", "x")], settings.temperature, Answer, "v1")
    assert c.usage.cache_get(key) is not None and c.cache_get(key) is not None


def test_dry_run_reads_the_separate_cache(settings) -> None:
    from eval.baseline_run import _is_cached

    backend = ScriptedBackend()
    plain = client(settings, backend)
    plain.structured("summarizer", Answer, [("human", "x")], "v1")  # in the usage file only
    separate = client(settings, backend, llm_cache_path=settings.storage_dir / "b.sqlite")
    assert not _is_cached(separate, "summarizer", Answer, [("human", "x")], "v1")
    separate.structured("summarizer", Answer, [("human", "y")], "v1")
    assert _is_cached(separate, "summarizer", Answer, [("human", "y")], "v1")
