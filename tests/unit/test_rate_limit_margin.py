"""Rate-limit margin (D-041): the limiter uses max(1, rpm - rate_limit_margin) requests per
minute, so it stays below Google's limit instead of sitting exactly on it. On 2026-11-26 a
16th request sent 60.003 s after the first got HTTP 429 at a limit of 15 per minute."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.config import Settings, get_settings
from app.llm import LLMClient, UsageStore
from tests.conftest import FakeAnswerBackend, FakeClock

MODEL = "gemini-3.5-flash-lite"  # default limit: 15 requests per minute


def limiter_for(settings: Settings, clock: FakeClock):
    llm = LLMClient(settings, UsageStore(settings.storage_dir / "llm.sqlite"),
                    FakeAnswerBackend(), clock)  # fmt: skip
    return llm, llm._limiter(MODEL)


def send_times(limiter, clock: FakeClock, n: int) -> list[float]:
    """Ask for n requests back to back; return the clock time at which each was allowed."""
    times = []
    for _ in range(n):
        limiter.acquire(1_000)
        times.append(clock.t)
    return times


@pytest.fixture
def clean_settings_cache():
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_default_margin_is_3_and_lowers_15_to_12(settings) -> None:
    assert get_settings().rate_limit_margin == 3
    _, limiter = limiter_for(settings, FakeClock())
    assert limiter.rpm == 12


def test_with_margin_3_the_13th_request_inside_60_s_waits(settings) -> None:
    clock = FakeClock()
    _, limiter = limiter_for(settings.model_copy(update={"rate_limit_margin": 3}), clock)
    start = clock.t
    times = send_times(limiter, clock, 13)
    assert times[:12] == [start] * 12  # 12 go out at once
    assert times[12] == pytest.approx(start + 60.0)  # the 13th waits for the window


def paced_send_times(limiter, clock: FakeClock, n: int, every: float) -> list[float]:
    """Requests one after another, each wanted `every` s after the previous was wanted
    (the 2026-11-26 run sent sequentially, a few seconds apart); returns offsets."""
    start, times = clock.t, []
    for i in range(n):
        clock.t = max(clock.t, start + i * every)
        limiter.acquire(1_000)
        times.append(round(clock.t - start, 3))
    return times


def test_with_margin_3_no_16th_request_by_60_003_s(settings) -> None:
    """The 2026-11-26 case: sequential requests, the 16th 60.003 s after the first got a
    429 at a limit of 15. With margin 3 only 13 are out by 60.003 s; the 16th waits."""
    clock = FakeClock()
    _, limiter = limiter_for(settings.model_copy(update={"rate_limit_margin": 3}), clock)
    times = paced_send_times(limiter, clock, 16, every=4.0)
    assert times == [0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 60, 64, 68, 72]
    assert sum(1 for t in times if t <= 60.003) == 13


def test_with_margin_0_the_16th_paced_request_goes_out_at_60_s(settings) -> None:
    """Control for the test above: today's limiter (margin 0) lets the 16th out at 60 s,
    i.e. 16 requests within 60.003 s, the pattern Google refused."""
    clock = FakeClock()
    _, limiter = limiter_for(settings.model_copy(update={"rate_limit_margin": 0}), clock)
    times = paced_send_times(limiter, clock, 16, every=4.0)
    assert times == [0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60]
    assert sum(1 for t in times if t <= 60.003) == 16


def test_margin_0_keeps_todays_behavior(settings) -> None:
    clock = FakeClock()
    _, limiter = limiter_for(settings.model_copy(update={"rate_limit_margin": 0}), clock)
    assert limiter.rpm == 15
    start = clock.t
    times = send_times(limiter, clock, 15)
    assert times == [start] * 15
    clock.t = start + 60.003  # what happened on 2026-11-26: the 16th goes out at once
    assert limiter.acquire(1_000) == []


def test_margin_does_not_touch_tokens_or_daily_budget(settings) -> None:
    llm, limiter = limiter_for(settings.model_copy(update={"rate_limit_margin": 3}), FakeClock())
    assert limiter.tpm == 250_000
    assert llm.daily_budget(MODEL) == 450


def test_margin_parses_from_the_environment(monkeypatch, clean_settings_cache) -> None:
    monkeypatch.setenv("SELFRAG_RATE_LIMIT_MARGIN", "0")
    assert get_settings().rate_limit_margin == 0


@pytest.mark.parametrize("bad", [-1, 15, 20])
def test_invalid_margin_is_refused(bad: int) -> None:
    """0 or more, and below the smallest rpm in model_limits (15 for flash-lite)."""
    with pytest.raises(ValidationError, match="rate_limit_margin"):
        Settings(rate_limit_margin=bad)


def test_invalid_margin_from_the_environment_is_refused(monkeypatch, clean_settings_cache):
    monkeypatch.setenv("SELFRAG_RATE_LIMIT_MARGIN", "abc")
    with pytest.raises(ValidationError, match="rate_limit_margin"):
        get_settings()
