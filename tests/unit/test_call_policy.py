"""Phase 8 follow-up Task 1 (D-076): a per-call policy (a deadline and a retry count) that the model
client reads, so that once a question's time is up no new attempt, backoff or rate wait starts.
Fake backend and fake clock: nothing is sent."""

from __future__ import annotations

import threading

import pytest

from app.llm import (
    CallPolicy,
    DeadlineReachedError,
    RateLimitedError,
    call_policy,
    current_call_policy,
)
from tests.conftest import FakeClock, ProviderError
from tests.unit.test_llm import MODEL, Answer, ScriptedBackend, client


def always_503() -> ScriptedBackend:
    return ScriptedBackend([ProviderError()] * 20)


def ask(c):
    return c.structured("summarizer", Answer, [("human", "x")], "v1")


def test_no_policy_means_todays_retries(settings) -> None:
    backend = always_503()
    with pytest.raises(RateLimitedError):
        ask(client(settings, backend))  # the setting is 3 retries: 4 attempts
    assert backend.calls == settings.max_llm_retries + 1 == 4


def test_max_retries_zero_sends_one_attempt(settings) -> None:
    backend = always_503()
    with call_policy(CallPolicy(max_retries=0)), pytest.raises(RateLimitedError):
        ask(client(settings, backend))
    assert backend.calls == 1


def test_max_retries_from_the_policy_overrides_the_setting(settings) -> None:
    backend = always_503()
    with call_policy(CallPolicy(max_retries=1)), pytest.raises(RateLimitedError):
        ask(client(settings, backend))
    assert backend.calls == 2


def test_a_deadline_before_the_first_attempt_sends_nothing(settings) -> None:
    backend = always_503()
    c = client(settings, backend)
    with call_policy(CallPolicy(remaining_s=lambda: 0.0)), pytest.raises(DeadlineReachedError):
        ask(c)
    assert backend.calls == 0 and c.requests_sent == 0
    assert c.usage.requests_today(MODEL) == 0  # nothing was counted against the quota


def test_a_deadline_during_backoff_stops_retrying(settings) -> None:
    clock = FakeClock()
    deadline = clock.t + 6.0
    backend = always_503()
    c = client(settings, backend, clock)
    policy = CallPolicy(remaining_s=lambda: deadline - clock.time())
    with call_policy(policy), pytest.raises(DeadlineReachedError):
        ask(c)
    assert backend.calls == 2  # one retry fitted in; the next backoff (8 s) would pass the deadline
    assert clock.t <= deadline  # and it did not sleep past the deadline


def test_a_deadline_stop_does_not_open_the_circuit_breaker(settings) -> None:
    """A retry cut short is not a provider that gave up: the next question may still try."""
    clock = FakeClock()
    backend = always_503()
    c = client(settings, backend, clock)
    policy = CallPolicy(remaining_s=lambda: 1.0 if backend.calls < 1 else 0.5)
    with call_policy(policy), pytest.raises(DeadlineReachedError):
        ask(c)
    backend2 = ScriptedBackend()
    c.backend = backend2
    assert ask(c)[0].value == "X" and backend2.calls == 1  # not blocked by a breaker


def test_a_cached_answer_is_returned_after_the_deadline(settings) -> None:
    """Review Focus 3: a cache hit costs nothing, so an expired deadline does not refuse it."""
    backend = ScriptedBackend()
    c = client(settings, backend)
    ask(c)  # fills the cache
    with call_policy(CallPolicy(remaining_s=lambda: -5.0)):
        parsed, info = ask(c)
    assert info.cached and parsed.value == "X" and backend.calls == 1


def test_the_policy_is_unset_after_the_block_even_on_error() -> None:
    assert current_call_policy() is None
    with pytest.raises(ValueError), call_policy(CallPolicy(max_retries=0)):
        assert current_call_policy() is not None
        raise ValueError("boom")
    assert current_call_policy() is None


def test_another_thread_sees_no_policy() -> None:
    """Review Focus 2: a background summary on another thread must not inherit the policy."""
    seen: list = []
    with call_policy(CallPolicy(max_retries=0)):
        t = threading.Thread(target=lambda: seen.append(current_call_policy()))
        t.start()
        t.join()
    assert seen == [None]


def test_nested_policies_restore_the_outer_one() -> None:
    outer, inner = CallPolicy(max_retries=1), CallPolicy(max_retries=0)
    with call_policy(outer):
        with call_policy(inner):
            assert current_call_policy() is inner
        assert current_call_policy() is outer
    assert current_call_policy() is None
