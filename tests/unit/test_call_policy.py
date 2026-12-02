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


def test_a_deadline_during_backoff_reports_the_providers_error(settings) -> None:
    """Review Minor 2: a retry that cannot fit before the deadline is not a "too slow"; the
    user sees what Google said (rule: report the provider's status)."""
    clock = FakeClock()
    deadline = clock.t + 6.0
    backend = always_503()
    c = client(settings, backend, clock)
    policy = CallPolicy(remaining_s=lambda: deadline - clock.time())
    with call_policy(policy), pytest.raises(RateLimitedError) as info:
        ask(c)
    assert backend.calls == 2  # one retry fitted in; the next backoff (8 s) would pass the deadline
    assert clock.t <= deadline  # and it did not sleep past the deadline
    assert info.value.provider_error  # carries Google's own status text


def test_giving_up_early_does_not_open_the_circuit_breaker(settings) -> None:
    """Review Minor 3: only the full retry budget of the setting opens the breaker. A retry cut
    short by the deadline, or a quick check's single attempt, leaves it closed."""
    for policy in (CallPolicy(max_retries=0), CallPolicy(remaining_s=lambda: 1.0)):
        c = client(settings, always_503(), FakeClock(), llm_cache_enabled=False)
        with call_policy(policy), pytest.raises(RateLimitedError):
            ask(c)
        backend2 = ScriptedBackend()
        c.backend = backend2
        assert ask(c)[0].value == "X" and backend2.calls == 1  # not blocked by a breaker


def test_the_full_retry_budget_still_opens_the_circuit_breaker(settings) -> None:
    c = client(settings, always_503(), FakeClock())
    with pytest.raises(RateLimitedError):
        ask(c)  # 4 attempts, the setting's whole budget
    with pytest.raises(Exception, match="paused"):
        ask(c)  # nothing is sent while the breaker is open


def test_a_rate_wait_that_passes_the_deadline_sends_nothing(settings, monkeypatch) -> None:
    """Review Minor 4: the deadline is checked again after the rate-limit wait."""
    clock = FakeClock()
    deadline = clock.t + 50.0
    backend = always_503()
    c = client(settings, backend, clock)
    monkeypatch.setattr(c, "_wait", lambda info, events: clock.sleep(100.0))
    policy = CallPolicy(remaining_s=lambda: deadline - clock.time())
    with call_policy(policy), pytest.raises(DeadlineReachedError):
        ask(c)
    assert backend.calls == 0 and c.requests_sent == 0


def test_a_cache_cleared_while_a_call_runs_does_not_get_that_call_written(
    settings, tmp_path
) -> None:
    """Review of Phase 8, cache rows from a delete during a running question (D-076)."""
    holder = {}

    class ClearingBackend(ScriptedBackend):
        def invoke_structured(self, *a, **k):
            holder["client"].clear_cache()  # the owner deletes a document mid-call
            return super().invoke_structured(*a, **k)

    c = client(settings, ClearingBackend(), llm_cache_enabled=True,
               llm_cache_path=tmp_path / "cache.sqlite")  # fmt: skip
    holder["client"] = c
    ask(c)
    assert c.cache_store.clear_cache() == 0  # nothing was written for the call that overlapped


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


def test_a_policy_block_counts_the_calls_made_inside_it(settings) -> None:
    c = client(settings, ScriptedBackend(), llm_cache_enabled=True)
    with call_policy(CallPolicy()) as tally:
        ask(c)
        ask(c)  # a cache hit counts as a call too
    assert tally.count == 2
