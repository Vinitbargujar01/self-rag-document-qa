"""Phase 6 (D-066): a key entered in the UI, held in memory, counted per key, never leaked."""

from __future__ import annotations

import contextlib
import logging
import threading

import pytest
from pydantic import BaseModel

from app.keys import ApiKeys, KeyBusyError, RedactingFilter, key_id, redact
from app.llm import LLMClient, NoApiKeyError, ProviderUnavailableError, UsageStore, provider_error
from tests.conftest import FakeClock

KEY_A = "AIzaFAKE-key-A-0000000000000000000000"
KEY_B = "AIzaFAKE-key-B-1111111111111111111111"
ENV_KEY = "AIzaFAKE-env-key-222222222222222222222"


class Answer(BaseModel):
    text: str


class KeyedBackend:
    """Records which key each call used; can fail for chosen keys."""

    def __init__(self, fail_for: set[str] | None = None) -> None:
        self.keys_used: list[str | None] = []
        self.fail_for = fail_for or set()

    def invoke_structured(self, model, schema, messages, temperature, api_key=None):
        secret = api_key.get_secret_value() if api_key is not None else None
        self.keys_used.append(secret)
        if secret in self.fail_for:
            raise RuntimeError(f"503 UNAVAILABLE: high demand for key {secret}")
        return schema(text="ok"), 10, 2


def client(settings, keys, backend, usage=None) -> LLMClient:
    usage = usage or UsageStore(settings.storage_dir / "llm.sqlite")
    return LLMClient(settings, usage, backend, FakeClock(), keys=keys)


def ask(llm: LLMClient, text: str = "q"):
    return llm.structured("analyze", Answer, [("human", text)], "v1")


def no_cache(settings):
    return settings.model_copy(update={"llm_cache_enabled": False, "max_llm_retries": 0})


# ------------------------------------------------------------------ the holder


def test_key_id_is_a_short_hash_never_the_key() -> None:
    kid = key_id(KEY_A)
    assert len(kid) == 16 and KEY_A not in kid and kid == key_id(KEY_A)
    assert key_id(KEY_A) != key_id(KEY_B)


def test_source_order_ui_then_environment_then_none() -> None:
    env: dict[str, str] = {}
    keys = ApiKeys(env=lambda: env.get("GOOGLE_API_KEY"))
    assert keys.status() == {"source": "none", "key_id": None}
    env["GOOGLE_API_KEY"] = ENV_KEY
    assert keys.status() == {"source": "env", "key_id": key_id(ENV_KEY)}
    keys.set(KEY_A)
    assert keys.status() == {"source": "ui", "key_id": key_id(KEY_A)}
    keys.clear()
    assert keys.status()["source"] == "env"


def test_set_strips_whitespace_and_refuses_empty() -> None:
    keys = ApiKeys(env=lambda: None)
    keys.set(f"  {KEY_A}\n")
    assert keys.current().secret.get_secret_value() == KEY_A
    with pytest.raises(ValueError):
        keys.set("   ")


def test_status_and_repr_never_show_the_key() -> None:
    keys = ApiKeys(env=lambda: None)
    keys.set(KEY_A)
    assert KEY_A not in repr(keys.current()) and KEY_A not in str(keys.status())


def test_ui_key_equal_to_environment_key_uses_the_environment_counter() -> None:
    keys = ApiKeys(env=lambda: ENV_KEY)
    assert keys.current().counter is None
    keys.set(ENV_KEY)
    assert keys.current().counter is None
    keys.set(KEY_A)
    assert keys.current().counter == key_id(KEY_A)


def test_key_change_is_refused_while_work_is_in_flight() -> None:
    keys = ApiKeys(env=lambda: None)
    keys.set(KEY_A)
    with keys.hold():
        with pytest.raises(KeyBusyError):
            keys.set(KEY_B)
        with pytest.raises(KeyBusyError):
            keys.clear()
    keys.set(KEY_B)
    assert keys.status()["key_id"] == key_id(KEY_B)


# ------------------------------------------------------------------ the client


def test_next_call_after_a_switch_uses_the_new_key(settings) -> None:
    keys, backend = ApiKeys(env=lambda: None), KeyedBackend()
    llm = client(no_cache(settings), keys, backend)
    keys.set(KEY_A)
    ask(llm, "one")
    keys.set(KEY_B)
    ask(llm, "two")
    assert backend.keys_used == [KEY_A, KEY_B]


def test_each_key_has_its_own_daily_counter(settings) -> None:
    s = no_cache(settings)
    usage = UsageStore(s.storage_dir / "llm.sqlite")
    keys = ApiKeys(env=lambda: ENV_KEY)
    llm = client(s, keys, KeyedBackend(), usage)
    ask(llm, "env 1")
    keys.set(KEY_A)
    ask(llm, "a 1")
    ask(llm, "a 2")
    model = s.analyze_model
    assert usage.requests_today(model) == 1  # the environment key's counter (old table)
    assert usage.requests_today(model, key_id(KEY_A)) == 2
    assert usage.requests_today(model, key_id(KEY_B)) == 0


def test_daily_cap_applies_per_key(settings) -> None:
    s = no_cache(settings)
    usage = UsageStore(s.storage_dir / "llm.sqlite")
    keys = ApiKeys(env=lambda: ENV_KEY)
    llm = client(s, keys, KeyedBackend(), usage)
    model = s.analyze_model
    budget = llm.daily_budget(model)
    for _ in range(budget):
        usage.record_request(model)  # the environment key is used up
    from app.llm import BudgetExceededError

    with pytest.raises(BudgetExceededError):
        ask(llm, "env")
    keys.set(KEY_A)
    ask(llm, "a")  # another key still has its own budget


def test_an_open_circuit_on_one_key_leaves_another_working(settings) -> None:
    keys = ApiKeys(env=lambda: None)
    llm = client(no_cache(settings), keys, KeyedBackend(fail_for={KEY_A}))
    keys.set(KEY_A)
    with pytest.raises(RuntimeError):
        ask(llm, "a")
    with pytest.raises(ProviderUnavailableError):
        ask(llm, "a again")
    keys.set(KEY_B)
    parsed, _ = ask(llm, "b")
    assert parsed.text == "ok"


def test_no_key_sends_nothing(settings) -> None:
    s = no_cache(settings)
    usage = UsageStore(s.storage_dir / "llm.sqlite")
    backend = KeyedBackend()
    llm = client(s, ApiKeys(env=lambda: None), backend, usage)
    with pytest.raises(NoApiKeyError):
        ask(llm)
    assert backend.keys_used == [] and usage.requests_today(s.analyze_model) == 0


def test_a_cache_hit_needs_no_key(settings) -> None:
    keys = ApiKeys(env=lambda: None)
    keys.set(KEY_A)
    backend = KeyedBackend()
    llm = client(settings, keys, backend)
    ask(llm, "same")
    keys.clear()
    parsed, info = ask(llm, "same")
    assert info.cached and parsed.text == "ok" and backend.keys_used == [KEY_A]


def test_without_a_holder_the_backend_is_called_as_before(settings) -> None:
    class OldBackend:
        def invoke_structured(self, model, schema, messages, temperature):
            return schema(text="old"), 1, 1

    llm = LLMClient(
        no_cache(settings), UsageStore(settings.storage_dir / "llm.sqlite"), OldBackend(),
        FakeClock(),
    )  # fmt: skip
    assert ask(llm)[0].text == "old"


def test_attempt_rows_carry_the_key_id_never_the_key(settings) -> None:
    s = no_cache(settings)
    usage = UsageStore(s.storage_dir / "llm.sqlite")
    keys = ApiKeys(env=lambda: None)
    keys.set(KEY_A)
    llm = client(s, keys, KeyedBackend(fail_for={KEY_A}), usage)
    with pytest.raises(RuntimeError):
        ask(llm)
    rows = usage.attempt_rows()
    assert rows and rows[-1]["key_id"] == key_id(KEY_A)
    assert all(KEY_A not in str(v) for row in rows for v in row.values())


# ------------------------------------------------------------------ redaction


def test_provider_error_redacts_a_known_key() -> None:
    keys = ApiKeys(env=lambda: None)
    keys.set(KEY_A)
    text = provider_error(RuntimeError(f"400 INVALID_ARGUMENT: key {KEY_A} not valid"))
    assert KEY_A not in text and "***" in text
    assert KEY_A not in redact(f"x {KEY_A} y")


def test_logging_filter_redacts_keys(caplog) -> None:
    keys = ApiKeys(env=lambda: None)
    keys.set(KEY_B)
    logger = logging.getLogger("selfrag.test.redact")
    logger.addFilter(RedactingFilter())
    with caplog.at_level(logging.WARNING, logger="selfrag.test.redact"):
        logger.warning("failed with %s", KEY_B)
        logger.warning(f"inline {KEY_B}")
    assert KEY_B not in caplog.text and "***" in caplog.text


def test_concurrent_calls_and_switches_never_crash(settings) -> None:
    keys = ApiKeys(env=lambda: None)
    keys.set(KEY_A)
    llm = client(no_cache(settings), keys, KeyedBackend())
    errors: list[BaseException] = []

    def worker(n: int) -> None:
        try:
            for i in range(20):
                ask(llm, f"{n}-{i}")
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    def switcher() -> None:
        for i in range(40):
            with contextlib.suppress(KeyBusyError):
                keys.set(KEY_A if i % 2 else KEY_B)

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(3)]
    threads.append(threading.Thread(target=switcher))
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []


def test_key_usage_rows_list_each_ui_key_by_id(settings) -> None:
    s = no_cache(settings)
    usage = UsageStore(s.storage_dir / "llm.sqlite")
    keys = ApiKeys(env=lambda: None)
    llm = client(s, keys, KeyedBackend(), usage)
    keys.set(KEY_A)
    ask(llm, "a")
    rows = usage.key_usage_rows(usage.today())
    assert [(r[1], r[2], r[3]) for r in rows] == [(key_id(KEY_A), s.analyze_model, 1)]
    assert all(KEY_A not in str(v) for row in rows for v in row)
