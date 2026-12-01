"""Phase 8 Task 1 (D-075): the app keeps its model answers in its own cache file, and clearing it
can never touch the benchmark's saved answers or the shared request counter.
Every path is a temp folder (never the real storage/llm.sqlite)."""

from __future__ import annotations

import sqlite3

import pytest
from pydantic import BaseModel

from app.config import Settings, get_settings
from app.keys import ApiKeys
from app.llm import CacheScopeError, LLMClient, UsageStore
from app.wiring import app_settings, build_app_services
from tests.conftest import FakeClock, make_service


class Answer(BaseModel):
    value: str


class UpperBackend:
    def __init__(self) -> None:
        self.calls = 0

    def invoke_structured(self, model, schema, messages, temperature):
        self.calls += 1
        return schema(value=messages[-1][1].upper()), 40, 5


def temp_settings(tmp_path) -> Settings:
    return get_settings().model_copy(
        update={
            "storage_dir": tmp_path / "appdata",
            "usage_db_path": tmp_path / "storage" / "llm.sqlite",
            "llm_cache_path": None,
        }
    )


def count(path, table: str) -> int:
    con = sqlite3.connect(path)
    try:
        return con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    finally:
        con.close()


def test_app_settings_gives_the_app_its_own_cache_file(tmp_path) -> None:
    s = temp_settings(tmp_path)
    app = app_settings(s)
    assert app.llm_cache_path == tmp_path / "appdata" / "llm_cache.sqlite"
    assert app.usage_db_path == s.usage_db_path  # the daily counter stays shared (D-066)
    assert s.llm_cache_path is None  # the original is not changed


def test_app_settings_keeps_an_explicit_cache_path(tmp_path) -> None:
    s = temp_settings(tmp_path).model_copy(update={"llm_cache_path": tmp_path / "mine.sqlite"})
    assert app_settings(s).llm_cache_path == tmp_path / "mine.sqlite"


def test_app_services_use_the_app_cache_file(tmp_path, tokenizer) -> None:
    s = temp_settings(tmp_path)
    keys = ApiKeys()
    llm = LLMClient(app_settings(s), UsageStore(s.usage_db_path), UpperBackend(), FakeClock(),
                    keys=keys)  # fmt: skip
    ingestion = make_service(s, tokenizer, llm, auto_summarize=False)
    services = build_app_services(s, ingestion=ingestion, llm=llm, keys=keys)
    assert services.llm.cache_store.path == tmp_path / "appdata" / "llm_cache.sqlite"
    assert services.llm.usage.path == s.usage_db_path


def test_clear_cache_removes_cached_answers_and_keeps_the_counter(tmp_path) -> None:
    s = app_settings(temp_settings(tmp_path))
    llm = LLMClient(s, UsageStore(s.usage_db_path), UpperBackend(), FakeClock())
    llm.structured("generator", Answer, [("human", "one")], "v1", label="t")
    llm.structured("generator", Answer, [("human", "two")], "v1", label="t")
    assert count(s.llm_cache_path, "llm_cache") == 2
    assert count(s.usage_db_path, "usage") == 1
    assert llm.clear_cache() == 2
    assert count(s.llm_cache_path, "llm_cache") == 0
    assert count(s.usage_db_path, "usage") == 1  # the request counter is untouched


def test_clear_cache_refuses_the_shared_usage_file(tmp_path) -> None:
    s = temp_settings(tmp_path)  # no separate cache: the cache IS the usage file
    llm = LLMClient(s, UsageStore(s.usage_db_path), UpperBackend(), FakeClock())
    llm.structured("generator", Answer, [("human", "one")], "v1", label="t")
    with pytest.raises(CacheScopeError):
        llm.clear_cache()
    assert count(s.usage_db_path, "llm_cache") == 1  # nothing was deleted


def test_clear_cache_refuses_when_the_cache_path_is_the_usage_path(tmp_path) -> None:
    s = temp_settings(tmp_path).model_copy(
        update={"llm_cache_path": tmp_path / "storage" / "llm.sqlite"}
    )
    llm = LLMClient(s, UsageStore(s.usage_db_path), UpperBackend(), FakeClock())
    llm.structured("generator", Answer, [("human", "one")], "v1", label="t")
    with pytest.raises(CacheScopeError):
        llm.clear_cache()
    assert count(s.usage_db_path, "llm_cache") == 1


def test_phase_8_settings_have_their_defaults() -> None:
    s = get_settings()
    assert s.question_time_limit_seconds == 180.0
    assert s.validate_timeout_seconds == 30.0
    assert s.quick_check_questions == 3
