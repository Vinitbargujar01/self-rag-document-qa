"""Per-attempt LLM log (D-036). Fake backend and clock; no network."""

import importlib.util
from datetime import datetime
from pathlib import Path

import pytest

from app.ingestion.chunk import Chunk
from app.ingestion.summarize import summarize_document
from app.llm import (
    BudgetExceededError,
    GeminiBackend,
    LLMClient,
    ProviderUnavailableError,
    RateLimitedError,
    UsageStore,
)
from tests.conftest import FakeClock, FakeSummaryBackend
from tests.unit.test_llm import MODEL, Answer, ScriptedBackend, client, wrapped

ROOT = Path(__file__).resolve().parents[2]


def attempts(c: LLMClient) -> list[dict]:
    return c.usage.attempt_rows()


def sent_total(c: LLMClient) -> int:
    return sum(r["sent"] for r in attempts(c))


class ModeBackend(ScriptedBackend):
    def output_mode(self, model: str) -> str:
        return "json_schema"


def test_success_writes_one_ok_row(settings) -> None:
    c = client(settings, ModeBackend())
    c.structured("summarizer", Answer, [("system", "sys"), ("human", "hello")], "v1", label="ctl")
    [row] = attempts(c)
    assert row["outcome"] == "ok" and row["blocked"] is None and row["sent"] == 1
    assert (row["label"], row["output_mode"], row["model"]) == ("ctl", "json_schema", MODEL)
    assert row["input_chars"] == len("sys") + len("hello")
    assert (row["input_tokens"], row["output_tokens"]) == (40, 5)
    assert row["attempt"] == 1 and row["status_code"] is None and row["error"] is None
    assert row["duration_ms"] is not None and row["duration_ms"] >= 0
    utc, pt = datetime.fromisoformat(row["ts_utc"]), datetime.fromisoformat(row["ts_pt"])
    assert utc == pt and utc.utcoffset().total_seconds() == 0
    assert row["day_pt"] == UsageStore.today() == pt.date().isoformat()


def test_label_defaults_to_the_role(settings) -> None:
    c = client(settings, ScriptedBackend())
    c.structured("summarizer", Answer, [("human", "x")], "v1")
    assert attempts(c)[0]["label"] == "summarizer"


def test_every_retry_is_a_row_with_its_status(settings) -> None:
    backend = ScriptedBackend([Exception("503 UNAVAILABLE"), Exception("429 RESOURCE_EXHAUSTED")])
    c = client(settings, backend, FakeClock())
    c.structured("summarizer", Answer, [("human", "x")], "v1")
    rows = attempts(c)
    assert [r["attempt"] for r in rows] == [1, 2, 3]
    assert len({r["call_id"] for r in rows}) == 1
    assert [r["outcome"] for r in rows] == ["failed", "failed", "ok"]
    assert [r["status_code"] for r in rows] == [503, 429, None]
    assert rows[0]["error"].startswith("HTTP 503")
    assert rows[0]["input_tokens"] is None
    assert sent_total(c) == c.usage.requests_today(MODEL) == 3


def test_breaker_block_is_flagged_and_not_counted(settings) -> None:
    c = client(settings, ScriptedBackend([Exception("503")] * 5), FakeClock(), max_llm_retries=0)
    with pytest.raises(RateLimitedError):
        c.structured("summarizer", Answer, [("human", "a")], "v1")
    with pytest.raises(ProviderUnavailableError):
        c.structured("summarizer", Answer, [("human", "b")], "v1")
    failed, blocked = attempts(c)
    assert failed["outcome"] == "failed" and failed["sent"] == 1
    assert blocked["outcome"] == "blocked" and blocked["blocked"] == "circuit"
    assert blocked["sent"] == 0 and blocked["attempt"] == 0
    assert blocked["call_id"] != failed["call_id"]
    assert sent_total(c) == c.usage.requests_today(MODEL) == 1


def test_budget_block_is_flagged_and_not_counted(settings) -> None:
    c = client(
        settings, ScriptedBackend(), llm_cache_enabled=False, model_limits={MODEL: (1000, 10**9, 2)}
    )
    c.structured("summarizer", Answer, [("human", "q")], "v1")  # 90% of 2 -> budget 1
    with pytest.raises(BudgetExceededError):
        c.structured("summarizer", Answer, [("human", "q2")], "v1")
    rows = attempts(c)
    assert [(r["outcome"], r["blocked"], r["sent"]) for r in rows] == [
        ("ok", None, 1),
        ("blocked", "budget", 0),
    ]
    assert sent_total(c) == c.usage.requests_today(MODEL) == 1


def test_cache_hit_writes_no_row(settings) -> None:
    c = client(settings, ScriptedBackend())
    c.structured("summarizer", Answer, [("human", "x")], "v1")
    c.structured("summarizer", Answer, [("human", "x")], "v1")
    assert len(attempts(c)) == 1


def test_non_retryable_error_is_a_failed_row(settings) -> None:
    c = client(settings, ScriptedBackend([ValueError("bad schema")]))
    with pytest.raises(ValueError):
        c.structured("summarizer", Answer, [("human", "x")], "v1")
    [row] = attempts(c)
    assert row["outcome"] == "failed" and row["status_code"] is None
    assert row["error"] == "ValueError: bad schema"


def test_status_from_wrapped_error_and_text_capped(settings) -> None:
    error = wrapped(503, "UNAVAILABLE", "high demand " + "y" * 1000)
    c = client(settings, ScriptedBackend([error]), max_llm_retries=0)
    with pytest.raises(RateLimitedError):
        c.structured("summarizer", Answer, [("human", "x")], "v1")
    [row] = attempts(c)
    assert row["status_code"] == 503
    assert row["error"].startswith("HTTP 503 UNAVAILABLE: high demand")
    assert len(row["error"]) == 300


def test_log_can_be_switched_off(settings) -> None:
    c = client(settings, ScriptedBackend([Exception("503")]), llm_attempt_log_enabled=False)
    c.structured("summarizer", Answer, [("human", "x")], "v1")
    assert attempts(c) == [] and c.usage.requests_today(MODEL) == 2


def test_log_write_failure_never_breaks_the_call(settings, monkeypatch) -> None:
    c = client(settings, ScriptedBackend())

    def boom(**fields):
        raise RuntimeError("disk full")

    monkeypatch.setattr(c.usage, "record_attempt", boom)
    out, _ = c.structured("summarizer", Answer, [("human", "x")], "v1")
    assert out.value == "X" and c.usage.requests_today(MODEL) == 1


def test_retries_and_breaker_behave_as_before(settings) -> None:
    clock = FakeClock()
    backend = ScriptedBackend([Exception("503 UNAVAILABLE")] * 20)
    c = client(settings, backend, clock, max_llm_retries=3, circuit_cooldown_seconds=300)
    with pytest.raises(RateLimitedError):
        c.structured("summarizer", Answer, [("human", "a")], "v1")
    assert backend.calls == 4
    with pytest.raises(ProviderUnavailableError):
        c.structured("summarizer", Answer, [("human", "b")], "v1")
    assert backend.calls == 4 and c.usage.requests_today(MODEL) == 4
    clock.t += 301
    backend.errors.clear()
    out, _ = c.structured("summarizer", Answer, [("human", "c")], "v1")
    assert out.value == "C"
    outcomes = [(r["outcome"], r["blocked"]) for r in attempts(c)]
    assert outcomes == [("failed", None)] * 4 + [("blocked", "circuit"), ("ok", None)]
    assert sent_total(c) == c.usage.requests_today(MODEL) == 5


def test_output_mode_is_reported() -> None:
    backend = GeminiBackend(timeout=1.0)
    assert backend.output_mode("gemini-3.5-flash-lite") == "json_schema"
    assert backend.output_mode("gemma-4-31b-it") == "function_calling"


def test_backend_without_mode_logs_unknown(settings) -> None:
    c = client(settings, ScriptedBackend())
    c.structured("summarizer", Answer, [("human", "x")], "v1")
    assert attempts(c)[0]["output_mode"] == "unknown"


def _chunk(i: int) -> Chunk:
    text = f"passage {i} " + "x" * 4000  # batches are sized by text length
    return Chunk(f"c{i}", "d", i, text, "x", "text", ("S",), i + 1, None, None, 100)


def test_summarizer_labels_map_and_reduce(settings) -> None:
    c = LLMClient(
        settings, UsageStore(settings.storage_dir / "llm.sqlite"), FakeSummaryBackend(), FakeClock()
    )
    result = summarize_document(c, "T", "pdf", [_chunk(i) for i in range(3)], 4, batch_tokens=150)
    labels = [r["label"] for r in attempts(c)]
    assert result.llm_steps > 1
    assert labels == ["summary map"] * (result.llm_steps - 1) + ["summary reduce"]


def _usage_module():
    spec = importlib.util.spec_from_file_location("usage_script", ROOT / "scripts" / "usage.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_usage_script_formats_attempts(settings) -> None:
    c = client(settings, ScriptedBackend([Exception("503 UNAVAILABLE")]), max_llm_retries=0)
    with pytest.raises(RateLimitedError):
        c.structured("summarizer", Answer, [("human", "a")], "v1", label="summary map")
    with pytest.raises(ProviderUnavailableError):
        c.structured("summarizer", Answer, [("human", "b")], "v1", label="summary reduce")
    text = _usage_module().format_attempts(attempts(c))
    header = text.splitlines()[0]
    for column in ("time (PT)", "label", "mode", "chars", "outcome", "code", "ms", "error"):
        assert column in header
    assert "summary map" in text and "503" in text
    assert "blocked:circuit" in text
    assert _usage_module().format_attempts([]).endswith("(no attempts recorded)")
