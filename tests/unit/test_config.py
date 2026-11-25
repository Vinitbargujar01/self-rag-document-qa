import pytest
from pydantic import ValidationError

from app.config import ROLE_MODEL_FIELDS, Settings, get_settings


def test_caps_match_rule_13() -> None:
    s = Settings()
    assert (s.max_rewrites, s.max_revisions, s.max_web_tries) == (2, 2, 1)
    assert 0 < s.max_llm_calls_per_question <= 25
    assert s.web_search_enabled is False
    assert s.temperature == 0.0


def test_chunks_fit_embedding_window() -> None:
    s = Settings()
    assert s.chunk_target_tokens < s.embedding_max_tokens
    assert 0.10 <= s.chunk_overlap_ratio <= 0.15


def test_retrieval_ranges_follow_spec() -> None:
    s = Settings()
    assert 20 <= s.hybrid_candidates <= 30
    assert 4 <= s.rerank_keep <= 6


def test_env_override(monkeypatch) -> None:
    get_settings.cache_clear()
    monkeypatch.setenv("SELFRAG_MAX_LLM_CALLS_PER_QUESTION", "7")
    monkeypatch.setenv("SELFRAG_ISSUP_MODEL", "gemma-4-31b-it")
    try:
        s = get_settings()
        assert s.max_llm_calls_per_question == 7
        assert s.issup_model == "gemma-4-31b-it"
    finally:
        get_settings.cache_clear()


def test_no_secret_fields() -> None:
    assert not any("key" in name or "secret" in name for name in Settings.model_fields)


def test_no_role_uses_a_20_rpd_model() -> None:
    s = Settings()
    for field in ROLE_MODEL_FIELDS:
        assert getattr(s, field) not in s.blocked_models
        assert getattr(s, field) in s.model_limits


def test_blocked_model_is_rejected() -> None:
    with pytest.raises(ValidationError, match="blocked"):
        Settings(generator_model="gemini-3.8-flash")


def test_daily_budget_stops_before_limit() -> None:
    s = Settings()
    rpd = s.model_limits["gemini-3.5-flash-lite"][2]
    assert int(rpd * s.daily_budget_fraction) == 450


def test_chunk_max_fits_embedding_window() -> None:
    s = Settings()
    assert s.chunk_target_tokens <= s.chunk_max_tokens < s.embedding_max_tokens
