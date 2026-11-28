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


def test_defaults_are_the_phase3_winner() -> None:
    """D-046: hybrid + neighbor expansion (window 1) + context budget, no reranker. The
    Phase 2 baseline pins its own settings (tests/unit/test_baseline_pinned.py)."""
    s = Settings()
    assert (s.retrieval_mode, s.reranker) == ("hybrid", "none")
    assert (s.neighbor_expansion, s.neighbor_window) == (True, 1)
    assert (s.context_budget, s.context_budget_tokens) == (True, 3000)


def test_keyword_pool_default_is_final_k_minus_1() -> None:
    """D-047: all three keep rules passed, so hybrid asks keyword search for 4 chunks."""
    s = Settings()
    assert (s.hybrid_candidates, s.fts_candidates) == (25, s.rerank_keep - 1) == (25, 4)


def test_retrieval_mode_is_validated() -> None:
    assert Settings(retrieval_mode="hybrid").retrieval_mode == "hybrid"
    with pytest.raises(ValidationError):
        Settings(retrieval_mode="bm25-only")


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


def test_reranker_runs_on_cpu_with_a_512_token_window() -> None:
    """Explicit device so timings repeat; 512 is bge-reranker-base's window (D-003)."""
    s = Settings()
    assert s.reranker_device == "cpu"
    assert s.reranker_max_tokens == 512


def test_reranker_reads_the_body_by_default() -> None:
    assert Settings().reranker_text == "text"
    assert Settings(reranker_text="embed_text").reranker_text == "embed_text"
    with pytest.raises(ValidationError):
        Settings(reranker_text="title")


def test_neighbor_expansion_can_be_switched_off() -> None:
    assert Settings(neighbor_expansion=False).neighbor_expansion is False


def test_group3_settings() -> None:
    """Phase 4 group 3 limits (D-060): comparison and overview settings, splitter role."""
    s = Settings()
    assert s.max_comparison_targets == 4
    assert s.comparison_k == 3
    assert s.overview_sentences_per_doc == 5
    assert (s.overview_min_score, s.overview_margin) == (0.57, 0.06)  # eval/overview_tune.py
    assert s.splitter_model == "gemini-3.5-flash-lite"
    assert s.isrel_prompt == 2
    assert "splitter_model" in ROLE_MODEL_FIELDS
    assert s.splitter_model not in s.blocked_models


def test_generate_prompt_setting() -> None:  # D-062 adoption rule failed (T04 not verified)
    assert Settings().generate_prompt == 1


def test_issup_prompt_setting() -> None:  # D-063: v2 only after its adoption rule passes
    assert Settings().issup_prompt == 1


def test_config_has_history_settings() -> None:
    """Phase 5 (D-064): history window and condense limits, each validated above 0."""
    s = Settings()
    assert (s.chat_history_turns, s.chat_turn_max_chars, s.condense_max_chars) == (3, 1000, 500)
    for name in ("chat_history_turns", "chat_turn_max_chars", "condense_max_chars"):
        with pytest.raises(ValidationError):
            Settings(**{name: 0})


def test_condense_role_is_flash_lite_and_validated() -> None:  # D-012, D-064
    s = Settings()
    assert s.condense_model == "gemini-3.5-flash-lite"
    assert "condense_model" in ROLE_MODEL_FIELDS
    with pytest.raises(ValidationError):
        Settings(condense_model=s.blocked_models[0])


def test_usage_store_stays_in_storage_when_the_app_folder_moves(monkeypatch) -> None:
    """D-066: the app's data moves to /appdata, the daily counter and cache do not."""
    from app.config import PROJECT_ROOT

    assert Settings().usage_db_path == PROJECT_ROOT / "storage" / "llm.sqlite"
    monkeypatch.setenv("SELFRAG_STORAGE_DIR", "/tmp/elsewhere")
    get_settings.cache_clear()
    try:
        s = get_settings()
        assert s.usage_db_path == PROJECT_ROOT / "storage" / "llm.sqlite"
    finally:
        get_settings.cache_clear()


def test_get_llm_client_uses_usage_db_path(monkeypatch, tmp_path) -> None:
    import app.llm as llm_module

    monkeypatch.setenv("SELFRAG_USAGE_DB_PATH", str(tmp_path / "u.sqlite"))
    get_settings.cache_clear()
    monkeypatch.setattr(llm_module, "_client", None)
    try:
        llm_module.get_llm_client()
        assert (tmp_path / "u.sqlite").exists()
    finally:
        monkeypatch.setattr(llm_module, "_client", None)
        get_settings.cache_clear()
