"""Phase 6 (D-066): a key is checked with a model listing before it is used."""

from __future__ import annotations

from app.config import ROLE_MODEL_FIELDS, get_settings
from app.keys import check_key

KEY = "AIzaFAKE-check-key-33333333333333333333"


def all_models() -> list[str]:
    s = get_settings()
    return sorted({getattr(s, f) for f in ROLE_MODEL_FIELDS})


def lister_of(names: list[str], seen: list[str] | None = None):
    def lister(key: str) -> list[str]:
        if seen is not None:
            seen.append(key)
        return names

    return lister


def test_a_key_that_lists_every_configured_model_is_ok() -> None:
    seen: list[str] = []
    result = check_key(f"  {KEY} ", get_settings(), lister_of(all_models() + ["other"], seen))
    assert result.ok and result.missing_models == [] and seen == [KEY]


def test_an_empty_key_is_refused_without_listing() -> None:
    seen: list[str] = []
    result = check_key("   ", get_settings(), lister_of(all_models(), seen))
    assert not result.ok and seen == [] and "empty" in result.message


def test_a_missing_model_is_reported() -> None:
    models = all_models()
    result = check_key(KEY, get_settings(), lister_of(models[1:]))
    assert not result.ok and result.missing_models == [models[0]]


def test_an_invalid_key_reports_googles_text_without_the_key() -> None:
    def lister(key: str) -> list[str]:
        raise RuntimeError(f"400 INVALID_ARGUMENT: API key not valid. key={key}")

    result = check_key(KEY, get_settings(), lister)
    assert not result.ok and "API key not valid" in result.message
    assert KEY not in result.message


def test_a_network_error_is_reported() -> None:
    def lister(key: str) -> list[str]:
        raise OSError("connection refused")

    result = check_key(KEY, get_settings(), lister)
    assert not result.ok and "connection refused" in result.message


def test_the_model_listing_has_a_timeout(monkeypatch) -> None:  # pre-Phase-7 review, C5
    import google.genai as genai

    from app.keys import KEY_CHECK_TIMEOUT_MS, google_lister

    seen = {}

    class FakeClient:
        def __init__(self, **kwargs):
            seen.update(kwargs)
            self.models = type("M", (), {"list": staticmethod(lambda: [])})()

    monkeypatch.setattr(genai, "Client", FakeClient)
    assert google_lister("k") == []
    assert seen["http_options"].timeout == KEY_CHECK_TIMEOUT_MS == 15_000


def test_a_listing_that_times_out_is_a_clear_refusal() -> None:
    import httpx

    def slow(key):
        raise httpx.ReadTimeout("timed out")

    out = check_key("AIza-slow", get_settings(), slow)
    assert not out.ok and "timed out" in out.message and "AIza-slow" not in out.message
