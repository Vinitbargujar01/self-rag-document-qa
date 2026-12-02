"""Phase 8 Task 7 (D-075): the start-up check for the local embedding model. No download, no
network: `local_files_only` looks in the Hugging Face cache only."""

from __future__ import annotations

import pytest

from app.config import get_settings
from app.ingestion.embed import EMBEDDER_FILE_PATTERNS, ModelsMissingError, ensure_local_models

ONE_LINE = "Local models are missing. Run: uv run python scripts/fetch_models.py"


def test_a_model_that_is_not_cached_names_the_fetch_command() -> None:
    with pytest.raises(ModelsMissingError) as info:
        ensure_local_models("selfrag-test/not-a-cached-model")
    assert str(info.value) == ONE_LINE


def test_the_configured_embedding_model_is_cached_on_this_machine() -> None:
    ensure_local_models(
        get_settings().embedding_model
    )  # raises if scripts/fetch_models.py was not run


def test_the_start_check_and_the_fetch_script_look_for_the_same_files() -> None:
    import scripts.fetch_models as fetch

    assert fetch.EMBEDDER_FILE_PATTERNS == EMBEDDER_FILE_PATTERNS


def test_a_half_finished_model_download_is_reported_as_missing(tmp_path, monkeypatch) -> None:
    """A snapshot with config.json but no weights (an interrupted download) is not usable."""
    import huggingface_hub

    snap = tmp_path / "snap"
    snap.mkdir()
    (snap / "config.json").write_text("{}")
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: str(snap))
    with pytest.raises(ModelsMissingError) as info:
        ensure_local_models("selfrag-test/half")
    assert str(info.value) == ONE_LINE
    (snap / "config.json").unlink()
    (snap / "model.safetensors").write_bytes(b"x")
    with pytest.raises(ModelsMissingError):  # weights without the settings are not usable either
        ensure_local_models("selfrag-test/half")
    (snap / "config.json").write_text("{}")
    ensure_local_models("selfrag-test/half")  # complete now: no error
