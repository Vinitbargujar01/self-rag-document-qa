"""Phase 9 Task 4 (D-080): the container smoke check, run against the in-process test app (fake
embeddings, fake model, no network, no Gemini request). `scripts/docker_smoke.py` is what
`docker compose exec app python scripts/docker_smoke.py` runs against the real container."""

from __future__ import annotations

import pytest

from scripts.docker_smoke import COLLECTION, SmokeError, main, run_smoke
from tests.api_helpers import TOKEN, build_client


@pytest.fixture
def api(settings, tokenizer):
    client, _, backend = build_client(settings, tokenizer)
    return client, backend


def documents(client) -> list[dict]:
    out = []
    for collection in client.get("/collections").json():
        out += client.get(f"/collections/{collection['id']}/documents").json()
    return out


def test_smoke_passes_and_leaves_no_document_and_sends_no_request(api) -> None:
    client, backend = api
    run_smoke(client, TOKEN)
    assert [c["name"] for c in client.get("/collections").json()] == [COLLECTION]
    assert documents(client) == []
    assert backend.keys_used == []  # no summary, no question: 0 Gemini requests


def test_smoke_twice_reuses_its_collection(api) -> None:
    client, _ = api
    run_smoke(client, TOKEN)
    run_smoke(client, TOKEN)  # a second run is not a 409 duplicate collection
    assert [c["name"] for c in client.get("/collections").json()] == [COLLECTION]


def test_smoke_reports_a_wrong_token(api) -> None:
    client, _ = api
    with pytest.raises(SmokeError, match="token"):
        run_smoke(client, "wrong")


def test_smoke_cleans_up_when_the_document_is_not_ready_in_time(api) -> None:
    client, _ = api
    with pytest.raises(SmokeError, match="not ready"):
        run_smoke(client, TOKEN, timeout=0.0)
    assert documents(client) == []


def test_main_prints_smoke_ok(api, tmp_path, capsys) -> None:
    client, _ = api
    (tmp_path / ".token").write_text(TOKEN + "\n")
    assert main(["--folder", str(tmp_path)], client=client) == 0
    assert "SMOKE OK" in capsys.readouterr().out


def test_main_reports_a_wrong_token_in_one_line(api, tmp_path, capsys) -> None:
    client, _ = api
    (tmp_path / ".token").write_text("not-the-token")
    assert main(["--folder", str(tmp_path)], client=client) == 1
    out = capsys.readouterr().out.strip().splitlines()
    assert len(out) == 1 and out[0].startswith("SMOKE FAILED") and "not-the-token" not in out[0]


def test_main_reports_a_missing_token_file(tmp_path, capsys) -> None:
    assert main(["--folder", str(tmp_path / "nowhere")]) == 1
    assert "SMOKE FAILED" in capsys.readouterr().out
