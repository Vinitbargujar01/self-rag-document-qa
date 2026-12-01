"""Phase 6 security (D-066): only the app's own UI can call the API; owners stay apart
(rule 20); a delete leaves nothing (rule 21); bad uploads are refused; the key never leaks."""

from __future__ import annotations

import logging
import time

import pytest
from fastapi.testclient import TestClient

from tests.api_helpers import BAD_KEY, KEY_A, TOKEN, build_client
from tests.conftest import build_index, corpus_bytes

pytestmark = pytest.mark.security


@pytest.fixture
def api(settings, tokenizer):
    return build_client(settings, tokenizer)


def test_a_request_without_the_token_is_refused(api) -> None:
    client, _, _ = api
    bare = TestClient(client.app, base_url="http://127.0.0.1")
    assert bare.get("/health").status_code == 403
    assert bare.get("/health", headers={"X-SelfRAG-Token": "wrong"}).status_code == 403
    assert bare.put("/settings/api-key", json={"key": KEY_A}).status_code == 403


def test_a_foreign_host_header_is_refused(api) -> None:
    client, _, _ = api
    evil = TestClient(
        client.app, base_url="http://evil.example", headers={"X-SelfRAG-Token": TOKEN}
    )
    assert evil.get("/health").status_code == 400
    local = TestClient(client.app, base_url="http://localhost", headers={"X-SelfRAG-Token": TOKEN})
    assert local.get("/health").status_code == 200


def test_no_cross_origin_requests_are_allowed(api) -> None:
    client, _, _ = api
    res = client.options(
        "/settings/api-key",
        headers={"Origin": "http://evil.example", "Access-Control-Request-Method": "PUT"},
    )
    assert "access-control-allow-origin" not in {k.lower() for k in res.headers}


def test_another_owners_records_are_not_found(api) -> None:
    client, services, _ = api
    cid, ids = build_index(services.ingestion, "someone-else", ["px114_maintenance_log.txt"])
    doc = ids["px114_maintenance_log.txt"]
    assert client.get(f"/collections/{cid}/documents").status_code == 404
    assert client.get(f"/documents/{doc}/report").status_code == 404
    assert client.delete(f"/documents/{doc}").status_code == 404
    assert (
        client.post(f"/collections/{cid}/conversations", json={"first_question": "q"}).status_code
        == 404
    )
    conv = services.chats.start("someone-else", cid, "q")
    assert client.get(f"/conversations/{conv}/messages").status_code == 404
    assert services.ingestion.list_documents("someone-else", cid)  # still there


def test_an_owner_sent_in_the_request_is_ignored(api) -> None:
    client, services, _ = api
    res = client.post("/collections", json={"name": "x", "owner_id": "someone-else"})
    assert res.status_code == 200
    assert services.ingestion.list_collections(services.settings.default_owner_id)
    assert services.ingestion.list_collections("someone-else") == []


def test_delete_through_the_api_leaves_nothing_behind(api) -> None:
    client, services, _ = api
    cid = client.post("/collections", json={"name": "c"}).json()["id"]
    doc = client.post(
        f"/collections/{cid}/documents", params={"filename": "px114_maintenance_log.txt"},
        content=corpus_bytes("px114_maintenance_log.txt"),
    ).json()["document_id"]  # fmt: skip
    for _ in range(600):
        if client.get(f"/collections/{cid}/documents").json()[0]["status"] == "ready":
            break
        time.sleep(0.05)
    owner = services.settings.default_owner_id
    assert client.delete(f"/documents/{doc}").status_code == 200
    db = services.ingestion.db
    for table in ("documents", "chunks", "jobs", "summaries", "summary_sentences"):
        key = "id" if table == "documents" else "document_id"
        assert db.one(f"SELECT 1 FROM {table} WHERE {key} = ?", (doc,)) is None, table
    assert db.one("SELECT 1 FROM chunks_fts WHERE document_id = ?", (doc,)) is None
    assert services.retriever.search(owner, cid, "PX-114", 5) == []
    files = services.settings.storage_dir / "files"
    assert not [p for p in files.rglob("*") if p.is_file()]


def test_an_oversized_upload_is_refused_with_413(settings, tokenizer) -> None:
    client, _, _ = build_client(settings.model_copy(update={"max_file_bytes": 100}), tokenizer)
    cid = client.post("/collections", json={"name": "c"}).json()["id"]
    res = client.post(
        f"/collections/{cid}/documents", params={"filename": "big.txt"}, content=b"x" * 101
    )
    assert res.status_code == 413
    assert client.get(f"/collections/{cid}/documents").json() == []


def test_a_wrong_file_type_is_refused_with_422(api) -> None:
    client, _, _ = api
    cid = client.post("/collections", json={"name": "c"}).json()["id"]
    res = client.post(
        f"/collections/{cid}/documents", params={"filename": "notes.txt"},
        content=b"MZ\x90\x00\x03\x00\x00\x00 fake executable",
    )  # fmt: skip
    assert res.status_code == 422 and res.json()["error"] == "UploadRejectedError"


def test_the_key_never_appears_in_a_response_or_the_log(api, caplog) -> None:
    client, _, _ = api
    with caplog.at_level(logging.DEBUG):
        bodies = [
            client.put("/settings/api-key", json={"key": KEY_A}),
            client.get("/settings/api-key"),
            client.get("/health"),
            client.get("/usage"),
            client.put("/settings/api-key", json={"key": BAD_KEY}),
        ]
    for res in bodies:
        assert KEY_A not in res.text and BAD_KEY not in res.text
        assert all(KEY_A not in v for v in res.headers.values())
    assert KEY_A not in caplog.text and BAD_KEY not in caplog.text


def test_a_malformed_key_request_does_not_echo_the_body(api) -> None:
    client, _, _ = api
    res = client.put("/settings/api-key", json={"kee": KEY_A})
    assert res.status_code == 422 and KEY_A not in res.text
    res = client.put("/settings/api-key", content=f'{{"key": "{KEY_A}"'.encode())  # bad JSON
    assert res.status_code == 422 and KEY_A not in res.text


def test_feedback_on_another_owners_answer_is_not_found(api) -> None:
    """Rule 20: another owner's message looks exactly like a message that does not exist."""
    from app.storage.chats import Turn

    client, services, _ = api
    cid, _ = build_index(services.ingestion, "someone-else", ["px114_maintenance_log.txt"])
    conv = services.chats.start("someone-else", cid, "q")
    store = services.chats.store
    store.add_exchange("someone-else", conv, Turn("user", "q"),
                       Turn("assistant", "a", answer_kind="verified"))  # fmt: skip
    theirs = store.turns("someone-else", conv)[1].id
    assert client.put(f"/messages/{theirs}/feedback", json={"value": "up"}).status_code == 404
    assert store.turns("someone-else", conv)[1].feedback is None


def test_quick_check_on_another_owners_document_is_not_found(api) -> None:
    """Rule 20 (Phase 8 Task 11): another owner's document looks like one that does not exist,
    and nothing is sent to the model."""
    client, services, backend = api
    client.put("/settings/api-key", json={"key": KEY_A})
    cid, ids = build_index(services.ingestion, "someone-else", ["px114_maintenance_log.txt"])
    doc = ids["px114_maintenance_log.txt"]
    assert client.get(f"/documents/{doc}/quick-check-estimate").status_code == 404
    assert client.post(f"/documents/{doc}/quick-check").status_code == 404
    assert backend.keys_used == []
