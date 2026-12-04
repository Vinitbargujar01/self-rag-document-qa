"""Phase 6 (D-066): the HTTP API over the real services, with fakes. No network."""

from __future__ import annotations

import contextlib
import time

import pytest

from app.keys import key_id
from tests.api_helpers import BAD_KEY, KEY_A, KEY_B, build_client, sse_events
from tests.conftest import corpus_bytes

TXT = "px114_maintenance_log.txt"


@pytest.fixture
def api(settings, tokenizer):
    # the quick-check values are pinned so an exported SELFRAG_* variable cannot change them
    pinned = settings.model_copy(
        update={"quick_check_questions": 3, "max_llm_calls_per_question": 20}
    )
    return build_client(pinned, tokenizer)


def upload(client, cid, name=TXT, data=None):
    return client.post(
        f"/collections/{cid}/documents",
        params={"filename": name},
        content=corpus_bytes(name) if data is None else data,
        headers={"Content-Type": "application/octet-stream"},
    )


def wait_ready(client, cid, doc_id, timeout=30.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        docs = {d["id"]: d for d in client.get(f"/collections/{cid}/documents").json()}
        if docs[doc_id]["status"] in ("ready", "failed"):
            return docs[doc_id]
        time.sleep(0.05)
    raise AssertionError("document never became ready")


def collection(client, name="mine"):
    return client.post("/collections", json={"name": name}).json()["id"]


# ------------------------------------------------------------------ basics


def test_health_reports_the_key_source_without_the_key(api) -> None:
    client, _, _ = api
    body = client.get("/health").json()
    assert body["ok"] is True and body["key"] == {"source": "none", "key_id": None}


def test_collections_are_created_and_listed(api) -> None:
    client, _, _ = api
    cid = collection(client, "Reports")
    listed = client.get("/collections").json()
    assert [(c["id"], c["name"]) for c in listed] == [(cid, "Reports")]


def test_upload_needs_no_key_and_sends_nothing(api) -> None:
    client, _, backend = api
    cid = collection(client)
    res = upload(client, cid)
    assert res.status_code == 200 and res.json()["status"] == "queued"
    doc = wait_ready(client, cid, res.json()["document_id"])
    assert doc["status"] == "ready" and doc["summary_status"] == "skipped"
    assert backend.keys_used == []


def test_a_duplicate_upload_is_reported(api) -> None:
    client, _, _ = api
    cid = collection(client)
    first = upload(client, cid).json()
    wait_ready(client, cid, first["document_id"])
    again = upload(client, cid).json()
    assert again["status"] == "duplicate" and again["document_id"] == first["document_id"]


def test_report_estimate_summarize_and_delete(api) -> None:
    client, services, _ = api
    cid = collection(client)
    doc_id = upload(client, cid).json()["document_id"]
    wait_ready(client, cid, doc_id)
    report = client.get(f"/documents/{doc_id}/report").json()
    assert report["file_name"] == TXT and report["summary_error"] == "not requested"
    estimate = client.get(f"/documents/{doc_id}/summary-estimate").json()
    assert estimate == {"estimate": 1, "max_requests": 1}  # retries 0 in the fixture
    assert client.post(f"/documents/{doc_id}/summarize").status_code == 428  # no key yet
    client.put("/settings/api-key", json={"key": KEY_A})
    assert client.post(f"/documents/{doc_id}/summarize").json() == {"summary_status": "done"}
    assert client.delete(f"/documents/{doc_id}").status_code == 200
    assert client.get(f"/collections/{cid}/documents").json() == []
    assert client.get(f"/documents/{doc_id}/report").status_code == 404


# ------------------------------------------------------------------ the key panel


def test_key_panel_set_change_and_remove(settings, tokenizer) -> None:
    client, _, _ = build_client(settings, tokenizer, env_key=KEY_B)
    assert client.get("/settings/api-key").json() == {"source": "env", "key_id": key_id(KEY_B)}
    res = client.put("/settings/api-key", json={"key": KEY_A})
    assert res.status_code == 200 and res.json() == {"source": "ui", "key_id": key_id(KEY_A)}
    removed = client.delete("/settings/api-key").json()
    assert removed == {"source": "env", "key_id": key_id(KEY_B)}


def test_a_bad_key_is_refused_and_the_old_key_stays(api) -> None:
    client, _, _ = api
    client.put("/settings/api-key", json={"key": KEY_A})
    res = client.put("/settings/api-key", json={"key": BAD_KEY})
    assert res.status_code == 422 and "API key not valid" in res.json()["message"]
    assert BAD_KEY not in res.text
    assert client.get("/settings/api-key").json()["key_id"] == key_id(KEY_A)


def test_usage_counts_the_active_key(api) -> None:
    client, services, _ = api
    client.put("/settings/api-key", json={"key": KEY_A})
    cid = collection(client)
    conv = client.post(f"/collections/{cid}/conversations", json={"first_question": "q"}).json()
    client.post(f"/conversations/{conv['id']}/ask", json={"question": "Which documents?"})
    usage = client.get("/usage").json()
    model = services.settings.analyze_model
    assert usage["key"]["key_id"] == key_id(KEY_A)
    [row] = [r for r in usage["models"] if r["model"] == model]
    assert row["requests_today"] == 1 and row["budget"] == services.llm.daily_budget(model)


# ------------------------------------------------------------------ chat


def test_ask_streams_trace_events_then_the_answer(api) -> None:
    client, _, _ = api
    client.put("/settings/api-key", json={"key": KEY_A})
    cid = collection(client)
    conv = client.post(f"/collections/{cid}/conversations", json={"first_question": "q"}).json()
    res = client.post(f"/conversations/{conv['id']}/ask", json={"question": "Which documents?"})
    assert res.status_code == 200 and res.headers["content-type"].startswith("text/event-stream")
    events = sse_events(res.text)
    kinds = [k for k, _ in events]
    assert kinds[-1] == "answer" and set(kinds[:-1]) == {"trace"}
    assert events[0][1]["node"] == "analyze_query"
    answer = events[-1][1]
    assert answer["conversation_id"] == conv["id"] and answer["trace"] == [
        e for _, e in events[:-1]
    ]
    messages = client.get(f"/conversations/{conv['id']}/messages").json()
    assert [m["role"] for m in messages] == ["user", "assistant"]
    listed = client.get(f"/collections/{cid}/conversations").json()
    assert [c["id"] for c in listed] == [conv["id"]]


def test_ask_without_a_key_is_refused_before_anything_is_sent(api) -> None:
    client, _, backend = api
    cid = collection(client)
    conv = client.post(f"/collections/{cid}/conversations", json={"first_question": "q"}).json()
    res = client.post(f"/conversations/{conv['id']}/ask", json={"question": "Which documents?"})
    assert res.status_code == 428 and backend.keys_used == []
    assert client.get(f"/conversations/{conv['id']}/messages").json() == []


def test_a_provider_failure_becomes_an_error_event_and_nothing_is_stored(api) -> None:
    from tests.conftest import ProviderError

    client, _, backend = api
    client.put("/settings/api-key", json={"key": KEY_A})
    cid = collection(client)
    conv = client.post(f"/collections/{cid}/conversations", json={"first_question": "q"}).json()
    backend.fail_with = ProviderError(503, "UNAVAILABLE", f"high demand ({KEY_A})")
    res = client.post(f"/conversations/{conv['id']}/ask", json={"question": "Which documents?"})
    assert res.status_code == 503
    body = res.json()
    assert "503" in body["message"] and KEY_A not in res.text
    assert client.get(f"/conversations/{conv['id']}/messages").json() == []


def test_the_key_cannot_change_while_a_question_runs(api) -> None:
    client, services, _ = api
    client.put("/settings/api-key", json={"key": KEY_A})
    with services.keys.hold():
        res = client.put("/settings/api-key", json={"key": KEY_B})
        assert res.status_code == 409
        assert client.delete("/settings/api-key").status_code == 409
    assert client.get("/settings/api-key").json()["key_id"] == key_id(KEY_A)


def test_asking_while_an_ingestion_job_runs_works(api) -> None:
    client, _, _ = api
    client.put("/settings/api-key", json={"key": KEY_A})
    cid = collection(client)
    doc = upload(client, cid, "lake_orvane_field_notes.md").json()
    conv = client.post(f"/collections/{cid}/conversations", json={"first_question": "q"}).json()
    res = client.post(f"/conversations/{conv['id']}/ask", json={"question": "Which documents?"})
    assert res.status_code == 200 and sse_events(res.text)[-1][0] == "answer"
    wait_ready(client, cid, doc["document_id"])


def test_a_document_filter_outside_the_collection_is_refused(api) -> None:
    client, _, _ = api
    client.put("/settings/api-key", json={"key": KEY_A})
    cid = collection(client)
    conv = client.post(f"/collections/{cid}/conversations", json={"first_question": "q"}).json()
    res = client.post(
        f"/conversations/{conv['id']}/ask", json={"question": "q", "doc_ids": ["nope"]}
    )
    assert res.status_code == 422


# ------------------------------------------- Phase 8 Task 7 (D-075): the upload limit, start-up


def test_upload_at_the_limit_is_accepted_and_one_byte_over_is_refused(settings, tokenizer) -> None:
    """Review Focus 4: exactly the limit passes the size check; one byte more is a 413."""
    client, _, _ = build_client(settings.model_copy(update={"max_file_bytes": 4096}), tokenizer)
    cid = collection(client)
    at_limit = upload(client, cid, "at.txt", data=b"a" * 4096)
    assert at_limit.status_code == 200 and at_limit.json()["status"] == "queued"
    over = upload(client, cid, "over.txt", data=b"b" * 4097)
    assert over.status_code == 413 and "4096" in over.json()["detail"]


def test_start_up_without_local_models_exits_with_one_line(settings, monkeypatch) -> None:
    import app.api.main as main

    missing = settings.model_copy(update={"embedding_model": "selfrag-test/not-a-cached-model"})
    monkeypatch.setattr(main, "get_settings", lambda: missing)

    def touched(*args, **kwargs):
        raise AssertionError("start-up touched storage before the model check")

    monkeypatch.setattr(main, "check_app_storage", touched)
    monkeypatch.setattr(main, "install_redaction", touched)
    with pytest.raises(SystemExit) as info:
        main.create_from_env()
    assert str(info.value) == "Local models are missing. Run: uv run python scripts/fetch_models.py"


# ------------------------------------------- Phase 8 Task 9 (D-075): feedback on answers


def asked(client):
    """A conversation with one answered question; returns (conversation id, answer event)."""
    client.put("/settings/api-key", json={"key": KEY_A})
    cid = collection(client)
    conv = client.post(f"/collections/{cid}/conversations", json={"first_question": "q"}).json()
    res = client.post(f"/conversations/{conv['id']}/ask", json={"question": "Which documents?"})
    return conv["id"], sse_events(res.text)[-1][1]


def test_feedback_round_trip_via_the_api(api) -> None:
    client, _, _ = api
    conv, answer = asked(client)
    mid = answer["message_id"]  # the UI learns the id of the answer it just streamed
    messages = client.get(f"/conversations/{conv}/messages").json()
    assert [m["id"] for m in messages][1] == mid and messages[1]["feedback"] is None
    for value in ("up", "down", None):
        res = client.put(f"/messages/{mid}/feedback", json={"value": value})
        assert res.status_code == 200 and res.json() == {"id": mid, "feedback": value}
        assert client.get(f"/conversations/{conv}/messages").json()[1]["feedback"] == value


def test_feedback_with_a_bad_value_or_on_a_user_message_is_refused(api) -> None:
    client, _, _ = api
    conv, answer = asked(client)
    messages = client.get(f"/conversations/{conv}/messages").json()
    assert client.put(f"/messages/{answer['message_id']}/feedback",
                      json={"value": "sideways"}).status_code == 422  # fmt: skip
    assert client.put(f"/messages/{messages[0]['id']}/feedback",
                      json={"value": "up"}).status_code == 404  # fmt: skip
    assert client.put("/messages/nope/feedback", json={"value": "up"}).status_code == 404
    assert client.get(f"/conversations/{conv}/messages").json()[1]["feedback"] is None


# ------------------------------------------- Phase 8 Task 11 (D-075): the quick check


def summarized_document(client):
    """A ready document with a done summary (the key is set first); returns (cid, doc id)."""
    client.put("/settings/api-key", json={"key": KEY_A})
    cid = collection(client)
    doc_id = upload(client, cid).json()["document_id"]
    wait_ready(client, cid, doc_id)
    assert client.post(f"/documents/{doc_id}/summarize").json() == {"summary_status": "done"}
    return cid, doc_id


def test_quick_check_estimate_and_run(api) -> None:
    client, services, backend = api
    cid, doc_id = summarized_document(client)
    estimate = client.get(f"/documents/{doc_id}/quick-check-estimate").json()
    assert estimate == {"questions": 3, "max_requests": 61, "typical_requests": 16,
                        "summary_ready": True}  # fmt: skip
    res = client.post(f"/documents/{doc_id}/quick-check")
    assert res.status_code == 200
    rows = res.json()["rows"]
    assert [r["question"] for r in rows] == ["Which documents are here?", "What is in the log?",
                                             "How long is the summary?"]  # fmt: skip
    assert all(r["outcome"] in {"answered", "partly answered", "not found", "error"} for r in rows)


def test_quick_check_outcomes_are_exactly_answered_with_a_fake_graph(api) -> None:
    """The real graph's outcomes depend on the fake model; with a graph that answers `verified`
    every row must be "answered" (D-076)."""
    client, services, _ = api
    cid, doc_id = summarized_document(client)

    class Verified:
        def invoke(self, state, config=None):
            return {**state, "answer_kind": "verified", "answer": "An answer."}

    services.graph = Verified()
    rows = client.post(f"/documents/{doc_id}/quick-check").json()["rows"]
    assert [r["outcome"] for r in rows] == ["answered"] * 3


def test_quick_check_writes_no_conversation(api) -> None:
    client, services, _ = api
    cid, doc_id = summarized_document(client)
    res = client.post(f"/documents/{doc_id}/quick-check")
    assert res.status_code == 200 and res.json()["rows"]  # it really ran, so "none" means something
    assert client.get(f"/collections/{cid}/conversations").json() == []
    assert services.chats.store.db.one("SELECT COUNT(*) AS n FROM messages")["n"] == 0


def test_no_summary_gives_a_plain_message_and_no_request(api) -> None:
    client, _, backend = api
    client.put("/settings/api-key", json={"key": KEY_A})
    cid = collection(client)
    doc_id = upload(client, cid).json()["document_id"]
    wait_ready(client, cid, doc_id)
    assert client.get(f"/documents/{doc_id}/quick-check-estimate").json()["summary_ready"] is False
    res = client.post(f"/documents/{doc_id}/quick-check")
    assert res.status_code == 409 and "Make the summary first" in res.json()["detail"]
    assert backend.keys_used == []  # nothing was sent


def test_no_key_is_refused_with_no_request(api) -> None:
    client, _, backend = api
    cid = collection(client)
    doc_id = upload(client, cid).json()["document_id"]
    wait_ready(client, cid, doc_id)
    res = client.post(f"/documents/{doc_id}/quick-check")
    assert res.status_code == 428 and backend.keys_used == []


def test_an_unknown_document_is_not_found(api) -> None:
    client, _, backend = api
    client.put("/settings/api-key", json={"key": KEY_A})
    assert client.get("/documents/nope/quick-check-estimate").status_code == 404
    assert client.post("/documents/nope/quick-check").status_code == 404
    assert backend.keys_used == []


# ------------------------------------------- Phase 8 follow-up Task 6 (D-076): one at a time


def test_a_second_quick_check_of_the_same_document_is_refused_while_one_runs(api) -> None:
    client, services, backend = api
    cid, doc_id = summarized_document(client)
    services.quick_check_running.add(doc_id)  # one is running
    sent = len(backend.keys_used)
    res = client.post(f"/documents/{doc_id}/quick-check")
    assert res.status_code == 409
    assert res.json()["detail"] == "A quick check of this document is already running."
    assert len(backend.keys_used) == sent  # nothing was sent


def test_the_flag_is_released_after_an_error(api, monkeypatch) -> None:
    client, services, _ = api
    cid, doc_id = summarized_document(client)

    def boom(**kwargs):
        raise RuntimeError("provider down")

    monkeypatch.setattr("app.api.main.run_quick_check", boom)
    with contextlib.suppress(RuntimeError):  # the test client re-raises server errors
        client.post(f"/documents/{doc_id}/quick-check")
    assert doc_id not in services.quick_check_running


def test_the_flag_is_released_after_a_normal_run(api) -> None:
    client, services, _ = api
    cid, doc_id = summarized_document(client)
    assert client.post(f"/documents/{doc_id}/quick-check").status_code == 200
    assert services.quick_check_running == set()


def test_a_quick_check_of_another_document_is_not_blocked(api) -> None:
    client, services, _ = api
    cid, doc_id = summarized_document(client)
    services.quick_check_running.add("some-other-document")
    assert client.post(f"/documents/{doc_id}/quick-check").status_code == 200


# ------------------------------------------- cleanup (D-076): no file names in the server log


def test_the_access_log_never_carries_an_uploaded_file_name(caplog) -> None:
    """uvicorn logs the request line, and an upload puts the file name in it. The log filter
    masks it, so appdata/server.log keeps no file name, even after the document is deleted."""
    import logging

    import app.api.main as main

    record = logging.LogRecord(
        "uvicorn.access", logging.INFO, __file__, 1,
        '%s - "%s %s HTTP/%s" %d',
        ("127.0.0.1:5000", "POST", "/collections/c1/documents?filename=Secret%20Plan.pdf", "1.1", 200),  # noqa: E501
        None,
    )  # fmt: skip
    assert main.FileNameFilter().filter(record) is True
    text = record.getMessage()
    assert (
        "Secret" not in text and "filename=***" in text and "POST /collections/c1/documents" in text
    )
    other = logging.LogRecord("x", logging.INFO, __file__, 1, "GET /health", None, None)
    main.FileNameFilter().filter(other)
    assert other.getMessage() == "GET /health"  # other lines are unchanged


def test_start_up_installs_the_file_name_filter_on_the_access_log() -> None:
    import logging

    import app.api.main as main

    handler = logging.StreamHandler()
    logger = logging.getLogger("uvicorn.access")
    logger.addHandler(handler)
    try:
        main.install_redaction()
        assert any(isinstance(f, main.FileNameFilter) for f in handler.filters)
    finally:
        logger.removeHandler(handler)


# ------------------------------------------- cleanup (D-076): a question and a quick check apart


def test_a_quick_check_is_refused_while_a_question_runs(api) -> None:
    client, services, backend = api
    cid, doc_id = summarized_document(client)
    services.questions_running = 1  # a question is streaming right now
    sent = len(backend.keys_used)
    res = client.post(f"/documents/{doc_id}/quick-check")
    assert res.status_code == 409
    assert (
        res.json()["detail"]
        == "A question is running. Wait for it to finish, then run the quick check."
    )
    assert len(backend.keys_used) == sent and doc_id not in services.quick_check_running


def test_a_question_is_refused_while_a_quick_check_runs(api) -> None:
    client, services, backend = api
    client.put("/settings/api-key", json={"key": KEY_A})
    cid = collection(client)
    conv = client.post(f"/collections/{cid}/conversations", json={"first_question": "q"}).json()
    services.quick_check_running.add("some-document")
    sent = len(backend.keys_used)
    res = client.post(f"/conversations/{conv['id']}/ask", json={"question": "Which documents?"})
    assert res.status_code == 409
    assert (
        res.json()["detail"] == "A quick check is running. Wait for it to finish, then ask again."
    )
    assert len(backend.keys_used) == sent and services.questions_running == 0


def test_the_question_count_goes_back_to_zero_after_each_question(api) -> None:
    client, services, _ = api
    client.put("/settings/api-key", json={"key": KEY_A})
    cid = collection(client)
    conv = client.post(f"/collections/{cid}/conversations", json={"first_question": "q"}).json()
    for _ in range(2):
        res = client.post(f"/conversations/{conv['id']}/ask", json={"question": "Which documents?"})
        assert res.status_code == 200 and sse_events(res.text)[-1][0] == "answer"
        assert services.questions_running == 0
