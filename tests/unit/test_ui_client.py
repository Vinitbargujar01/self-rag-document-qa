"""Phase 6 Task 11 (D-066): the UI's HTTP client, against a mock transport (no server)."""

from __future__ import annotations

import json

import httpx
import pytest

from app.ui.client import ApiClient, ApiError, parse_sse, read_token

TOKEN = "tok-1"


def client_with(handler) -> ApiClient:
    return ApiClient("http://127.0.0.1:8765", TOKEN, transport=httpx.MockTransport(handler))


def json_handler(routes: dict):
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        status, body = routes[(request.method, request.url.path)]
        return httpx.Response(status, json=body)

    handler.seen = seen
    return handler


def test_every_request_carries_the_token() -> None:
    handler = json_handler({("GET", "/health"): (200, {"ok": True, "key": {"source": "none"}})})
    assert client_with(handler).health()["ok"] is True
    assert handler.seen[0].headers["X-SelfRAG-Token"] == TOKEN


def test_an_error_response_becomes_an_api_error_with_the_message() -> None:
    handler = json_handler({("POST", "/documents/d1/summarize"): (
        428, {"error": "NoApiKeyError", "message": "no API key: add one"})})  # fmt: skip
    with pytest.raises(ApiError) as info:
        client_with(handler).summarize("d1")
    assert info.value.status == 428 and info.value.error == "NoApiKeyError"
    assert "add one" in info.value.message


def test_a_refused_key_reports_googles_message() -> None:
    handler = json_handler({("PUT", "/settings/api-key"): (
        422, {"error": "KeyCheckFailed", "message": "HTTP 400: API key not valid",
              "missing_models": []})})  # fmt: skip
    with pytest.raises(ApiError) as info:
        client_with(handler).set_key("AIza-bad")
    assert info.value.status == 422 and "not valid" in info.value.message
    assert json.loads(handler.seen[0].content) == {"key": "AIza-bad"}


def test_a_provider_status_is_kept() -> None:
    handler = json_handler(
        {
            ("POST", "/conversations/c1/ask"): (
                502,
                {"error": "ProviderRequestError", "message": "HTTP 403", "provider_status": 403},
            )
        }
    )
    with pytest.raises(ApiError) as info:
        list(client_with(handler).ask("c1", "q"))
    assert info.value.status == 502 and info.value.provider_status == 403


def test_upload_sends_raw_bytes_with_the_file_name() -> None:
    handler = json_handler(
        {
            ("POST", "/collections/c1/documents"): (
                200,
                {"document_id": "d1", "status": "queued", "kind": "txt", "notes": []},
            )
        }
    )
    assert client_with(handler).upload("c1", "a b.txt", b"hello")["status"] == "queued"
    request = handler.seen[0]
    assert request.content == b"hello" and request.url.params["filename"] == "a b.txt"
    assert request.headers["Content-Type"] == "application/octet-stream"


def test_ask_streams_events_in_order() -> None:
    body = (
        'event: trace\ndata: {"node": "analyze_query"}\n\n'
        'event: trace\ndata: {"node": "retrieve"}\n\n'
        'event: answer\ndata: {"answer": "done", "answer_kind": "verified"}\n\n'
    )

    def handler(request):
        assert json.loads(request.content) == {"question": "q", "doc_ids": ["d1"]}
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

    events = list(client_with(handler).ask("c1", "q", ["d1"]))
    assert [k for k, _ in events] == ["trace", "trace", "answer"]
    assert events[-1][1]["answer"] == "done"


def test_parse_sse_handles_split_lines_and_error_events() -> None:
    lines = ["event: trace", 'data: {"node": "x"}', "", "event: error",
             'data: {"status": 503, "message": "busy"}', ""]  # fmt: skip
    assert list(parse_sse(lines)) == [("trace", {"node": "x"}),
                                      ("error", {"status": 503, "message": "busy"})]  # fmt: skip


def test_read_token_from_the_app_folder(tmp_path) -> None:
    (tmp_path / ".token").write_text("abc\n")
    assert read_token(tmp_path) == "abc"
    with pytest.raises(FileNotFoundError):
        read_token(tmp_path / "missing")


def test_a_server_that_is_down_is_a_clear_error() -> None:
    def handler(request):
        raise httpx.ConnectError("refused")

    with pytest.raises(ApiError) as info:
        client_with(handler).health()
    assert info.value.status == 0 and "not running" in info.value.message


def test_a_timeout_is_its_own_error() -> None:
    def handler(request):
        raise httpx.ReadTimeout("slow")

    with pytest.raises(ApiError) as info:
        client_with(handler).summarize("d1")
    assert info.value.error == "Timeout" and info.value.status == 0
