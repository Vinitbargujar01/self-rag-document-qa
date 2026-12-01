"""The UI's client for the app's API (Phase 6, D-066).

The UI process never opens the stores and never holds an API key beyond the one request that
sends it to the server. Every request carries the per-run token from `<app folder>/.token`.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from pathlib import Path

import httpx

TOKEN_HEADER = "X-SelfRAG-Token"
# The question streams one event per step, so this is how long the UI waits for the NEXT event.
# A step stops starting retries once the question's time is up (D-076), so the slowest step runs
# at most to the limit (180 s) plus one attempt already in flight (60 s) plus a rate-limit wait
# already under way (60 s): 300 s; a test computes it from the settings.
QUESTION_TIMEOUT = 360.0
# A quick check is one request that returns when everything is done: the writing call (no
# retries: one attempt and a rate wait, 120 s) plus 3 questions, each bounded as above (300 s):
# about 1,020 s; a test computes it from the settings.
QUICK_CHECK_TIMEOUT = 1500.0


class ApiError(RuntimeError):
    """A refused or failed request. status 0 means the server could not be reached."""

    def __init__(
        self, status: int, error: str, message: str, provider_status: int | None = None
    ) -> None:
        super().__init__(f"{status} {error}: {message}")
        self.status, self.error, self.message = status, error, message
        self.provider_status = provider_status


def read_token(folder: Path) -> str:
    return (Path(folder) / ".token").read_text().strip()


def parse_sse(lines: Iterable[str]) -> Iterator[tuple[str, dict]]:
    """Server-sent events -> (event name, JSON data)."""
    event, data = None, []
    for line in lines:
        if line == "":
            if event is not None:
                yield event, json.loads("\n".join(data))
            event, data = None, []
        elif line.startswith("event: "):
            event = line[len("event: ") :]
        elif line.startswith("data: "):
            data.append(line[len("data: ") :])
    if event is not None:
        yield event, json.loads("\n".join(data))


def _error(response: httpx.Response) -> ApiError:
    try:
        body = response.json()
    except ValueError:
        body = {}
    if not isinstance(body, dict):
        body = {}
    message = body.get("message") or body.get("detail") or response.text[:300]
    return ApiError(
        response.status_code,
        body.get("error", "HTTPError"),
        str(message),
        body.get("provider_status"),
    )


class ApiClient:
    def __init__(self, base_url: str, token: str, *, transport=None, timeout: float = 60.0):
        self._http = httpx.Client(
            base_url=base_url,
            headers={TOKEN_HEADER: token},
            transport=transport,
            timeout=timeout,
        )

    def _call(self, method: str, path: str, **kw):
        try:
            response = self._http.request(method, path, **kw)
        except httpx.TimeoutException:
            raise ApiError(0, "Timeout", "the app server took too long to answer") from None
        except httpx.TransportError as exc:
            raise ApiError(0, "Unreachable", f"the app server is not running ({exc})") from None
        if response.status_code >= 400:
            raise _error(response)
        return response.json()

    # ------------------------------------------------------------------ key and status
    def health(self) -> dict:
        return self._call("GET", "/health")

    def key_status(self) -> dict:
        return self._call("GET", "/settings/api-key")

    def set_key(self, key: str) -> dict:
        return self._call("PUT", "/settings/api-key", json={"key": key})

    def remove_key(self) -> dict:
        return self._call("DELETE", "/settings/api-key")

    def usage(self) -> dict:
        return self._call("GET", "/usage")

    # ------------------------------------------------------------------ documents
    def collections(self) -> list[dict]:
        return self._call("GET", "/collections")

    def create_collection(self, name: str) -> dict:
        return self._call("POST", "/collections", json={"name": name})

    def documents(self, cid: str) -> list[dict]:
        return self._call("GET", f"/collections/{cid}/documents")

    def upload(self, cid: str, filename: str, data: bytes) -> dict:
        return self._call(
            "POST",
            f"/collections/{cid}/documents",
            params={"filename": filename},
            content=data,
            headers={"Content-Type": "application/octet-stream"},
        )

    def report(self, doc_id: str) -> dict:
        return self._call("GET", f"/documents/{doc_id}/report")

    def delete_document(self, doc_id: str) -> dict:
        return self._call("DELETE", f"/documents/{doc_id}")

    def summary_estimate(self, doc_id: str) -> dict:
        return self._call("GET", f"/documents/{doc_id}/summary-estimate")

    def quick_check_estimate(self, doc_id: str) -> dict:
        return self._call("GET", f"/documents/{doc_id}/quick-check-estimate")

    def quick_check(self, doc_id: str) -> dict:
        return self._call("POST", f"/documents/{doc_id}/quick-check", timeout=QUICK_CHECK_TIMEOUT)

    def summarize(self, doc_id: str) -> dict:
        return self._call("POST", f"/documents/{doc_id}/summarize", timeout=QUESTION_TIMEOUT)

    # ------------------------------------------------------------------ chat
    def conversations(self, cid: str) -> list[dict]:
        return self._call("GET", f"/collections/{cid}/conversations")

    def start_conversation(self, cid: str, first_question: str) -> dict:
        return self._call(
            "POST", f"/collections/{cid}/conversations", json={"first_question": first_question}
        )

    def messages(self, conv_id: str) -> list[dict]:
        return self._call("GET", f"/conversations/{conv_id}/messages")

    def set_feedback(self, message_id: str, value: str | None) -> dict:
        return self._call("PUT", f"/messages/{message_id}/feedback", json={"value": value})

    def ask(
        self, conv_id: str, question: str, doc_ids: list[str] | None = None
    ) -> Iterator[tuple[str, dict]]:
        """("trace", entry) per step, then ("answer", reply) or ("error", details)."""
        body: dict = {"question": question}
        if doc_ids is not None:
            body["doc_ids"] = doc_ids
        try:
            with self._http.stream(
                "POST", f"/conversations/{conv_id}/ask", json=body, timeout=QUESTION_TIMEOUT
            ) as response:
                if response.status_code >= 400:
                    response.read()
                    raise _error(response)
                yield from parse_sse(response.iter_lines())
        except httpx.TimeoutException:
            raise ApiError(0, "Timeout", "the app server took too long to answer") from None
        except httpx.TransportError as exc:
            raise ApiError(0, "Unreachable", f"the app server is not running ({exc})") from None
