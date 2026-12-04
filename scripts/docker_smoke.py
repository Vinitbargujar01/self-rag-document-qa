"""Phase 9 (D-080): a check that the running container works, with 0 Gemini requests.

  docker compose exec app python scripts/docker_smoke.py

It reads the app's token from the data folder, uses a collection called "smoke-check" (made on
the first run; the API has no collection delete, so one empty collection stays), uploads a small
generated text file, waits until the app has indexed it, then deletes the document again. It
sends no summary and no question, so no model request is made and no key is needed.
Prints "SMOKE OK" (exit 0) or one line "SMOKE FAILED: <reason>" (exit 1).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import uuid
from collections.abc import Callable
from pathlib import Path

import httpx

COLLECTION = "smoke-check"
TOKEN_HEADER = "X-SelfRAG-Token"


class SmokeError(Exception):
    """The container does not work; the message says what, in one line."""


def sample_text() -> bytes:
    """Three short paragraphs, different on every run so the upload is never a duplicate."""
    unique = uuid.uuid4().hex
    paragraphs = [
        f"This is a small test file with the code {unique}. It exists only to check the app.",
        "The second paragraph says that the file is split into passages and stored for search.",
        "The third paragraph ends the file. The check removes it again when it is done.",
    ]
    return "\n\n".join(paragraphs).encode("utf-8")


def run_smoke(
    client: httpx.Client,
    token: str,
    *,
    timeout: float = 120.0,
    sleep: Callable[[float], None] = time.sleep,
    now: Callable[[], float] = time.monotonic,
) -> None:
    """Upload a file, wait until it is ready, delete it. Raises SmokeError on any failure."""
    headers = {TOKEN_HEADER: token}

    def call(method: str, path: str, **kwargs) -> httpx.Response:
        extra = kwargs.pop("headers", {})
        try:
            reply = client.request(method, path, headers={**headers, **extra}, **kwargs)
        except httpx.HTTPError as exc:
            raise SmokeError(f"{method} {path}: {exc.__class__.__name__}") from None
        if reply.status_code == 403:
            raise SmokeError("the API refused the token (wrong or stale .token file)")
        if reply.status_code >= 400:
            raise SmokeError(f"{method} {path}: HTTP {reply.status_code}")
        return reply

    collections = call("GET", "/collections").json()
    found = [c["id"] for c in collections if c["name"] == COLLECTION]
    if found:
        cid = found[0]
    else:
        cid = call("POST", "/collections", json={"name": COLLECTION}).json()["id"]

    name = f"smoke-{uuid.uuid4().hex[:8]}.txt"
    result = call(
        "POST",
        f"/collections/{cid}/documents",
        params={"filename": name},
        content=sample_text(),
        headers={"Content-Type": "application/octet-stream"},
    ).json()
    if result["status"] != "queued":
        raise SmokeError(f"the upload was {result['status']}, not queued")
    doc_id = result["document_id"]

    problem: str | None = None
    try:
        end = now() + timeout
        document = None
        while now() < end:
            listed = call("GET", f"/collections/{cid}/documents").json()
            document = next((d for d in listed if d["id"] == doc_id), None)
            if document and document["status"] in ("ready", "failed"):
                break
            sleep(0.5)
        else:
            problem = f"the document was not ready after {timeout:g} s"
        if problem is None and document["status"] == "failed":
            problem = f"the document failed: {document['error']}"
        elif problem is None and not document["chunks"]:
            problem = "the document is ready but has no indexed passages"
    finally:
        call("DELETE", f"/documents/{doc_id}")
    if problem:
        raise SmokeError(problem)
    left = [d["id"] for d in call("GET", f"/collections/{cid}/documents").json()]
    if doc_id in left:
        raise SmokeError("the document is still listed after the delete")


def main(argv: list[str] | None = None, client: httpx.Client | None = None) -> int:
    parser = argparse.ArgumentParser(description="Smoke check of the running app (0 requests).")
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    parser.add_argument("--folder", default=os.environ.get("SELFRAG_STORAGE_DIR", "/data"))
    args = parser.parse_args(argv)
    try:
        token = (Path(args.folder) / ".token").read_text().strip()
    except OSError:
        print(f"SMOKE FAILED: no token file in {args.folder} (is the app running?)")
        return 1
    own_client = client is None
    if own_client:
        client = httpx.Client(base_url=args.url, timeout=30.0)
    try:
        run_smoke(client, token)
    except SmokeError as exc:
        print(f"SMOKE FAILED: {exc}")
        return 1
    finally:
        if own_client:
            client.close()
    print("SMOKE OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
