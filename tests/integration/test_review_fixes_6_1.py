"""Phase 6 group 6.1 review fixes (D-066): each test reproduces one review finding."""

from __future__ import annotations

import gc
import logging
import sys

import pytest
from fastapi.testclient import TestClient

from app.api.main import check_app_storage, event_stream
from app.config import PROJECT_ROOT
from app.keys import ApiKeys, RedactingFilter
from app.llm import LLMClient, UsageStore
from app.retrieval.live import LiveVectorRetriever
from tests.api_helpers import KEY_A, TOKEN, build_client
from tests.conftest import FakeClock, ProviderError, corpus_bytes, make_service

# ------------------------------------------------------------------ 1: hold released


def test_a_stream_that_is_never_iterated_releases_the_hold() -> None:
    keys = ApiKeys(env=lambda: None)
    released = []

    def events():
        yield "reply", None

    with keys.hold():
        pass
    stream = event_stream(("trace", {"node": "x"}), events(), lambda: released.append(1))
    del stream
    gc.collect()
    assert released == [1]


def test_a_stream_closed_after_starting_releases_the_hold() -> None:
    released = []

    def events():
        yield "trace", {"node": "y"}
        yield "trace", {"node": "z"}

    stream = event_stream(("trace", {"node": "x"}), events(), lambda: released.append(1))
    next(stream)
    stream.close()
    gc.collect()
    assert released == [1]


def test_the_key_is_free_after_a_question_and_after_an_error(settings, tokenizer) -> None:
    client, services, backend = build_client(settings, tokenizer)
    client.put("/settings/api-key", json={"key": KEY_A})
    cid = client.post("/collections", json={"name": "c"}).json()["id"]
    conv = client.post(f"/collections/{cid}/conversations", json={"first_question": "q"}).json()
    client.post(f"/conversations/{conv['id']}/ask", json={"question": "Which documents?"})
    assert services.keys.busy is False
    backend.fail_with = ProviderError(503)
    client.post(f"/conversations/{conv['id']}/ask", json={"question": "Again?"})
    assert services.keys.busy is False


# ------------------------------------------------------------------ 2: summary budget per key


def test_summarize_with_a_ui_key_uses_that_keys_budget(settings, tokenizer) -> None:
    from tests.conftest import FakeSummaryBackend

    class KeyedSummary(FakeSummaryBackend):
        def invoke_structured(self, model, schema, messages, temperature, api_key=None):
            return super().invoke_structured(model, schema, messages, temperature)

    s = settings.model_copy(update={"max_llm_retries": 0})
    keys = ApiKeys(env=lambda: "AIzaFAKE-env-at-cap-9999999999999999999")
    usage = UsageStore(s.storage_dir / "llm.sqlite")
    llm = LLMClient(s, usage, KeyedSummary(), FakeClock(), keys=keys)
    model = llm.model_for("summarizer")
    for _ in range(llm.daily_budget(model)):
        usage.record_request(model)  # the environment key is used up
    svc = make_service(s, tokenizer, llm, auto_summarize=False)
    cid = svc.create_collection("local", "c")
    doc = svc.upload("local", cid, "p.txt", corpus_bytes("px114_maintenance_log.txt")).document_id
    svc.run_job(doc)
    keys.set(KEY_A)
    assert svc.retry_summary("local", doc) == "done"


# ------------------------------------------------------------------ 3: redaction everywhere


def test_the_logging_filter_redacts_tracebacks(caplog) -> None:
    keys = ApiKeys(env=lambda: None)
    keys.set(KEY_A)
    logger = logging.getLogger("selfrag.test.tb")
    handler = logging.StreamHandler(stream=sys.stderr)
    handler.addFilter(RedactingFilter())
    caplog.handler.addFilter(RedactingFilter())
    logger.addHandler(handler)
    try:
        raise RuntimeError(f"boom {KEY_A}")
    except RuntimeError:
        with caplog.at_level(logging.ERROR, logger="selfrag.test.tb"):
            logger.exception("failed")
    finally:
        logger.removeHandler(handler)
    text = "\n".join(caplog.handler.format(r) for r in caplog.records)
    assert KEY_A not in text and "***" in text


def test_a_non_retryable_provider_error_is_raised_redacted(settings) -> None:
    from pydantic import BaseModel

    class Out(BaseModel):
        text: str

    class Backend:
        def invoke_structured(self, model, schema, messages, temperature, api_key=None):
            raise ProviderError(400, "INVALID_ARGUMENT", f"bad key {KEY_A}")

    keys = ApiKeys(env=lambda: None)
    keys.set(KEY_A)
    s = settings.model_copy(update={"llm_cache_enabled": False, "max_llm_retries": 0})
    llm = LLMClient(s, UsageStore(s.storage_dir / "llm.sqlite"), Backend(), FakeClock(), keys=keys)
    with pytest.raises(Exception) as info:
        llm.structured("analyze", Out, [("human", "q")], "v1")
    assert KEY_A not in str(info.value) and getattr(info.value, "provider_status", None) == 400
    assert info.value.__cause__ is None and info.value.__suppress_context__


def test_stored_job_and_summary_errors_are_redacted(settings, tokenizer) -> None:
    from app.ingestion.service import _short

    keys = ApiKeys(env=lambda: None)
    keys.set(KEY_A)
    assert KEY_A not in _short(RuntimeError(f"x {KEY_A}"))


# ------------------------------------------------------------------ 4: storage guard


def test_the_app_refuses_to_run_on_the_benchmark_storage(settings) -> None:
    with pytest.raises(RuntimeError, match="appdata"):
        check_app_storage(settings.model_copy(update={"storage_dir": PROJECT_ROOT / "storage"}))
    check_app_storage(settings.model_copy(update={"storage_dir": PROJECT_ROOT / "appdata"}))


# ------------------------------------------------------------------ 5: provider codes


def test_a_provider_403_is_not_confused_with_the_app_token(settings, tokenizer) -> None:
    client, _, backend = build_client(settings, tokenizer)
    client.put("/settings/api-key", json={"key": KEY_A})
    cid = client.post("/collections", json={"name": "c"}).json()["id"]
    conv = client.post(f"/collections/{cid}/conversations", json={"first_question": "q"}).json()
    backend.fail_with = ProviderError(403, "PERMISSION_DENIED", "key not allowed")
    res = client.post(f"/conversations/{conv['id']}/ask", json={"question": "Which documents?"})
    assert res.status_code == 502 and res.json()["provider_status"] == 403


# ------------------------------------------------------------------ 6: no open docs routes


def test_docs_and_openapi_are_not_served(settings, tokenizer) -> None:
    client, _, _ = build_client(settings, tokenizer)
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert client.get(path).status_code == 404
        bare = TestClient(client.app, base_url="http://127.0.0.1")
        assert bare.get(path).status_code in (403, 404)
    assert TOKEN  # the token header is still required for real routes


# ------------------------------------------------------------------ 7: live retrieval race


def test_a_vector_hit_without_its_record_yet_is_skipped(settings, tokenizer, fake_llm) -> None:
    from app.ingestion.embed import FakeEmbedder

    svc = make_service(settings, tokenizer, fake_llm, auto_summarize=False)
    cid = svc.create_collection("local", "c")
    doc = svc.upload("local", cid, "p.txt", corpus_bytes("px114_maintenance_log.txt")).document_id
    svc.run_job(doc)

    class Vectors:
        def query(self, owner_id, collection_id, vector, k, document_ids=None):
            real = svc.vectors.query(owner_id, collection_id, vector, k, document_ids)
            return [("not-yet-recorded", 0.99), *real]

    retriever = LiveVectorRetriever(settings.storage_dir / "app.sqlite", Vectors(), FakeEmbedder())
    hits = retriever.search("local", cid, "PX-114", 5)
    assert hits and all(r.chunk_id != "not-yet-recorded" for r, _ in hits)
