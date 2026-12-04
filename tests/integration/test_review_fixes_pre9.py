"""Pre-Phase-9 review (D-079): one test per confirmed finding, written before each fix.
Fake LLM, fake embeddings, no network, 0 Gemini requests."""

from __future__ import annotations

import threading
import time

import pytest
from pydantic import BaseModel

from app.keys import redact
from app.llm import BudgetExceededError, LLMClient, StructuredOutputError, UsageStore
from app.storage.chats import Turn
from tests.api_helpers import KEY_A, build_client
from tests.conftest import FakeClock, corpus_bytes
from tests.integration.test_seed_app_storage import load_script

TXT = "px114_maintenance_log.txt"
MODEL = "gemini-3.5-flash-lite"


@pytest.fixture
def api(settings, tokenizer):
    return build_client(settings, tokenizer)


def ready_document(client, name="c"):
    cid = client.post("/collections", json={"name": name}).json()["id"]
    res = client.post(
        f"/collections/{cid}/documents",
        params={"filename": TXT},
        content=corpus_bytes(TXT),
        headers={"Content-Type": "application/octet-stream"},
    )
    doc_id = res.json()["document_id"]
    end = time.monotonic() + 30
    while time.monotonic() < end:
        docs = client.get(f"/collections/{cid}/documents").json()
        if docs and docs[0]["status"] in ("ready", "failed"):
            return cid, doc_id
        time.sleep(0.05)
    raise AssertionError("document never became ready")


# ------------------------------------------------- 1: a parse failure is never retried


class Out(BaseModel):
    value: str


class ParseFailsWith503Inside:
    """The model's raw output (quoted in the parse error) happens to contain '503'."""

    def __init__(self) -> None:
        self.calls = 0

    def invoke_structured(self, model, schema, messages, temperature):
        self.calls += 1
        raise StructuredOutputError(
            "structured output did not parse: input_value='part 1503 UNAVAILABLE in stock'"
        )


def test_a_parse_error_quoting_503_is_not_retried_and_leaves_the_breaker_closed(settings):
    s = settings.model_copy(update={"max_llm_retries": 3, "llm_cache_enabled": False})
    backend = ParseFailsWith503Inside()
    llm = LLMClient(s, UsageStore(s.storage_dir / "llm.sqlite"), backend, FakeClock())
    with pytest.raises(StructuredOutputError):
        llm.structured("isrel", Out, [("human", "first")], "v")
    assert backend.calls == 1
    with pytest.raises(StructuredOutputError):  # not ProviderUnavailableError: breaker closed
        llm.structured("isrel", Out, [("human", "second")], "v")
    assert backend.calls == 2


# ------------------------------------------------- 3: a short string is never a key


def test_a_too_short_key_is_refused_and_never_redacted(api):
    client, _, backend = api
    res = client.put("/settings/api-key", json={"key": "y"})
    assert res.status_code == 422 and res.json()["error"] == "KeyCheckFailed"
    assert redact("daily budget, key check") == "daily budget, key check"
    assert client.get("/settings/api-key").json()["source"] == "none"
    assert backend.keys_used == []


# ------------------------------------------------- 4: a duplicate collection name


def test_a_duplicate_collection_name_is_a_409_with_a_plain_message(api):
    client, _, _ = api
    assert client.post("/collections", json={"name": "Manuals"}).status_code == 200
    res = client.post("/collections", json={"name": "Manuals"})
    assert res.status_code == 409
    assert "UNIQUE" not in res.json()["message"] and "Manuals" in res.json()["message"]
    assert len(client.get("/collections").json()) == 1


# ------------------------------------------------- 5: rule 21 for app-written text


def test_delete_scrubs_the_file_name_from_answers_and_traces(api):
    client, services, _ = api
    cid, doc_id = ready_document(client)
    store = services.chats.store
    conv = store.create_conversation("local", cid, "docs")
    trace = [{"node": "retrieve", "decision": "overview",
              "reason": "PX114_maintenance_log.txt 0.71", "duration_ms": 1}]  # fmt: skip
    store.add_exchange("local", conv, Turn("user", "what documents are there?"),
                       Turn("assistant", "1 document: px114_maintenance_log.txt (ready)",
                            answer_kind=None, trace=trace))  # fmt: skip
    assert client.delete(f"/documents/{doc_id}").status_code == 200
    stored = client.get(f"/conversations/{conv}/messages").json()
    assert "px114" not in str(stored).lower()
    assert stored[0]["content"] == "what documents are there?"  # the user's words stay


# ------------------------------------------------- 6: two uploads of one file at once


def test_a_concurrent_duplicate_upload_returns_duplicate_and_leaves_no_orphan(api, monkeypatch):
    client, services, _ = api
    ingestion = services.ingestion
    cid = client.post("/collections", json={"name": "c"}).json()["id"]
    real_save, inner = ingestion.files.save, {}

    def save_then_race(owner_id, collection_id, data):
        stored = real_save(owner_id, collection_id, data)
        if not inner:  # the other upload finishes while this one is between check and insert
            inner["started"] = True
            inner["result"] = ingestion.upload("local", cid, TXT, data)
        return stored

    monkeypatch.setattr(ingestion.files, "save", save_then_race)
    outer = ingestion.upload("local", cid, TXT, corpus_bytes(TXT))
    assert outer.status == "duplicate" and outer.document_id == inner["result"].document_id
    files = [p for p in (services.settings.storage_dir / "files").rglob("*") if p.is_file()]
    assert len(files) == 1  # the losing upload's file is removed


# ------------------------------------------------- 8: summarize a document that is not ready


def test_summarize_of_a_document_that_is_not_ready_is_a_409(api):
    client, services, _ = api
    _cid, doc_id = ready_document(client)
    services.ingestion._set_doc(doc_id, status="failed")
    assert client.put("/settings/api-key", json={"key": KEY_A}).status_code == 200
    res = client.post(f"/documents/{doc_id}/summarize")
    assert res.status_code == 409 and "not indexed" in res.json()["message"]


# ------------------------------------------------- 9: budget check and count are one step


class SlowCountStore(UsageStore):
    """Widens the gap between reading the count and recording a request."""

    def requests_today(self, model, counter=None):
        n = super().requests_today(model, counter)
        time.sleep(0.2)
        return n


class Quick:
    def invoke_structured(self, model, schema, messages, temperature):
        return schema(value="ok"), 1, 1


def test_two_calls_at_once_never_pass_the_daily_budget(settings):
    s = settings.model_copy(
        update={"llm_cache_enabled": False, "model_limits": {MODEL: (1000, 10**9, 10)}}
    )
    usage = SlowCountStore(s.storage_dir / "llm.sqlite")
    for _ in range(8):  # 8 of a 9-request budget used
        usage.record_request(MODEL)
    llm = LLMClient(s, usage, Quick(), FakeClock())
    errors: list[Exception] = []

    def call(i):
        try:
            llm.structured("isrel", Out, [("human", f"q{i}")], "v")
        except BudgetExceededError as exc:
            errors.append(exc)

    threads = [threading.Thread(target=call, args=(i,)) for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert usage.requests_today(MODEL) == 9
    assert len(errors) == 1


# ------------------------------------------------- 11: a summary counts only its own calls


class BusyNeighbour:
    """Each summary call happens while another thread's question sends 5 requests."""

    def __init__(self) -> None:
        self.llm = None

    def invoke_structured(self, model, schema, messages, temperature):
        from app.ingestion.summarize import SummaryOutput, SummarySentence

        self.llm.requests_sent += 5
        return SummaryOutput(sentences=[SummarySentence(text="A log.", sources=["S1"])]), 10, 2


def test_a_summary_counts_its_own_requests_only(settings, tokenizer):
    from app.ingestion.summarize import summarize_document
    from tests.unit.test_summarize import _chunks

    s = settings.model_copy(update={"llm_cache_enabled": False})
    backend = BusyNeighbour()
    llm = LLMClient(s, UsageStore(s.storage_dir / "llm.sqlite"), backend, FakeClock())
    backend.llm = llm
    title, chunks = _chunks(tokenizer, TXT, "txt")
    result = summarize_document(llm, title, "txt", chunks, max_calls=12)
    assert result.llm_calls == result.llm_steps == 1


# ------------------------------------------------- 12: a failed seed leaves no folder behind


def test_a_seed_refused_for_a_busy_wal_creates_nothing(settings, service, tmp_path):
    from app.retrieval.naive import UnsafeReadError
    from tests.conftest import build_index

    build_index(service, "local", [TXT])
    service.db.close()
    source = settings.storage_dir
    (source / "app.sqlite-wal").write_bytes(b"pending writes")
    dest = tmp_path / "appdata"
    with pytest.raises(UnsafeReadError):
        load_script().seed(source, dest)
    assert not dest.exists()


# ------------------------------------------------- 14: an empty or huge question


@pytest.mark.parametrize("question", ["", "   ", "x" * 5001])
def test_an_empty_or_too_long_question_is_refused_before_any_call(api, question):
    client, _, backend = api
    cid = client.post("/collections", json={"name": "c"}).json()["id"]
    conv = client.post(f"/collections/{cid}/conversations", json={"first_question": "hi"})
    assert client.put("/settings/api-key", json={"key": KEY_A}).status_code == 200
    res = client.post(f"/conversations/{conv.json()['id']}/ask", json={"question": question})
    assert res.status_code == 422 and backend.keys_used == []


@pytest.mark.parametrize("question", ["", "   "])
def test_an_empty_first_question_does_not_start_a_conversation(api, question):
    client, _, _ = api
    cid = client.post("/collections", json={"name": "c"}).json()["id"]
    res = client.post(f"/collections/{cid}/conversations", json={"first_question": question})
    assert res.status_code == 422
    assert client.get(f"/collections/{cid}/conversations").json() == []


# ------------------------------------------------- review of the fixes (D-079)


def test_the_scrub_matches_whole_file_names_only(api):
    _client, services, _ = api
    store = services.chats.store
    cid = services.ingestion.create_collection("local", "s")
    conv = store.create_conversation("local", cid, "t")
    store.add_exchange("local", conv, Turn("user", "q"),
                       Turn("assistant", "See annual_report.pdf, report.pdf and REPORT.PDF.",
                            answer_kind=None))  # fmt: skip
    store.scrub_file_name("local", cid, "report.pdf")
    answer = store.turns("local", conv)[1].content
    assert answer == "See annual_report.pdf, a deleted file and a deleted file."


def test_deleting_one_of_two_same_named_documents_keeps_the_name(api):
    client, services, _ = api
    cid = client.post("/collections", json={"name": "c"}).json()["id"]
    ingestion = services.ingestion
    first = ingestion.upload("local", cid, "notes.txt", b"first plain text file\n")
    ingestion.upload("local", cid, "notes.txt", b"second plain text file\n")
    ingestion.process_pending()
    store = services.chats.store
    conv = store.create_conversation("local", cid, "about notes.txt")
    store.add_exchange("local", conv, Turn("user", "q"),
                       Turn("assistant", "1 document: notes.txt", answer_kind=None))  # fmt: skip
    assert client.delete(f"/documents/{first.document_id}").status_code == 200
    assert store.turns("local", conv)[1].content == "1 document: notes.txt"  # still there


def test_a_concurrent_upload_cannot_pass_the_document_limit(api, monkeypatch):
    client, services, _ = api
    ingestion = services.ingestion
    monkeypatch.setattr(
        ingestion, "s", ingestion.s.model_copy(update={"max_docs_per_collection": 1})
    )
    cid = client.post("/collections", json={"name": "c"}).json()["id"]
    real_save, inner = ingestion.files.save, {}

    def save_then_race(owner_id, collection_id, data):
        stored = real_save(owner_id, collection_id, data)
        if not inner:
            inner["started"] = True
            inner["result"] = ingestion.upload("local", cid, "b.txt", b"another text file\n")
        return stored

    monkeypatch.setattr(ingestion.files, "save", save_then_race)
    from app.ingestion.validate import UploadRejectedError

    with pytest.raises(UploadRejectedError):
        ingestion.upload("local", cid, TXT, corpus_bytes(TXT))
    assert inner["result"].status == "queued"
    files = [p for p in (services.settings.storage_dir / "files").rglob("*") if p.is_file()]
    assert len(files) == 1
