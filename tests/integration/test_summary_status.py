"""D-034: a failed summary leaves the document ready (searchable) with summary 'pending', and
it is retried automatically with backoff, inside the daily budget."""

import sqlite3

import pytest

from app.ingestion.service import next_pacific_midnight
from app.llm import LLMClient, ProviderUnavailableError, UsageStore
from app.storage.db import SCHEMA, Database
from tests.conftest import FakeSummaryBackend, corpus_bytes, make_service

OWNER = "local"
T0 = 1_800_000_000.0  # fixed wall clock for the service


class FlakyBackend(FakeSummaryBackend):
    """Fails while `failing` is True, then behaves like the fake summarizer."""

    def __init__(self, error: Exception) -> None:
        super().__init__()
        self.error = error
        self.failing = True
        self.attempts = 0

    def invoke_structured(self, model, schema, messages, temperature):
        self.attempts += 1
        if self.failing:
            raise self.error
        return super().invoke_structured(model, schema, messages, temperature)


class Clock:
    def __init__(self) -> None:
        self.t = T0

    def __call__(self) -> float:
        return self.t


@pytest.fixture
def setup(settings, tokenizer, fake_clock):
    def build(error: Exception | None = None, **overrides):
        error = error or ValueError("model returned nonsense")
        s = settings.model_copy(update={"max_llm_retries": 0, **overrides})
        backend = FlakyBackend(error)
        llm = LLMClient(s, UsageStore(s.storage_dir / "llm.sqlite"), backend, fake_clock)
        clock = Clock()
        service = make_service(s, tokenizer, llm, clock=clock)
        cid = service.create_collection(OWNER, "c")
        return service, backend, clock, cid

    return build


def _upload(service, cid, name="velmora_annual_report_2025.pdf"):
    return service.upload(OWNER, cid, name, corpus_bytes(name)).document_id


def test_failed_summary_leaves_document_ready_and_searchable(setup) -> None:
    service, _, _, cid = setup()
    doc = _upload(service, cid)
    assert service.process_pending() == {doc: "ready"}
    report = service.parse_report(OWNER, doc)
    assert report["status"] == "ready" and report["error"] is None
    assert report["summary_status"] == "pending"
    assert "nonsense" in report["summary_error"]
    assert report["summary_next_at"] == pytest.approx(T0 + 3600)
    assert report["step"] == "indexed"
    assert service.keyword_search(OWNER, cid, "Velmora revenue")
    assert service.vector_search(OWNER, cid, "Velmora revenue")
    assert service.list_documents(OWNER, cid)[0]["summary_status"] == "pending"


def test_retry_waits_for_its_time_then_succeeds(setup) -> None:
    service, backend, clock, cid = setup()
    doc = _upload(service, cid)
    service.process_pending()
    sent = backend.attempts
    backend.failing = False

    clock.t = T0 + 600  # too early: nothing is sent
    assert service.run_due_summaries() == {}
    assert backend.attempts == sent

    clock.t = T0 + 3601
    assert service.run_due_summaries() == {doc: "done"}
    report = service.parse_report(OWNER, doc)
    assert report["summary_status"] == "done" and report["summary_error"] is None
    assert report["step"] == "summarized" and report["summary_sentences"] > 0
    assert service.summary(OWNER, doc)


def test_backoff_doubles_then_gives_up_then_manual_retry(setup) -> None:
    service, backend, clock, cid = setup(max_summary_attempts=3)
    doc = _upload(service, cid)
    service.process_pending()  # attempt 1, next in 1 h
    clock.t = T0 + 3600
    assert service.run_due_summaries() == {doc: "pending"}  # attempt 2, next in 2 h
    assert service.parse_report(OWNER, doc)["summary_next_at"] == pytest.approx(clock.t + 7200)
    clock.t += 7200
    assert service.run_due_summaries() == {doc: "failed"}  # attempt 3 = max
    report = service.parse_report(OWNER, doc)
    assert report["summary_status"] == "failed" and report["status"] == "ready"
    clock.t += 10**6
    assert service.run_due_summaries() == {}  # no more automatic attempts

    backend.failing = False
    assert service.retry_summary(OWNER, doc) == "done"


def test_retry_respects_the_daily_budget_reserve(setup) -> None:
    service, backend, clock, cid = setup()
    backend.failing = False
    model = service.llm.model_for("summarizer")
    for _ in range(400):  # budget 450, reserve 50: no room left for automatic summaries
        service.llm.usage.record_request(model)
    doc = _upload(service, cid)
    assert service.process_pending() == {doc: "ready"}
    report = service.parse_report(OWNER, doc)
    assert backend.attempts == 0
    assert report["summary_status"] == "pending"
    assert report["summary_error"] == "waiting for daily budget"
    assert report["summary_attempts"] == 0
    assert report["summary_next_at"] == next_pacific_midnight(T0)


def test_open_circuit_costs_nothing_and_stops_the_retry_loop(setup) -> None:
    service, backend, clock, cid = setup(ProviderUnavailableError("circuit open"))
    first = _upload(service, cid, "velmora_annual_report_2025.pdf")
    second = _upload(service, cid, "lake_orvane_field_notes.md")
    service.process_pending()
    attempts_after_ingest = backend.attempts
    for doc in (first, second):
        report = service.parse_report(OWNER, doc)
        assert report["summary_status"] == "pending" and report["summary_attempts"] == 0

    clock.t = T0 + 3601
    results = service.run_due_summaries()
    assert len(results) == 1  # stopped after the first "not now"
    assert backend.attempts == attempts_after_ingest + 1


def test_no_llm_means_summary_skipped(settings, tokenizer) -> None:
    service = make_service(settings, tokenizer, None)
    cid = service.create_collection(OWNER, "c")
    doc = _upload(service, cid, "px114_maintenance_log.txt")
    assert service.process_pending() == {doc: "ready"}
    assert service.parse_report(OWNER, doc)["summary_status"] == "skipped"


def test_old_database_is_migrated(tmp_path) -> None:
    """Before D-034 a failed summary failed the document; opening the DB fixes that."""
    path = tmp_path / "app.sqlite"
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)  # the original schema, without summary_* columns
    con.execute("INSERT INTO collections VALUES ('c', 'o', 'n', 'm', 400, 480, 0.12, '1', 0, 0)")
    rows = [
        ("failed_doc", "failed", "indexed", "RateLimitedError: 503"),
        ("good_doc", "ready", "summarized", None),
        ("broken_parse", "failed", "pending", "ParseError: bad"),
    ]
    for doc_id, status, step, error in rows:
        con.execute(
            "INSERT INTO documents (id, owner_id, collection_id, file_name, stored_name, sha256,"
            " kind, size_bytes, status, error, created_at, updated_at)"
            " VALUES (?, 'o', 'c', ?, 's', ?, 'pdf', 1, ?, ?, 100, 200)",
            (doc_id, doc_id, doc_id, status, error),
        )
        con.execute(
            "INSERT INTO jobs VALUES (?, 'o', 'c', ?, ?, 3, ?, 200)",
            (doc_id, "done" if status == "ready" else "failed", step, error),
        )
    con.execute("INSERT INTO summaries VALUES ('good_doc', 'o', 'c', 1, 0)")
    con.commit()
    con.close()

    db = Database(path)
    get = {r["id"]: r for r in db.query("SELECT * FROM documents")}
    jobs = {r["document_id"]: r for r in db.query("SELECT * FROM jobs")}
    assert get["failed_doc"]["status"] == "ready"
    assert get["failed_doc"]["summary_status"] == "pending"
    assert get["failed_doc"]["summary_error"] == "RateLimitedError: 503"
    assert get["failed_doc"]["summary_next_at"] == 200 + 3600  # an hour after the failure
    assert jobs["failed_doc"]["status"] == "done"
    assert get["good_doc"]["summary_status"] == "done"
    assert get["broken_parse"]["status"] == "failed"  # a real failure stays failed
    db.close()
    Database(path).close()  # migrating twice is harmless


def test_stored_summary_error_contains_googles_status_and_message(setup) -> None:
    from tests.unit.test_llm import wrapped

    error = wrapped(429, "RESOURCE_EXHAUSTED", "Quota exceeded for requests per minute.")
    service, _, _, cid = setup(error)
    doc = _upload(service, cid)
    service.process_pending()
    stored = service.parse_report(OWNER, doc)["summary_error"]
    assert "HTTP 429 RESOURCE_EXHAUSTED: Quota exceeded for requests per minute." in stored
    assert stored.startswith("RateLimitedError: gemini-3.5-flash-lite: HTTP 429")


def test_auto_summarize_off_sends_nothing_and_leaves_the_document_searchable(
    settings, tokenizer, fake_llm
) -> None:
    """D-066: in the app, uploads never spend requests; the summary waits for the button."""
    svc = make_service(settings, tokenizer, fake_llm, auto_summarize=False)
    cid = svc.create_collection(OWNER, "c")
    doc = svc.upload(
        OWNER, cid, "px114_maintenance_log.txt", corpus_bytes("px114_maintenance_log.txt")
    )
    assert svc.run_job(doc.document_id) == "ready"
    row = svc.list_documents(OWNER, cid)[0]
    assert row["status"] == "ready" and row["summary_status"] == "skipped"
    assert svc.parse_report(OWNER, doc.document_id)["summary_error"] == "not requested"
    assert fake_llm.requests_sent == 0 and fake_llm.backend.calls == []
    assert svc.keyword_search(OWNER, cid, "PX-114")
    assert svc.run_due_summaries() == {}  # never picked up automatically
    assert fake_llm.requests_sent == 0


def test_summarize_button_makes_the_summary(settings, tokenizer, fake_llm) -> None:
    svc = make_service(settings, tokenizer, fake_llm, auto_summarize=False)
    cid = svc.create_collection(OWNER, "c")
    doc = svc.upload(
        OWNER, cid, "px114_maintenance_log.txt", corpus_bytes("px114_maintenance_log.txt")
    )
    svc.run_job(doc.document_id)
    assert svc.summary_estimate(OWNER, doc.document_id) == 1
    assert svc.retry_summary(OWNER, doc.document_id) == "done"
    assert svc.summary(OWNER, doc.document_id)
    assert fake_llm.requests_sent == 1
