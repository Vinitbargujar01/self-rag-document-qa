"""End-to-end ingestion with real Chroma + SQLite, a fake embedder and a fake LLM (rule 10)."""

import pytest

from app.ingestion.service import CollectionNeedsReindexError
from tests.conftest import corpus_bytes, corpus_files, make_service

OWNER = "local"


def _ingest_all(service):
    cid = service.create_collection(OWNER, "bench")
    ids = {
        p.name: service.upload(OWNER, cid, p.name, p.read_bytes()).document_id
        for p in corpus_files()
    }
    results = service.process_pending()
    return cid, ids, results


def test_whole_corpus_becomes_ready(service) -> None:
    cid, ids, results = _ingest_all(service)
    assert set(results.values()) == {"ready"} and len(results) == 5
    docs = service.list_documents(OWNER, cid)
    assert all(d["status"] == "ready" and d["chunks"] > 0 for d in docs)
    report = service.parse_report(OWNER, ids["northbridge_transit_handbook.pdf"])
    assert report["pages"] == 40 and report["empty_pages"] == [39] and report["tables"] == 1
    assert report["max_chunk_tokens"] <= service.s.chunk_max_tokens
    assert report["summary_sentences"] > 0


def test_every_store_holds_the_same_chunks(service) -> None:
    cid, ids, _ = _ingest_all(service)
    for doc_id in ids.values():
        rows = service.db.count_document_rows(doc_id)
        assert rows["chunks"] == rows["chunks_fts"] == service.vectors.count(OWNER, cid, doc_id)


def test_reupload_is_skipped_as_duplicate(service) -> None:
    cid, ids, _ = _ingest_all(service)
    again = service.upload(
        OWNER, cid, "renamed.pdf", corpus_bytes("velmora_annual_report_2025.pdf")
    )
    assert again.status == "duplicate"
    assert again.document_id == ids["velmora_annual_report_2025.pdf"]
    assert len(service.list_documents(OWNER, cid)) == 5
    assert service.process_pending() == {}


def test_same_file_in_another_collection_is_not_a_duplicate(service) -> None:
    a = service.create_collection(OWNER, "a")
    b = service.create_collection(OWNER, "b")
    data = corpus_bytes("lake_orvane_field_notes.md")
    assert service.upload(OWNER, a, "n.md", data).status == "queued"
    assert service.upload(OWNER, b, "n.md", data).status == "queued"


def test_crash_after_embedding_resumes_without_duplicates(settings, tokenizer, fake_llm) -> None:
    crashed = []

    def crash_once(doc_id, step):
        if step == "embedded" and not crashed:
            crashed.append(doc_id)
            raise RuntimeError("simulated crash")

    service = make_service(settings, tokenizer, fake_llm, after_step=crash_once)
    cid = service.create_collection(OWNER, "c")
    doc = service.upload(OWNER, cid, "r.pdf", corpus_bytes("velmora_annual_report_2025.pdf"))
    assert service.run_job(doc.document_id) == "failed"
    report = service.parse_report(OWNER, doc.document_id)
    assert report["status"] == "failed" and report["step"] == "embedded"
    assert "simulated crash" in report["error"]

    assert service.process_pending() == {doc.document_id: "ready"}  # resumes from 'embedded'
    rows = service.db.count_document_rows(doc.document_id)
    assert (
        rows["chunks"] == rows["chunks_fts"] == service.vectors.count(OWNER, cid, doc.document_id)
    )
    assert service.parse_report(OWNER, doc.document_id)["attempts"] == 2


def test_interrupted_job_is_recovered(service) -> None:
    cid = service.create_collection(OWNER, "c")
    doc = service.upload(OWNER, cid, "l.txt", corpus_bytes("px114_maintenance_log.txt"))
    service._set_job(doc.document_id, status="running")  # process died mid-job
    assert service.recover() == 1
    assert service.process_pending() == {doc.document_id: "ready"}


def test_failed_parse_marks_document_failed(service) -> None:
    cid = service.create_collection(OWNER, "c")
    # valid PDF header and page count, but every page is blank: nothing to index
    import pymupdf

    blank = pymupdf.open()
    blank.new_page()
    doc = service.upload(OWNER, cid, "blank.pdf", blank.tobytes())
    assert service.run_job(doc.document_id) == "failed"
    assert "no extractable text" in service.parse_report(OWNER, doc.document_id)["error"]


def test_indexes_persist_after_reopening(settings, tokenizer, fake_llm) -> None:
    first = make_service(settings, tokenizer, fake_llm)
    cid = first.create_collection(OWNER, "persist")
    first.upload(OWNER, cid, "m.docx", corpus_bytes("halcyon7_user_manual.docx"))
    first.process_pending()
    first.db.close()

    reopened = make_service(settings, tokenizer, fake_llm)
    hits = reopened.keyword_search(OWNER, cid, "E-47 inlet pressure")
    assert hits
    vector_hits = reopened.vector_search(OWNER, cid, "error E-47 inlet pressure too low")
    assert vector_hits and vector_hits[0][0] in {
        h[0] for h in reopened.keyword_search(OWNER, cid, "E-47", k=20)
    }


def test_changed_settings_flag_the_collection(settings, tokenizer, fake_llm) -> None:
    service = make_service(settings, tokenizer, fake_llm)
    cid = service.create_collection(OWNER, "c")
    changed = settings.model_copy(update={"chunk_target_tokens": 300})
    other = make_service(changed, tokenizer, fake_llm)
    with pytest.raises(CollectionNeedsReindexError):
        other.upload(OWNER, cid, "l.txt", corpus_bytes("px114_maintenance_log.txt"))
    row = other.db.one("SELECT needs_reindex FROM collections WHERE id = ?", (cid,))
    assert row["needs_reindex"] == 1


def test_background_submit_runs_the_job(service) -> None:
    cid = service.create_collection(OWNER, "bg")
    doc = service.upload(OWNER, cid, "n.md", corpus_bytes("lake_orvane_field_notes.md"))
    assert service.submit(doc.document_id).result(timeout=120) == "ready"


# ------------------------------------------- Phase 8 Task 4 (D-075): no document stays "processing"


def _corrupt_report(service, name="px114_maintenance_log.txt"):
    cid = service.create_collection(OWNER, "c")
    doc = service.upload(OWNER, cid, name, corpus_bytes(name)).document_id
    with service.db.tx() as con:  # the stored parse report is not valid JSON
        con.execute("UPDATE documents SET parse_report = ? WHERE id = ?", ("not json {", doc))
    return cid, doc


def test_an_error_before_parsing_marks_the_document_failed(service) -> None:
    cid, doc = _corrupt_report(service)
    assert service.run_job(doc) == "failed"  # it must not raise
    row = service.db.one("SELECT status, error FROM documents WHERE id = ?", (doc,))
    assert row["status"] == "failed" and row["error"]
    assert "Traceback" not in row["error"] and "JSONDecodeError" in row["error"]
    job = service.db.one("SELECT status, error FROM jobs WHERE document_id = ?", (doc,))
    assert job["status"] == "failed" and job["error"] == row["error"]


def test_a_failed_document_is_listed_failed_not_processing(service) -> None:
    cid, doc = _corrupt_report(service)
    service.run_job(doc)
    [listed] = service.list_documents(OWNER, cid)
    assert listed["status"] == "failed" and listed["error"]


def test_a_stuck_processing_document_ends_failed_after_the_attempt_limit(service) -> None:
    """A document left 'processing' by a crash is re-run by recover(); if it keeps failing, the
    attempt limit ends it as failed, never 'processing' forever."""
    cid, doc = _corrupt_report(service)
    for _ in range(service.s.max_job_attempts + 1):
        service.recover()
        service.run_job(doc)
    assert service.db.one("SELECT status FROM documents WHERE id = ?", (doc,))["status"] == "failed"


def test_a_crash_on_the_last_allowed_attempt_does_not_leave_the_document_processing(
    service,
) -> None:
    """Review of group 8.1, Important 1: the process died during the last attempt, so the job is
    'running' with every attempt used and the document 'processing'. recover() re-queues the job,
    and running it must now end both as failed, with a plain message, not return 'processing'."""
    name = "px114_maintenance_log.txt"
    cid = service.create_collection(OWNER, "c")
    doc = service.upload(OWNER, cid, name, corpus_bytes(name)).document_id
    with service.db.tx() as con:
        con.execute(
            "UPDATE jobs SET status = 'running', attempts = ? WHERE document_id = ?",
            (service.s.max_job_attempts, doc),
        )
    assert service.recover() == 1
    assert service.run_job(doc) == "failed"
    row = service.db.one("SELECT status, error FROM documents WHERE id = ?", (doc,))
    assert row["status"] == "failed" and "too many times" in row["error"]
    assert "Traceback" not in row["error"]
    job = service.db.one("SELECT status FROM jobs WHERE document_id = ?", (doc,))
    assert job["status"] == "failed"


def test_a_ready_document_with_used_up_attempts_stays_ready(service) -> None:
    name = "px114_maintenance_log.txt"
    cid = service.create_collection(OWNER, "c")
    doc = service.upload(OWNER, cid, name, corpus_bytes(name)).document_id
    assert service.run_job(doc) == "ready"
    with service.db.tx() as con:
        con.execute("UPDATE jobs SET attempts = ? WHERE document_id = ?",
                    (service.s.max_job_attempts, doc))  # fmt: skip
    assert service.run_job(doc) == "ready"
