"""Rule 21: deleting a document leaves nothing behind in any store."""

import pytest

from app.storage.db import DOCUMENT_TABLES
from tests.conftest import corpus_bytes

pytestmark = pytest.mark.security


def test_delete_removes_every_trace(service) -> None:
    cid = service.create_collection("local", "c")
    keep = service.upload("local", cid, "n.md", corpus_bytes("lake_orvane_field_notes.md"))
    gone = service.upload("local", cid, "r.pdf", corpus_bytes("velmora_annual_report_2025.pdf"))
    service.process_pending()
    doc = service.db.one("SELECT * FROM documents WHERE id = ?", (gone.document_id,))
    path = service.files.path("local", cid, doc["stored_name"])
    assert path.exists() and service.vectors.count("local", cid, gone.document_id) > 0
    gone_chunks = {c.chunk_id for c in service._load_chunks(gone.document_id)}
    assert {h[0] for h in service.keyword_search("local", cid, "Velmora revenue")} & gone_chunks

    service.delete_document("local", gone.document_id)

    assert service.db.count_document_rows(gone.document_id) == dict.fromkeys(DOCUMENT_TABLES, 0)
    assert service.vectors.count("local", cid, gone.document_id) == 0
    assert not path.exists()
    hits = service.keyword_search("local", cid, "Velmora revenue", k=50)
    hits += service.vector_search("local", cid, "Velmora revenue", k=50)
    assert not {h[0] for h in hits} & gone_chunks
    # the other document is intact
    kept = service.db.count_document_rows(keep.document_id)
    assert kept["chunks"] > 0 and kept["documents"] == 1


def test_deleted_file_can_be_uploaded_again(service) -> None:
    cid = service.create_collection("local", "c")
    data = corpus_bytes("px114_maintenance_log.txt")
    first = service.upload("local", cid, "l.txt", data)
    service.process_pending()
    service.delete_document("local", first.document_id)
    again = service.upload("local", cid, "l.txt", data)
    assert again.status == "queued" and again.document_id != first.document_id


def test_deleting_a_document_keeps_chats_and_marks_citations(service) -> None:
    """D-014 as extended by D-064: chats stay; at read time a citation to the deleted
    document has deleted=True and an empty quote (file name and locator kept)."""
    from app.storage.chats import ChatStore, Turn

    cid = service.create_collection("local", "c")
    gone = service.upload("local", cid, "r.pdf", corpus_bytes("velmora_annual_report_2025.pdf"))
    service.process_pending()
    store = ChatStore(service.db)
    conv = store.create_conversation("local", cid, "t")
    cite = {"document_id": gone.document_id, "file_name": "r.pdf", "locator": "p.2",
            "quote": "revenue rose"}  # fmt: skip
    answer = Turn("assistant", "Revenue rose. [r.pdf, p.2]", answer_kind="verified",
                  citations=[cite])  # fmt: skip
    store.add_exchange("local", conv, Turn("user", "Did revenue rise?"), answer)
    assert store.turns("local", conv)[1].citations == [{**cite, "deleted": False}]

    service.delete_document("local", gone.document_id)

    user, kept = store.turns("local", conv)
    assert user.content == "Did revenue rise?" and kept.content == answer.content
    assert kept.citations == [{**cite, "quote": "", "deleted": True}]
    assert service.db.count_document_rows(gone.document_id) == dict.fromkeys(DOCUMENT_TABLES, 0)


def test_a_delete_during_a_running_job_leaves_nothing_behind(settings, tokenizer, fake_llm):
    """Phase 6 (D-066): the API lets a delete arrive while the document's job runs. The job
    must not write vectors or keyword rows for a document that is gone (found in the Task 7
    smoke test: one orphan vector, which makes every later search raise)."""
    import threading
    import time

    from tests.conftest import make_service

    paused, deleting = threading.Event(), threading.Event()

    def after_step(document_id, step):
        if step == "chunked":
            paused.set()
            deleting.wait(2)
            time.sleep(0.2)  # the delete thread is now inside delete_document (or waiting)

    svc = make_service(settings, tokenizer, fake_llm, after_step=after_step, auto_summarize=False)
    cid = svc.create_collection("local", "c")
    doc = svc.upload("local", cid, "p.txt", corpus_bytes("px114_maintenance_log.txt")).document_id
    job = threading.Thread(target=lambda: svc.run_job(doc))
    job.start()
    assert paused.wait(10)

    def delete():
        deleting.set()
        svc.delete_document("local", doc)

    deleter = threading.Thread(target=delete)
    deleter.start()
    job.join(30)
    deleter.join(30)
    assert svc.db.count_document_rows(doc) == dict.fromkeys(DOCUMENT_TABLES, 0)
    assert svc.vectors.count("local", cid, doc) == 0
    assert svc.db.one("SELECT 1 FROM chunks_fts WHERE document_id = ?", (doc,)) is None


# ------------------------------------------- Phase 8 Task 2 (D-075): chats and the app cache

import logging  # noqa: E402
import sqlite3  # noqa: E402

from app.keys import ApiKeys  # noqa: E402
from app.llm import LLMClient, UsageStore  # noqa: E402
from app.storage.chats import Turn  # noqa: E402
from app.wiring import app_settings, build_app_services  # noqa: E402
from tests.api_helpers import AppBackend, build_client  # noqa: E402
from tests.conftest import FakeClock, make_service  # noqa: E402


def ready_document(client, name="px114_maintenance_log.txt") -> tuple[str, str]:
    cid = client.post("/collections", json={"name": "c"}).json()["id"]
    res = client.post(
        f"/collections/{cid}/documents",
        params={"filename": name},
        content=corpus_bytes(name),
        headers={"Content-Type": "application/octet-stream"},
    )
    doc_id = res.json()["document_id"]
    for _ in range(600):
        docs = client.get(f"/collections/{cid}/documents").json()
        if docs and docs[0]["status"] in ("ready", "failed"):
            break
        import time

        time.sleep(0.05)
    return cid, doc_id


def cited(doc_id: str) -> list[dict]:
    return [{"document_id": doc_id, "file_name": "x.txt", "locator": "l.1", "quote": "text"}]


def test_delete_removes_answers_citing_the_document_and_their_questions(settings, tokenizer):
    client, services, _ = build_client(settings, tokenizer)
    cid, doc_id = ready_document(client)
    store = services.chats.store
    conv = store.create_conversation("local", cid, "chat")
    store.add_exchange("local", conv, Turn("user", "what happened?"),
                       Turn("assistant", "an outage", answer_kind="verified",
                            citations=cited(doc_id)))  # fmt: skip
    store.add_exchange("local", conv, Turn("user", "hello"),
                       Turn("assistant", "hi there", answer_kind=None))  # fmt: skip
    res = client.delete(f"/documents/{doc_id}")
    assert res.status_code == 200 and res.json()["answers_removed"] == 1
    kept = [m["content"] for m in client.get(f"/conversations/{conv}/messages").json()]
    assert kept == ["hello", "hi there"]
    listed = client.get(f"/collections/{cid}/conversations").json()
    assert listed[0]["removed_answers"] == 1


def test_delete_clears_the_app_cache_and_keeps_the_counter(settings, tokenizer, tmp_path):
    s = app_settings(
        settings.model_copy(update={"max_llm_retries": 0, "usage_db_path": tmp_path / "u.sqlite"})
    )
    keys = ApiKeys()
    llm = LLMClient(s, UsageStore(s.usage_db_path), AppBackend(), FakeClock(), keys=keys)
    ingestion = make_service(s, tokenizer, llm, auto_summarize=False)
    services = build_app_services(s, ingestion=ingestion, llm=llm, keys=keys)
    cid = ingestion.create_collection("local", "c")
    doc = ingestion.upload("local", cid, "n.md", corpus_bytes("lake_orvane_field_notes.md"))
    ingestion.process_pending()
    llm.cache_store.cache_put("k1", "m", "answer about the lake", 1, 1)
    llm.usage.cache_put("shared-key", "m", "stays", 1, 1)  # the usage file: never cleared
    result = services.delete_document("local", doc.document_id)
    assert result["cache_rows_cleared"] == 1
    con = sqlite3.connect(s.llm_cache_path)
    assert con.execute("SELECT COUNT(*) FROM llm_cache").fetchone()[0] == 0
    con.close()
    con = sqlite3.connect(s.usage_db_path)
    assert con.execute("SELECT COUNT(*) FROM llm_cache").fetchone()[0] == 1  # not the app cache
    con.close()


def test_delete_with_a_shared_cache_still_deletes_and_warns(settings, tokenizer, caplog):
    client, services, _ = build_client(settings, tokenizer)  # cache = the usage file: refused
    cid, doc_id = ready_document(client)
    with caplog.at_level(logging.WARNING):
        res = client.delete(f"/documents/{doc_id}")
    assert res.status_code == 200 and res.json()["cache_rows_cleared"] == 0
    assert client.get(f"/collections/{cid}/documents").json() == []
    assert "cache" in caplog.text.lower()


def test_a_failure_in_the_chat_cleanup_leaves_the_document_and_a_retry_succeeds(
    settings, tokenizer, monkeypatch
):
    """D-076: the chat cleanup runs first, so when it fails the document is still there and
    the same delete can simply be run again."""
    client, services, _ = build_client(settings, tokenizer)
    cid, doc_id = ready_document(client)
    store = services.chats.store
    conv = store.create_conversation("local", cid, "chat")
    store.add_exchange("local", conv, Turn("user", "what happened?"),
                       Turn("assistant", "an outage", answer_kind="verified",
                            citations=cited(doc_id)))  # fmt: skip
    real = store.remove_answers_citing

    def broken(owner_id, document_id):
        raise RuntimeError("disk full")

    monkeypatch.setattr(store, "remove_answers_citing", broken)
    with pytest.raises(RuntimeError, match="disk full"):
        services.delete_document("local", doc_id)
    assert [d["id"] for d in client.get(f"/collections/{cid}/documents").json()] == [doc_id]
    monkeypatch.setattr(store, "remove_answers_citing", real)
    result = services.delete_document("local", doc_id)
    assert result["answers_removed"] == 1
    assert client.get(f"/collections/{cid}/documents").json() == []


def test_a_delete_of_an_unknown_document_removes_no_answers(settings, tokenizer):
    """The ownership check comes first: a wrong id must not remove anyone's answers."""
    client, services, _ = build_client(settings, tokenizer)
    cid, _doc = ready_document(client)
    store = services.chats.store
    conv = store.create_conversation("local", cid, "chat")
    store.add_exchange("local", conv, Turn("user", "q"),
                       Turn("assistant", "a", answer_kind="verified",
                            citations=cited("no-such-doc")))  # fmt: skip
    assert client.delete("/documents/no-such-doc").status_code == 404
    assert len(client.get(f"/conversations/{conv}/messages").json()) == 2


def test_an_answer_stored_while_the_delete_waits_is_removed_too(settings, tokenizer, monkeypatch):
    """Final review, Important 1: the delete waits for the document's lock (a running summary);
    a question that finishes in that wait still sees the document and stores its answer. The
    chat cleanup runs again after the document is gone, so that answer does not survive."""
    client, services, _ = build_client(settings, tokenizer)
    cid, doc_id = ready_document(client)
    store = services.chats.store
    conv = store.create_conversation("local", cid, "chat")
    real = services.ingestion.delete_document

    def slow_delete(owner_id, document_id):
        store.add_exchange("local", conv, Turn("user", "late question"),
                           Turn("assistant", "late answer", answer_kind="verified",
                                citations=cited(document_id)))  # fmt: skip
        return real(owner_id, document_id)

    monkeypatch.setattr(services.ingestion, "delete_document", slow_delete)
    result = services.delete_document("local", doc_id)
    assert result["answers_removed"] == 1
    assert client.get(f"/conversations/{conv}/messages").json() == []


def test_delete_scrubs_the_file_name_from_titles_and_condensed_questions(settings, tokenizer):
    """Review of Phase 8, minor: a conversation title or a rewritten question that names the
    deleted file would keep a trace of it (rule 21). Other collections are left alone."""
    client, services, _ = build_client(settings, tokenizer)
    cid, doc_id = ready_document(client)
    other = client.post("/collections", json={"name": "other"}).json()["id"]
    store = services.chats.store
    conv = store.create_conversation("local", cid, "About px114_maintenance_log.txt")
    keep = store.create_conversation("local", other, "About px114_maintenance_log.txt")
    store.add_exchange("local", conv, Turn("user", "and then?",
                       standalone_question="What does PX114_Maintenance_Log.txt say next?"),
                       Turn("assistant", "hi", answer_kind=None))  # fmt: skip
    assert client.delete(f"/documents/{doc_id}").status_code == 200
    titles = {c["id"]: c["title"] for c in client.get(f"/collections/{cid}/conversations").json()}
    assert "px114" not in titles[conv].lower() and titles[conv] == "About a deleted file"
    other_titles = client.get(f"/collections/{other}/conversations").json()
    assert other_titles[0]["title"] == "About px114_maintenance_log.txt"  # another collection
    turns = store.turns("local", conv)
    assert "px114" not in (turns[0].standalone_question or "").lower()
    assert turns[0].content == "and then?"  # the user's own words are untouched
    assert keep
