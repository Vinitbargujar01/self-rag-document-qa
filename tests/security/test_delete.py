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
