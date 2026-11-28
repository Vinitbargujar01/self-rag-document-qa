"""Rule 20: one owner can never retrieve, list, read or delete another owner's data."""

import pytest

from app.ingestion.service import NotFoundError
from tests.conftest import corpus_bytes

pytestmark = pytest.mark.security


@pytest.fixture
def two_owners(service):
    a_col = service.create_collection("alice", "docs")
    doc = service.upload("alice", a_col, "r.pdf", corpus_bytes("velmora_annual_report_2025.pdf"))
    service.process_pending()
    b_col = service.create_collection("bob", "docs")
    service.upload("bob", b_col, "n.md", corpus_bytes("lake_orvane_field_notes.md"))
    service.process_pending()
    return service, a_col, b_col, doc.document_id


def test_owner_sees_own_results(two_owners) -> None:
    service, a_col, _, _ = two_owners
    assert service.keyword_search("alice", a_col, "Velmora revenue")
    assert service.vector_search("alice", a_col, "Velmora revenue")


def test_other_owner_cannot_use_the_collection(two_owners) -> None:
    service, a_col, _, doc_id = two_owners
    for call in (
        lambda: service.vector_search("bob", a_col, "Velmora revenue"),
        lambda: service.keyword_search("bob", a_col, "Velmora revenue"),
        lambda: service.list_documents("bob", a_col),
        lambda: service.parse_report("bob", doc_id),
        lambda: service.summary("bob", doc_id),
        lambda: service.delete_document("bob", doc_id),
        lambda: service.upload("bob", a_col, "x.txt", b"hello there"),
    ):
        with pytest.raises(NotFoundError):
            call()
    assert service.parse_report("alice", doc_id)["status"] == "ready"  # untouched


def test_stores_filter_by_owner_even_with_a_known_collection_id(two_owners) -> None:
    service, a_col, _, doc_id = two_owners
    vector = service.embedder.embed_query("Velmora revenue")
    assert service.vectors.query("alice", a_col, vector, 10)
    assert service.vectors.query("bob", a_col, vector, 10) == []
    assert service.db.keyword_search("bob", a_col, "Velmora revenue") == []
    assert service.vectors.count("bob", a_col) == 0


def test_own_collection_never_returns_other_owner_chunks(two_owners) -> None:
    service, a_col, b_col, _ = two_owners
    alice_chunks = {
        r["id"] for r in service.db.query("SELECT id FROM chunks WHERE owner_id = 'alice'")
    }
    hits = service.vector_search("bob", b_col, "Velmora revenue Halcyon", k=50)
    hits += service.keyword_search("bob", b_col, "Velmora revenue Halcyon", k=50)
    assert hits and not ({h[0] for h in hits} & alice_chunks)


def test_baseline_retrieval_never_returns_other_owner_chunks(two_owners, tmp_path) -> None:
    """Phase 2 (D-037): the read-only loader, the Chroma copy and the naive retriever all
    filter by owner; another owner's collection can't even be opened."""
    from app.ingestion.embed import FakeEmbedder
    from app.retrieval.naive import load_chunks, open_readonly, open_retriever

    service, a_col, b_col, _ = two_owners
    service.db.close()
    storage = service.s.storage_dir
    con = open_readonly(storage / "app.sqlite")
    bob = load_chunks(con, "bob", b_col)
    assert bob and all(c.owner_id == "bob" for c in bob)
    assert load_chunks(con, "bob", a_col) == []
    with pytest.raises(LookupError):
        open_retriever(storage, tmp_path / "copy-a", "bob", a_col, FakeEmbedder())
    retriever = open_retriever(storage, tmp_path / "copy-b", "bob", b_col, FakeEmbedder())
    hits = retriever.search("bob", b_col, "Velmora revenue Halcyon", k=50)
    assert hits and all(c.owner_id == "bob" and c.collection_id == b_col for c, _ in hits)


# ------------------------------------------- doc_ids filter in search (4.8, D-051, D-060)


def test_doc_ids_filter_and_owner(service) -> None:
    from app.retrieval.hybrid import HybridRetriever
    from app.retrieval.keyword import KeywordRetriever
    from app.retrieval.naive import NaiveRetriever, load_chunks
    from tests.conftest import build_index

    names = ["velmora_annual_report_2025.pdf", "px114_maintenance_log.txt"]
    a_col, a_ids = build_index(service, "alice", names)
    build_index(service, "bob", names)
    con = service.db._con
    chunks = load_chunks(con, "alice", a_col)
    vector = NaiveRetriever(service.vectors, chunks, service.embedder)
    keyword = KeywordRetriever(con, chunks)
    hybrid = HybridRetriever(vector, keyword, candidates=25, rrf_k=60)
    query = "PX-114 capacity plant maintenance"
    report = a_ids["velmora_annual_report_2025.pdf"]
    for retriever in (vector, keyword, hybrid):
        hits = retriever.search("alice", a_col, query, 10, doc_ids=[report])
        assert hits and {c.document_id for c, _ in hits} == {report}, retriever
        assert {c.owner_id for c, _ in hits} == {"alice"}
        everything = retriever.search("alice", a_col, query, 10, doc_ids=None)
        assert {c.document_id for c, _ in everything} == set(a_ids.values()), retriever
        assert retriever.search("alice", a_col, query, 10, doc_ids=[]) == []  # none selected


# ------------------------------------------------------------------ Phase 5 chats (D-064)


def test_another_owners_conversation_is_refused(two_owners) -> None:
    from app.storage.chats import ChatStore, ConversationNotFoundError, Turn

    service, a_col, _, _ = two_owners
    store = ChatStore(service.db)
    conv = store.create_conversation("alice", a_col, "mine")
    store.add_turn("alice", conv, Turn("user", "secret question"))
    for call in (
        lambda: store.conversation("bob", conv),
        lambda: store.turns("bob", conv),
        lambda: store.add_turn("bob", conv, Turn("user", "q")),
        lambda: store.add_exchange("bob", conv, Turn("user", "q"), Turn("assistant", "a")),
    ):
        with pytest.raises(ConversationNotFoundError):
            call()
    assert [t.content for t in store.turns("alice", conv)] == ["secret question"]
    assert store.list_conversations("bob", a_col) == []


def test_conversation_in_another_owners_collection_is_refused(two_owners) -> None:
    from app.storage.chats import ChatStore, ConversationNotFoundError

    service, a_col, _, _ = two_owners
    store = ChatStore(service.db)
    for owner, cid in (("bob", a_col), ("alice", "no-such-id")):
        with pytest.raises(ConversationNotFoundError):
            store.create_conversation(owner, cid, "t")
    assert service.db.one("SELECT COUNT(*) AS n FROM conversations")["n"] == 0
