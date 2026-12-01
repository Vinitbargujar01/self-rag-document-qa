"""Phase 6 (D-066): the app's services wired once, over live storage and a switchable key."""

from __future__ import annotations

import dataclasses

import pytest

from app.graph.nodes import AnalyzeDecision, CondenseDecision
from app.keys import ApiKeys
from app.llm import LLMClient, UsageStore
from app.wiring import build_app_services, graph_deps_from_settings
from eval.group3_demo import group3_deps
from tests.conftest import FakeClock, build_index, corpus_bytes, make_service

KEY_A = "AIzaFAKE-wire-A-4444444444444444444444"
KEY_B = "AIzaFAKE-wire-B-5555555555555555555555"


class ChatOnlyBackend:
    """Every question is chat (answered from the document list); records the key per call."""

    def __init__(self) -> None:
        self.keys_used: list[str] = []

    def invoke_structured(self, model, schema, messages, temperature, api_key=None):
        self.keys_used.append(api_key.get_secret_value() if api_key is not None else None)
        if schema is AnalyzeDecision:
            return AnalyzeDecision(intent="chat", reason="r"), 10, 2
        if schema is CondenseDecision:
            return (
                CondenseDecision(standalone_question="Which documents are there?", reason="r"),
                10,
                2,
            )
        raise AssertionError(schema.__name__)


@pytest.fixture
def app(settings, tokenizer):
    s = settings.model_copy(update={"max_llm_retries": 0, "llm_cache_enabled": False})
    keys = ApiKeys(env=lambda: None)
    backend = ChatOnlyBackend()
    llm = LLMClient(s, UsageStore(s.storage_dir / "llm.sqlite"), backend, FakeClock(), keys=keys)
    ingestion = make_service(s, tokenizer, llm, auto_summarize=False)
    services = build_app_services(s, ingestion=ingestion, llm=llm, keys=keys)
    return services, backend


def test_graph_deps_match_the_closed_runners_except_condensing(settings) -> None:
    kw = {"llm": object(), "retriever": object(), "list_documents": lambda o, c: [],
          "overview": None}  # fmt: skip
    ours = graph_deps_from_settings(settings, **kw)
    theirs = group3_deps(settings, **kw)
    assert ours.condense_on_error == "continue"
    assert ours.condense_max_chars == settings.condense_max_chars
    assert dataclasses.replace(ours, condense_on_error="raise", condense_max_chars=500) == (
        dataclasses.replace(theirs, condense_max_chars=500)
    )


def test_a_document_uploaded_after_start_is_found(app) -> None:
    services, _ = app
    svc = services.ingestion
    cid = svc.create_collection("local", "mine")
    assert services.retriever.search("local", cid, "PX-114", 5) == []
    doc = svc.upload(
        "local", cid, "px114_maintenance_log.txt", corpus_bytes("px114_maintenance_log.txt")
    )
    svc.run_job(doc.document_id)
    hits = services.retriever.search("local", cid, "PX-114", 5)
    assert hits and {r.document_id for r, _ in hits} == {doc.document_id}


def test_a_deleted_document_is_never_returned(app) -> None:
    services, _ = app
    cid, ids = build_index(services.ingestion, "local", ["px114_maintenance_log.txt"])
    services.ingestion.delete_document("local", ids["px114_maintenance_log.txt"])
    assert services.retriever.search("local", cid, "PX-114", 5) == []


def test_another_owners_chunks_are_never_returned(app) -> None:
    services, _ = app
    theirs, _ = build_index(services.ingestion, "someone-else", ["px114_maintenance_log.txt"])
    mine, _ = build_index(services.ingestion, "local", ["lake_orvane_field_notes.md"])
    hits = services.retriever.search("local", mine, "PX-114 maintenance", 5)
    assert all(r.owner_id == "local" and r.collection_id == mine for r, _ in hits)
    assert services.retriever.search("local", theirs, "PX-114", 5) == []


def test_the_chat_lookup_filters_by_owner(app) -> None:
    services, _ = app
    cid, _ = build_index(services.ingestion, "someone-else", ["px114_maintenance_log.txt"])
    [(record, _)] = services.retriever.search("someone-else", cid, "PX-114", 1)
    assert services.chats.lookup("local", [record.chunk_id]) == {}
    assert services.chats.lookup("someone-else", [record.chunk_id]).keys() == {record.chunk_id}


def test_a_key_switch_between_questions_moves_the_next_question(app) -> None:
    services, backend = app
    cid = services.ingestion.create_collection("local", "mine")
    conv = services.chats.start("local", cid, "Which documents are there?")
    services.keys.set(KEY_A)
    first = services.chats.ask("local", conv, "Which documents are there?")
    services.keys.set(KEY_B)
    services.chats.ask("local", conv, "And now?")
    assert first.trace[0]["node"] == "analyze_query"
    assert backend.keys_used == [KEY_A, KEY_B, KEY_B]  # analyze; condense + analyze


def test_the_graph_is_compiled_once(app) -> None:
    services, _ = app
    assert services.chats.graph is services.graph


def test_the_chat_lookup_resolves_summary_sentences(app) -> None:
    """Review finding 1: an overview answer cites summary sentences (ids `sum:<doc>:<i>`);
    the chat lookup must find them, for this owner only, or the answer has no Sources."""
    services, _ = app
    svc = services.ingestion
    cid, ids = build_index(svc, "local", ["px114_maintenance_log.txt"])
    doc = ids["px114_maintenance_log.txt"]
    with svc.db.tx() as con:
        con.execute(
            "INSERT INTO summary_sentences (document_id, owner_id, collection_id, idx, text,"
            " locators) VALUES (?, ?, ?, ?, ?, ?)",
            (doc, "local", cid, 0, "A log of plant events.", '[{"lines": [1, 12]}]'),
        )
    found = services.chats.lookup("local", [f"sum:{doc}:0", f"sum:{doc}:7"])
    assert list(found) == [f"sum:{doc}:0"]
    record = found[f"sum:{doc}:0"]
    assert (record.document_id, record.file_name) == (doc, "px114_maintenance_log.txt")
    assert record.text == "A log of plant events." and record.line_start == 1
    assert services.chats.lookup("someone-else", [f"sum:{doc}:0"]) == {}


def test_the_app_graph_gets_expansion_and_the_budget(app) -> None:
    """Review finding 2: the app's context builder adds a chunk's neighbors from live
    storage (this owner and collection only) and keeps the budget (D-046, D-051)."""
    services, _ = app
    assert services.settings.neighbor_expansion and services.settings.context_budget
    cid, _ = build_index(services.ingestion, "local", ["halcyon7_user_manual.docx"])
    build_index(services.ingestion, "someone-else", ["halcyon7_user_manual.docx"])
    hits = [r for r, _ in services.retriever.search("local", cid, "E-47 inlet pressure", 5)]
    middle = next(r for r in hits if r.chunk_index > 0)
    built = services.context("local", cid, [middle])
    assert [c.chunk_index for c in built] == [middle.chunk_index - 1, middle.chunk_index,
                                              middle.chunk_index + 1][: len(built)]  # fmt: skip
    assert len(built) >= 2 and all(c.owner_id == "local" for c in built)
    assert all(c.collection_id == cid for c in built)


def test_the_graph_and_the_chat_service_share_one_clock(settings, tokenizer, monkeypatch) -> None:
    """The deadline is set by the chat service and read by the graph's routers and the call
    policy; two different clocks would make the limit meaningless (D-076)."""
    import app.wiring as wiring

    seen = []
    real = wiring.build_graph
    monkeypatch.setattr(wiring, "build_graph", lambda deps: (seen.append(deps), real(deps))[1])
    s = settings.model_copy(update={"max_llm_retries": 0, "llm_cache_enabled": False})
    keys = ApiKeys(env=lambda: None)
    llm = LLMClient(s, UsageStore(s.storage_dir / "llm.sqlite"), ChatOnlyBackend(), FakeClock(),
                    keys=keys)  # fmt: skip
    ingestion = make_service(s, tokenizer, llm, auto_summarize=False)

    def mine() -> float:
        return 0.0

    services = build_app_services(s, ingestion=ingestion, llm=llm, keys=keys, clock=mine)
    assert services.chats.clock is mine and seen[0].clock is mine
