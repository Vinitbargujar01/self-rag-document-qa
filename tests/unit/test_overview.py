"""Stage 4.8: the overview path (rule 18, D-060). Overview questions use the stored document
summaries, picked in code by local embeddings (no LLM request). FakeEmbedder only."""

from __future__ import annotations

import json

from app.baseline import format_locator
from app.graph.nodes import DraftStatement, ResolvedSource, code_check, retrieve
from app.graph.state import initial_state
from app.ingestion.embed import FakeEmbedder
from app.retrieval.overview import (
    OverviewPaths,
    SummaryDoc,
    pick_summaries,
    service_summaries,
    summary_record,
)
from eval.schema import load_golden

PUMP = SummaryDoc("d1", "u1", "c1", "pump_manual.pdf", [
    (0, "The pump manual explains installation of the pump.", [{"page": 1}]),
    (1, "Pump maintenance needs a filter change every month.", [{"page": 3}]),
])  # fmt: skip
BUDGET = SummaryDoc("d2", "u1", "c1", "city_budget.txt", [
    (0, "The city budget lists spending on roads and schools.", [{"lines": [4, 9]}]),
    (1, "Taxes rose in the budget year.", [{"section": "Income > Taxes"}]),
])  # fmt: skip
EMB = FakeEmbedder()


def pick(question, docs=(PUMP, BUDGET), min_score=0.3, margin=0.05, per_doc=5):
    return pick_summaries(
        question, list(docs), EMB, min_score=min_score, margin=margin, per_doc=per_doc
    )


def test_document_mode_returns_that_documents_sentences() -> None:
    out = pick("Summarize the pump manual")
    assert out.mode == "document"
    assert [r.chunk_id for r in out.records] == ["sum:d1:0", "sum:d1:1"]
    assert "pump_manual.pdf" in out.reason


def test_collection_mode_returns_up_to_per_doc_sentences_each() -> None:
    out = pick("What is all of this about?", per_doc=1)
    assert out.mode == "collection"
    assert [r.chunk_id for r in out.records] == ["sum:d1:0", "sum:d2:0"]


def test_ambiguous_match_goes_to_search() -> None:
    out = pick("pump budget", margin=0.99)
    assert out.mode == "search" and out.records == [] and "ambiguous" in out.reason


def test_no_summaries_goes_to_search() -> None:
    out = pick("Summarize the pump manual", docs=())
    assert out.mode == "search" and "no document summaries" in out.reason


def test_summary_record_locators_follow_d019() -> None:
    assert format_locator(summary_record(PUMP, 1)) == "[pump_manual.pdf, p.3]"
    assert format_locator(summary_record(BUDGET, 0)) == "[city_budget.txt, lines 4–9]"
    rec = summary_record(BUDGET, 1)
    assert rec.section_path == ("Income", "Taxes") and rec.page is None
    assert rec.text == rec.embed_text == "Taxes rose in the budget year."
    assert (rec.owner_id, rec.collection_id, rec.document_id) == ("u1", "c1", "d2")


def test_the_code_check_accepts_a_quote_from_a_summary_record() -> None:  # rule 17
    rec = summary_record(PUMP, 1)
    good = DraftStatement(
        "Change the filter monthly.",
        [ResolvedSource("C1", rec.chunk_id, "a filter change every month", "x")],
    )
    bad = DraftStatement("Change it weekly.",
                         [ResolvedSource("C1", rec.chunk_id, "every week", "x")])  # fmt: skip
    assert code_check([good, bad], [rec])[0] is not None
    assert code_check([good, bad], [rec])[1] is None


# --------------------------------------------------------------- retrieve, overview


class NoSearch:
    def __init__(self) -> None:
        self.calls = 0

    def search(self, owner_id, collection_id, query, k, doc_ids=None):
        self.calls += 1
        return []


def paths(docs=(PUMP, BUDGET), seen=None):
    def load(owner_id, collection_id, doc_ids):
        if seen is not None:
            seen.append((owner_id, collection_id, doc_ids))
        return list(docs)

    return OverviewPaths(load, EMB, min_score=0.3, margin=0.05, per_doc=5)


def overview_state(question="Summarize the pump manual", **extra):
    s = initial_state(question, owner_id="u1", collection_id="c1", doc_ids=["d1"])
    return {**s, "intent": "overview", **extra}


def test_retrieve_uses_summaries_for_overview() -> None:
    seen, search = [], NoSearch()
    out = retrieve(overview_state(), retriever=search, k=5, overview=paths(seen=seen))
    assert search.calls == 0 and seen == [("u1", "c1", ["d1"])]
    assert [c.chunk_id for c in out["docs"]] == ["sum:d1:0", "sum:d1:1"]
    assert "document" in out["trace"][0]["reason"]


def test_pending_summary_falls_back_to_search() -> None:
    search = NoSearch()
    out = retrieve(overview_state(), retriever=search, k=5, overview=paths(docs=()))
    assert search.calls == 1 and out["docs"] == []
    assert "no document summaries" in out["trace"][0]["reason"]


def test_a_rewrite_pass_on_overview_runs_one_lookup_search() -> None:  # D-060
    search = NoSearch()
    out = retrieve(overview_state(rewrite_tries=1), retriever=search, k=5, overview=paths())
    assert search.calls == 1 and "rewrite pass" in out["trace"][0]["reason"]


# ---------------------------------------------------------------- the real loader


def test_overview_owner_isolation(service) -> None:  # rule 20
    from tests.conftest import build_index

    names = ["velmora_annual_report_2025.pdf", "lake_orvane_field_notes.md"]
    a_col, a_ids = build_index(service, "alice", names)
    b_col, _ = build_index(service, "bob", names)
    load = service_summaries(service)
    docs = load("alice", a_col, None)
    assert docs and {d.owner_id for d in docs} == {"alice"}
    assert {d.document_id for d in docs} <= set(a_ids.values())
    assert all(d.sentences for d in docs)
    assert load("bob", b_col, None) and {d.owner_id for d in load("bob", b_col, None)} == {"bob"}
    only = a_ids["lake_orvane_field_notes.md"]
    assert [d.document_id for d in load("alice", a_col, [only])] == [only]


def test_loader_skips_a_pending_summary(service) -> None:
    from tests.conftest import build_index

    a_col, a_ids = build_index(service, "alice", ["velmora_annual_report_2025.pdf"])
    with service.db.tx() as con:
        con.execute(
            "UPDATE documents SET summary_status = 'pending' WHERE id = ?",
            (a_ids["velmora_annual_report_2025.pdf"],),
        )
    assert service_summaries(service)("alice", a_col, None) == []


def test_probe_file_has_no_held_back_text() -> None:  # D-048
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    held = json.loads((root / "eval" / "holdout.json").read_text())["holdout"]
    held_ids = {i for ids in held.values() for i in ids}
    golden = {q.id: q.question.casefold() for q in load_golden(root / "eval" / "golden.jsonl")}
    probes = (root / "eval" / "overview_probes.jsonl").read_text().casefold()
    rows = [json.loads(line) for line in probes.splitlines() if line.strip()]
    assert len(rows) >= 10
    import re

    for i in held_ids:  # whole word, like test_holdout (OP12 is not P12)
        assert golden[i] not in probes and not re.search(rf"\b{i.casefold()}\b", probes)
    assert {r["mode"] for r in rows} == {"document", "collection", "search"}
