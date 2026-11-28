"""Stage 4.8: the comparison path (rule 18, D-060). split_comparison turns a comparison
question into one sub-question per target; retrieve searches each separately and merges.
Mocked LLM and fixed retrievers only: nothing is ever sent."""

from __future__ import annotations

import json
from pathlib import Path

from app.graph.nodes import ComparisonSplit, Target, retrieve, split_comparison, split_messages
from app.graph.state import initial_state
from app.retrieval.naive import ChunkRecord
from tests.conftest import FakeAnswerBackend

QUESTION = "How do plan A and plan B differ in price?"


def rec(cid: str) -> ChunkRecord:
    return ChunkRecord(cid, "u1", "c1", "d1", "a.pdf", 0, f"text {cid}", cid, ("S",), 2, None, None)


def answer(*targets: tuple[str, str]):
    out = ComparisonSplit(targets=[Target(name=n, sub_question=q) for n, q in targets])
    return lambda schema, messages: out


def state_with(**extra):
    base = initial_state(QUESTION, owner_id="u1", collection_id="c1", doc_ids=["d1", "d2"])
    return {**base, "intent": "comparison", "llm_calls": 1, **extra}


def run_split(answer_llm, respond, max_targets=4, **extra):
    llm, backend = answer_llm(FakeAnswerBackend(respond=respond))
    return split_comparison(state_with(**extra), llm=llm, max_targets=max_targets), backend


def test_two_targets_become_two_sub_questions(answer_llm) -> None:
    out, _ = run_split(answer_llm, answer(("plan A", "What is the price of plan A?"),
                                          ("plan B", "What is the price of plan B?")))  # fmt: skip
    assert out["comparison_targets"] == ["plan A", "plan B"]
    assert out["sub_questions"] == ["What is the price of plan A?", "What is the price of plan B?"]
    assert out["llm_calls"] == 2 and out["trace"][0]["node"] == "split_comparison"


def test_split_bounds_and_dedup(answer_llm) -> None:
    one, _ = run_split(answer_llm, answer(("plan A", "Price of plan A?")), question="q one?")
    assert one["sub_questions"] == [] and "fewer than 2" in one["trace"][0]["reason"]
    six = [(f"T{i}", f"Question about T{i}?") for i in range(1, 7)]
    many, _ = run_split(answer_llm, answer(*six), question="q six?")  # distinct: no cache hit
    assert many["comparison_targets"] == ["T1", "T2", "T3", "T4"]
    dup, _ = run_split(
        answer_llm, answer(("Plan A", "q1?"), (" plan a ", "q2?"), ("B", "q3?")), question="q dup?"
    )
    assert dup["comparison_targets"] == ["Plan A", "B"] and dup["sub_questions"] == ["q1?", "q3?"]


def test_split_sees_only_the_question(answer_llm) -> None:
    _, backend = run_split(answer_llm, answer(("a", "qa?"), ("b", "qb?")),
                           retrieval_query="REWRITTEN", answer="MARKER")  # fmt: skip
    sent = "\n".join(text for _, text in backend.calls[0][1])
    assert QUESTION in sent and "REWRITTEN" not in sent and "MARKER" not in sent
    assert split_messages(QUESTION)[0][0] == "system"


class ByQuery:
    def __init__(self, table: dict[str, list[str]]) -> None:
        self.table = table
        self.calls: list[tuple[str, int, list[str] | None]] = []

    def search(self, owner_id, collection_id, query, k, doc_ids=None):
        self.calls.append((query, k, doc_ids))
        return [(rec(i), 1.0) for i in self.table.get(query, [])[:k]]


def test_merge_keeps_each_targets_chunks_in_order_without_duplicates() -> None:
    search = ByQuery({"qa?": ["a1", "x", "a2"], "qb?": ["b1", "x", "b2"]})
    state = state_with(comparison_targets=["A", "B"], sub_questions=["qa?", "qb?"])
    out = retrieve(state, retriever=search, k=5, comparison_k=3)
    assert [c.chunk_id for c in out["docs"]] == ["a1", "x", "a2", "b1", "b2"]
    assert [(q, k) for q, k, _ in search.calls] == [("qa?", 3), ("qb?", 3)]
    assert all(d == ["d1", "d2"] for _, _, d in search.calls)  # doc_ids reach every sub-search
    reason = out["trace"][0]["reason"]
    assert "A: 3" in reason and "B: 3" in reason


def test_fewer_than_two_targets_runs_one_lookup_search() -> None:
    search = ByQuery({QUESTION: ["c1"]})
    out = retrieve(state_with(sub_questions=[]), retriever=search, k=5, comparison_k=3)
    assert [q for q, _, _ in search.calls] == [QUESTION] and len(out["docs"]) == 1
    assert "fewer than 2" in out["trace"][0]["reason"]


def test_a_rewrite_pass_on_a_comparison_runs_one_lookup_search() -> None:  # D-060
    search = ByQuery({"new query": ["c1"]})
    state = state_with(sub_questions=["qa?", "qb?"], rewrite_tries=1, retrieval_query="new query")
    retrieve(state, retriever=search, k=5, comparison_k=3)
    assert [q for q, _, _ in search.calls] == ["new query"]


def test_the_20_split_cases_load() -> None:
    path = Path(__file__).resolve().parents[2] / "graders" / "split_comparison.jsonl"
    rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    assert len(rows) == 20 and len({r["id"] for r in rows}) == 20
    assert all(2 <= len(r["targets"]) <= 4 for r in rows)
    assert any(len(r["targets"]) == 3 for r in rows)
    assert any(r.get("asked_targets", len(r["targets"])) > 4 for r in rows)  # the cap
