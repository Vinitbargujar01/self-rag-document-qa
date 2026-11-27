"""Stage 4.3 runner (eval/generate_demo.py): the 12-question demo through the 4.3 graph, its
dry run (which reads cached analyze and IsREL answers to know each generation prompt), the
cap and the scores. Mocked LLM only: nothing is ever sent."""

from __future__ import annotations

import json
import re

import pytest

from app.config import Settings
from app.graph.build import GraphDeps, build_graph
from app.graph.nodes import BatchRelevance, GeneratedAnswer, Source, Statement, TagDecision
from eval.analyze_demo import demo_questions
from eval.generate_demo import (
    DEMO_FILE,
    STAGE_MAX_FLASH,
    check_cap,
    generate_scores,
    run_generate_demo,
)
from eval.schema import Fact, load_golden
from tests.conftest import FakeAnswerBackend
from tests.unit.graph.test_graph import DocList, FixedRetriever

DEMO = demo_questions(load_golden(Settings().golden_path))
NONE_RELEVANT = DEMO[0].question  # the fake IsREL grader keeps nothing for this question


def fake(quote: str = "text c1", tag: str = "C1"):
    def respond(schema, messages):
        human = messages[-1][1]
        if schema is BatchRelevance:
            keep = NONE_RELEVANT not in human
            tags = re.findall(r'<document tag="(C\d+)"', human)
            return schema(decisions=[TagDecision(tag=t, is_relevant=keep) for t in tags])
        if schema is GeneratedAnswer:
            return schema(
                statements=[Statement(text="Stub.", sources=[Source(tag=tag, quote=quote)])],
                not_covered=[],
            )
        return schema(intent="lookup", reason="demo")

    return respond


def demo(llm, tmp_path, facts=None, graph_stage="generate_from_context", **kw):
    retriever = FixedRetriever(["c1", "c2", "c3", "c4", "c5"])
    deps = GraphDeps(llm=llm, retriever=retriever, list_documents=DocList(), k=5)
    return run_generate_demo(
        DEMO,
        graph=build_graph(deps, last_node=graph_stage),
        llm=llm,
        retriever=retriever,
        k=5,
        facts_by_id=facts or {},
        owner_id="u1",
        collection_id="c1",
        results_dir=tmp_path,
        **kw,
    )


def rows(path) -> list[dict]:
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


def warm_4_2_cache(llm, tmp_path) -> None:
    """Runs the 4.2 graph once, as the real 4.2 demo did: analyze and IsREL get cached."""
    from eval.isrel_demo import run_demo

    retriever = FixedRetriever(["c1", "c2", "c3", "c4", "c5"])
    deps = GraphDeps(llm=llm, retriever=retriever, list_documents=DocList(), k=5)
    run_demo(DEMO, graph=build_graph(deps, last_node="is_relevant"), llm=llm,
             retriever=retriever, k=5, facts_by_id={}, owner_id="u1", collection_id="c1",
             results_dir=tmp_path, max_requests=24)  # fmt: skip


def test_cold_dry_run_counts_three_calls_per_question_and_sends_nothing(
    answer_llm, tmp_path
) -> None:
    llm, backend = answer_llm(FakeAnswerBackend(respond=fake()))
    plan = demo(llm, tmp_path, max_requests=None, dry_run=True)
    assert (plan.cached, plan.would_send) == (0, 36) and backend.calls == []


def test_after_4_2_the_dry_run_reads_the_cache_and_skips_zero_relevant(
    answer_llm, tmp_path
) -> None:
    llm, backend = answer_llm(FakeAnswerBackend(respond=fake()))
    warm_4_2_cache(llm, tmp_path / "warm")
    sent_before = len(backend.calls)
    plan = demo(llm, tmp_path / "plan", max_requests=None, dry_run=True)
    # 12 analyze + 12 IsREL cached, and one generate call for each question that kept a chunk
    assert (plan.cached, plan.would_send) == (24, 11)
    assert len(backend.calls) == sent_before  # the dry run sent nothing


def test_live_run_sends_exactly_what_the_dry_run_said(answer_llm, tmp_path) -> None:
    llm, backend = answer_llm(FakeAnswerBackend(respond=fake()))
    warm_4_2_cache(llm, tmp_path / "warm")
    sent_before = len(backend.calls)
    live = demo(llm, tmp_path / "run", max_requests=11)
    assert live.sent == 11 and live.stopped is None and len(live.done) == 12
    assert [n for n, _ in backend.calls[sent_before:]] == ["GeneratedAnswer"] * 11
    again = demo(llm, tmp_path / "run", max_requests=None, dry_run=True)
    assert len(again.already_done) == 12 and again.would_send == 0


def test_the_cap_stops_the_run_before_it_is_exceeded(answer_llm, tmp_path) -> None:
    llm, _ = answer_llm(FakeAnswerBackend(respond=fake()))
    warm_4_2_cache(llm, tmp_path / "warm")
    live = demo(llm, tmp_path / "run", max_requests=3)
    assert live.sent == 3 and live.stopped == "cap"


def test_rows_score_sources_facts_and_calls(answer_llm, tmp_path) -> None:
    facts = {f: Fact(id=f, file="a.pdf", page=2, evidence="placed for the test")
             for q in DEMO for f in q.fact_ids}  # fmt: skip
    llm, _ = answer_llm(FakeAnswerBackend(respond=fake()))
    demo(llm, tmp_path, facts=facts, max_requests=36)
    out = rows(tmp_path / DEMO_FILE)
    assert len(out) == 12
    skipped = next(r for r in out if r["question"] == NONE_RELEVANT)
    assert not skipped["generated"] and skipped["n_statements"] == 0 and skipped["llm_calls"] == 2
    made = [r for r in out if r["generated"]]
    assert all(r["llm_calls"] == 3 and r["path"][-1] == "generate_from_context" for r in made)
    assert all((r["n_sources"], r["n_sources_valid"]) == (1, 1) for r in made)
    assert all(r["statements"][0]["sources"][0]["chunk_id"] == "c1" for r in made)
    s = generate_scores(out)
    assert (s["llm_calls_median"], s["llm_calls_max"]) == (3, 3)
    assert s["generated"] == 11 and s["skipped_no_relevant"] == [skipped["id"]]
    assert s["source_validity"] == 1.0 and s["statements_without_valid_source"] == 0
    with_facts = sum(bool(r["fact_chunk_ids"]) for r in made)
    assert s["fact_cited"] == with_facts and s["fact_not_cited"] == []


def test_a_quote_not_in_its_chunk_and_an_unknown_tag_are_invalid(answer_llm, tmp_path) -> None:
    llm, _ = answer_llm(FakeAnswerBackend(respond=fake(quote="words that are not there")))
    demo(llm, tmp_path / "a", max_requests=36)
    s = generate_scores(rows(tmp_path / "a" / DEMO_FILE))
    assert s["source_validity"] == 0.0 and s["statements_without_valid_source"] == 11

    # the store is shared: without the cache, the first fake's cached answers can't return
    llm, _ = answer_llm(FakeAnswerBackend(respond=fake(tag="C9")), llm_cache_enabled=False)
    demo(llm, tmp_path / "b", max_requests=36)
    s = generate_scores(rows(tmp_path / "b" / DEMO_FILE))
    assert s["unknown_tags"] == 11 and s["source_validity"] == 0.0


def test_unanswerable_questions_report_their_statement_count(answer_llm, tmp_path) -> None:
    llm, _ = answer_llm(FakeAnswerBackend(respond=fake()))
    demo(llm, tmp_path, max_requests=36)
    s = generate_scores(rows(tmp_path / DEMO_FILE))
    unanswerable = {q.id for q in DEMO if q.type == "unanswerable"}
    assert set(s["statements_on_unanswerable"]) == unanswerable


@pytest.mark.parametrize(("cap", "ok"), [(None, False), (-1, False), (0, True), (12, True),
                                         (13, False)])  # fmt: skip
def test_check_cap_allows_only_the_stage_maximum(cap, ok) -> None:
    assert STAGE_MAX_FLASH == 12
    if ok:
        check_cap(cap)
    else:
        with pytest.raises(ValueError):
            check_cap(cap)
