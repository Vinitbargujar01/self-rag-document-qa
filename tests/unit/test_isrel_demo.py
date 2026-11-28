"""Stage 4.2 runner (eval/isrel_demo.py): the 25 IsREL grader cases in both modes (the D-023
experiment), the 12-question demo, the scores, the D-023 adoption rule and the token plan.
Mocked LLM only: nothing is ever sent."""

from __future__ import annotations

import json
import re

import pytest

from app.config import Settings
from app.graph.build import GraphDeps, build_graph
from app.graph.nodes import BatchRelevance, ChunkRelevance, TagDecision
from app.llm import StructuredOutputError, estimate_tokens
from app.retrieval.naive import ChunkRecord
from eval.analyze_demo import demo_questions
from eval.isrel_demo import (
    CASES_PATH,
    PER_CHUNK_PARSE_LIMIT,
    STAGE_MAX_FLASH,
    STAGE_MAX_GEMMA,
    check_chunks,
    d023_decision,
    demo_scores,
    flat_pairs,
    group_cases,
    isrel_scores,
    load_cases,
    run_cases_batched,
    run_cases_per_chunk,
    run_demo,
    tpm_plan,
)
from eval.schema import Fact, load_golden
from tests.conftest import FakeAnswerBackend
from tests.unit.graph.test_graph import DocList, FixedRetriever

CASES = load_cases(CASES_PATH)
DEMO = demo_questions(load_golden(Settings().golden_path))


def chunk(cid: str, text: str) -> ChunkRecord:
    return ChunkRecord(cid, "u1", "c1", "d1", "a.pdf", 0, text, text, ("S",), 2, None, None)


CHUNKS = {c.chunk_id: chunk(c.chunk_id, f"text of {c.chunk_id}") for c in CASES}
# A chunk can be relevant to one group's question and not to another's (8cb4... is in G1 and
# G3), so the perfect fake grader looks the label up by (question, chunk id).
LABELS = {(c.question, c.chunk_id): c.is_relevant for c in CASES}


def passages(human: str) -> list[tuple[str, str]]:
    return re.findall(r'<document tag="(C\d+)"[^>]*>\ntext of (\w+)\n</document>', human)


def label(human: str, cid: str) -> bool:
    question = human.split("\n", 1)[0].removeprefix("Question: ")
    return LABELS[(question, cid)]


def perfect(schema, messages):
    human = messages[-1][1]
    if schema is BatchRelevance:
        return schema(
            decisions=[
                TagDecision(tag=t, is_relevant=label(human, cid)) for t, cid in passages(human)
            ]
        )
    if schema is ChunkRelevance:
        return schema(is_relevant=label(human, passages(human)[0][1]))
    return schema(intent="lookup", reason="demo")


def rows(path) -> list[dict]:
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


# ------------------------------------------------------------------------- the cases


def test_the_case_file_has_25_labelled_pairs_in_6_question_groups() -> None:
    assert [c.id for c in CASES] == [f"IR{n:02d}" for n in range(1, 26)]
    groups = group_cases(CASES)
    assert [len(g.cases) for g in groups] == [5, 4, 4, 4, 4, 4]
    assert all(len({c.question for c in g.cases}) == 1 for g in groups)
    labels = [c.is_relevant for c in CASES]
    assert labels.count(True) >= 8 and labels.count(False) >= 8
    assert any(not any(c.is_relevant for c in g.cases) for g in groups)  # a zero-relevant group
    assert all(re.fullmatch(r"[0-9a-f]{24}", c.chunk_id) for c in CASES)
    assert all(c.reason for c in CASES)


def test_a_case_whose_chunk_is_not_in_the_index_is_refused() -> None:
    with pytest.raises(KeyError, match="IR01"):
        check_chunks(CASES, {k: v for k, v in CHUNKS.items() if k != CASES[0].chunk_id})


# ------------------------------------------------------------------- batched (a)


def test_batched_cases_send_one_call_per_group(answer_llm, tmp_path) -> None:
    llm, backend = answer_llm(FakeAnswerBackend(respond=perfect))
    report = run_cases_batched(CASES, CHUNKS, llm=llm, results_dir=tmp_path, max_requests=6)
    assert report.sent == 6 and len(backend.calls) == 6 and report.stopped is None
    pairs = flat_pairs(rows(tmp_path / "phase4_2_isrel_batched.jsonl"))
    assert [p["case"] for p in pairs] == [c.id for c in CASES]
    assert isrel_scores(pairs)["accuracy"] == 1.0


def test_a_tag_left_out_of_a_batched_answer_is_relevant_and_a_parse_failure(
    answer_llm, tmp_path
) -> None:
    def drops_c2(schema, messages):
        out = perfect(schema, messages)
        out.decisions = [d for d in out.decisions if d.tag != "C2"]
        return out

    llm, _ = answer_llm(FakeAnswerBackend(respond=drops_c2))
    run_cases_batched(CASES, CHUNKS, llm=llm, results_dir=tmp_path, max_requests=6)
    by_case = {p["case"]: p for p in flat_pairs(rows(tmp_path / "phase4_2_isrel_batched.jsonl"))}
    second = [g.cases[1].id for g in group_cases(CASES)]  # each group's C2
    assert all(by_case[i]["predicted"] is True and not by_case[i]["parse_ok"] for i in second)
    assert isrel_scores(list(by_case.values()))["parsed"] == 25 - 6


def test_dry_runs_count_6_batched_and_25_per_chunk_requests(answer_llm, tmp_path) -> None:
    llm, backend = answer_llm(FakeAnswerBackend(respond=perfect))
    a = run_cases_batched(
        CASES, CHUNKS, llm=llm, results_dir=tmp_path, max_requests=None, dry_run=True
    )
    b = run_cases_per_chunk(
        CASES, CHUNKS, llm=llm, results_dir=tmp_path, max_requests=None, dry_run=True
    )
    assert (a.would_send, b.would_send) == (6, 25) and backend.calls == []


# ----------------------------------------------------------------- per chunk (b)


class ParseFails(FakeAnswerBackend):
    def __init__(self, calls) -> None:
        super().__init__(respond=perfect)
        self.bad = set(calls)

    def invoke_structured(self, model, schema, messages, temperature):
        if len(self.calls) + 1 in self.bad:
            self.calls.append((schema.__name__, messages))
            raise StructuredOutputError("structured output did not parse: none")
        return super().invoke_structured(model, schema, messages, temperature)


def test_per_chunk_records_parse_failures_and_stops_at_the_second(answer_llm, tmp_path) -> None:
    assert PER_CHUNK_PARSE_LIMIT == 2  # owner decision 3 (D-052)
    llm, _ = answer_llm(ParseFails({3, 7}))
    report = run_cases_per_chunk(CASES, CHUNKS, llm=llm, results_dir=tmp_path, max_requests=25)
    out = rows(tmp_path / "phase4_2_isrel_per_chunk.jsonl")
    assert [r["id"] for r in out] == [f"IR{n:02d}" for n in range(1, 8)]
    assert [r["id"] for r in out if not r["parse_ok"]] == ["IR03", "IR07"]
    assert report.stopped == "parse_failures" and report.sent == 7
    scores = isrel_scores(flat_pairs(out))
    assert (scores["n"], scores["parsed"], scores["correct"]) == (7, 5, 5)  # unparsed = wrong


# ------------------------------------------------------------------------- scores


def pair(case, label, predicted, parse_ok=True):
    return {"case": case, "label": label, "predicted": predicted, "parse_ok": parse_ok}


def test_isrel_scores_count_accuracy_recall_and_false_positives() -> None:
    pairs = [
        pair("a", True, True),
        pair("b", True, False),
        pair("c", False, True),
        pair("d", False, False),
        pair("e", True, None, parse_ok=False),
    ]
    s = isrel_scores(pairs)
    assert (s["n"], s["parsed"], s["correct"]) == (5, 4, 2)
    assert s["accuracy"] == pytest.approx(0.4) and s["parse_rate"] == pytest.approx(0.8)
    assert (s["relevant"], s["relevant_found"], s["false_positives"]) == (3, 1, 1)
    assert s["recall"] == pytest.approx(1 / 3) and s["wrong"] == ["b", "c", "e"]


def scores(n, parsed, correct, recall):
    return {"n": n, "parsed": parsed, "accuracy": correct / n, "recall": recall}


@pytest.mark.parametrize(
    ("b", "adopt"),
    [
        (scores(25, 24, 21, 0.75), True),  # parses 24/25, more accurate, same recall
        (scores(25, 23, 22, 0.875), False),  # parses only 23/25 (92% < 95%)
        (scores(25, 25, 20, 0.875), False),  # accuracy equal: must be strictly higher
        (scores(25, 25, 22, 0.625), False),  # recall lower
        (scores(7, 5, 5, 1.0), False),  # stopped early: not 25 results
    ],
)
def test_d023_adopts_per_chunk_gemma_only_by_the_approved_rule(b, adopt) -> None:
    a = scores(25, 25, 20, 0.75)
    assert d023_decision(a, b)["adopt_per_chunk_gemma"] is adopt


def test_tpm_plan_reports_the_peak_of_any_rpm_window_against_the_limit() -> None:
    big, small = [("human", "x" * 4000)], [("human", "x" * 400)]
    plan = tpm_plan([big, small, small, big], rpm=2, tpm=2000)
    e_big, e_small = estimate_tokens(big), estimate_tokens(small)
    assert plan["calls"] == 4 and plan["max_call_tokens"] == e_big
    assert plan["total_tokens"] == 2 * e_big + 2 * e_small
    assert plan["peak_window_tokens"] == e_big + e_small  # any 2 calls in a row
    assert plan["limit"] == 2000 and plan["limiter_waits"] is (e_big + e_small > 2000)


# --------------------------------------------------------------------------- demo


def demo(llm, tmp_path, facts=None, **kw):
    retriever = FixedRetriever(["c1", "c2", "c3", "c4", "c5"])
    deps = GraphDeps(llm=llm, retriever=retriever, list_documents=DocList(), k=5)
    return run_demo(
        DEMO,
        graph=build_graph(deps, last_node="is_relevant"),  # the 4.2 graph
        llm=llm,
        retriever=retriever,
        k=5,
        facts_by_id=facts or {},
        owner_id="u1",
        collection_id="c1",
        results_dir=tmp_path,
        **kw,
    )


def test_demo_dry_run_counts_analyze_and_isrel_calls_then_nothing_after(
    answer_llm, tmp_path
) -> None:
    llm, backend = answer_llm(FakeAnswerBackend(respond=perfect))
    first = demo(llm, tmp_path / "a", max_requests=None, dry_run=True)
    assert (first.cached, first.would_send) == (0, 24) and backend.calls == []
    live = demo(llm, tmp_path / "b", max_requests=24)
    assert live.sent == 24 and live.stopped is None
    again = demo(llm, tmp_path / "c", max_requests=None, dry_run=True)
    assert (again.cached, again.would_send) == (24, 0)


def test_demo_rows_report_relevance_evidence_and_calls(answer_llm, tmp_path) -> None:
    def c1_only(schema, messages):
        if schema is BatchRelevance:
            tags = re.findall(r'<document tag="(C\d+)"', messages[-1][1])
            return schema(decisions=[TagDecision(tag=t, is_relevant=t == "C1") for t in tags])
        return schema(intent="lookup", reason="demo")

    # every demo fact is placed on a.pdf p.2 (where the fixed chunks are)
    facts = {
        f: Fact(id=f, file="a.pdf", page=2, evidence="placed for the test")
        for q in DEMO
        for f in q.fact_ids
    }
    llm, _ = answer_llm(FakeAnswerBackend(respond=c1_only))
    demo(llm, tmp_path, facts=facts, max_requests=24)
    out = rows(tmp_path / "phase4_2_demo.jsonl")
    assert len(out) == 12 and all(r["relevant_ids"] == ["c1"] for r in out)
    assert all(r["llm_calls"] == 2 and r["path"][-1] == "is_relevant" for r in out)
    s = demo_scores(out)
    assert (s["llm_calls_median"], s["llm_calls_max"], s["zero_relevant"]) == (2, 2, 0)
    with_facts = sum(bool(q.fact_ids) for q in DEMO)
    assert s["evidence_retrieved"] == s["evidence_kept"] == with_facts == 10


@pytest.mark.parametrize(
    ("flash", "gemma", "ok"),
    [
        (30, 45, True),
        (18, 45, True),
        (31, 45, False),
        (30, 46, False),
        (None, 45, False),
    ],
)
def test_live_caps_above_the_approved_stage_maximum_are_refused(flash, gemma, ok) -> None:
    from eval.isrel_demo import check_caps

    if ok:
        check_caps(flash, gemma)
    else:
        with pytest.raises(ValueError):
            check_caps(flash, gemma)
    assert (STAGE_MAX_FLASH, STAGE_MAX_GEMMA) == (30, 45)  # D-052 (owner correction)


# ---------------------------------------- tag problems are flags; the run goes on (D-052)


def test_a_case_run_flags_a_never_shown_and_a_twice_decided_tag_and_goes_on(
    answer_llm, tmp_path
) -> None:
    g1 = group_cases(CASES)[0]

    def g1_problems(schema, messages):
        out = perfect(schema, messages)
        if messages[-1][1].startswith(f"Question: {g1.question}\n"):
            # C9 was never shown; C3 (IR03, labelled not relevant) is decided twice
            out.decisions += [TagDecision(tag="C9", is_relevant=True),
                              TagDecision(tag="C3", is_relevant=True)]  # fmt: skip
        return out

    llm, _ = answer_llm(FakeAnswerBackend(respond=g1_problems))
    report = run_cases_batched(CASES, CHUNKS, llm=llm, results_dir=tmp_path, max_requests=6)
    assert report.stopped is None and report.sent == 6 and report.failed == []
    out = {r["id"]: r for r in rows(tmp_path / "phase4_2_isrel_batched.jsonl")}
    assert list(out) == ["G1", "G2", "G3", "G4", "G5", "G6"]  # every group ran
    first = out["G1"]
    assert (first["unknown"], first["duplicate"], first["missing"]) == (["C9"], ["IR03"], [])
    assert first["parse_ok"] is False
    by_case = {p["case"]: p for p in first["pairs"]}
    assert by_case["IR03"]["predicted"] is True  # one of its two decisions says relevant
    assert by_case["IR03"]["parse_ok"] is False
    assert all(by_case[i]["parse_ok"] for i in ("IR01", "IR02", "IR04", "IR05"))
    assert all(r["parse_ok"] for gid, r in out.items() if gid != "G1")


def test_a_demo_run_flags_each_tag_problem_in_the_trace_and_goes_on(answer_llm, tmp_path) -> None:
    left_out, never_shown, twice = DEMO[0].question, DEMO[1].question, DEMO[2].question

    def problems(schema, messages):
        if schema is not BatchRelevance:
            return schema(intent="lookup", reason="demo")
        human = messages[-1][1]
        tags = re.findall(r'<document tag="(C\d+)"', human)
        decisions = [TagDecision(tag=t, is_relevant=False) for t in tags]
        if human.startswith(f"Question: {left_out}\n"):
            decisions = [d for d in decisions if d.tag != "C2"]
        elif human.startswith(f"Question: {never_shown}\n"):
            decisions.append(TagDecision(tag="C9", is_relevant=True))
        elif human.startswith(f"Question: {twice}\n"):
            decisions.append(TagDecision(tag="C1", is_relevant=True))
        return schema(decisions=decisions)

    llm, _ = answer_llm(FakeAnswerBackend(respond=problems))
    report = demo(llm, tmp_path, max_requests=24)
    assert report.stopped is None and report.sent == 24 and report.failed == []
    out = {r["id"]: r for r in rows(tmp_path / "phase4_2_demo.jsonl")}
    assert list(out) == [q.id for q in DEMO]  # all 12 questions ran

    def reason(qid: str) -> str:
        return next(e["reason"] for e in out[qid]["trace"] if e["node"] == "is_relevant")

    a, b, c = DEMO[0].id, DEMO[1].id, DEMO[2].id
    assert reason(a) == "batched, one call; missing C2 (counted relevant); parse failure"
    assert reason(b) == "batched, one call; unknown ['C9'], duplicate []; parse failure"
    assert reason(c) == "batched, one call; unknown [], duplicate ['C1']; parse failure"
    assert out[a]["relevant_ids"] == ["c2"]  # left out: counted relevant
    assert out[b]["relevant_ids"] == []  # a never-shown tag changes no chunk
    assert out[c]["relevant_ids"] == ["c1"]  # decided twice: relevant if either says so
    assert [out[q]["isrel_parse_ok"] for q in (a, b, c)] == [False, False, False]
    others = [q.id for q in DEMO[3:]]
    assert all(out[q]["isrel_parse_ok"] and reason(q) == "batched, one call" for q in others)
    assert demo_scores(list(out.values()))["isrel_parse_failures"] == [a, b, c]


# ------------------------------------------- premise cases for IsREL v2 (4.7, D-060)


def test_premise_cases_are_one_new_group_with_real_chunks() -> None:
    from eval.isrel_demo import ROOT

    premise = load_cases(ROOT / "tests" / "graders" / "is_relevant_premise.jsonl")
    assert [c.id for c in premise] == ["IR26", "IR27", "IR28"]
    groups = group_cases(premise)
    assert len(groups) == 1 and groups[0].id not in {g.id for g in group_cases(CASES)}
    assert [c.is_relevant for c in premise] == [True, True, False]
    assert len(group_cases(CASES)) + len(groups) == 7  # IsREL requests in the group-3 run
