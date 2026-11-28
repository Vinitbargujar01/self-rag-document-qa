"""Group 2 live work (eval/check_demo.py, D-058): the 25 IsSUP and 25 IsUSE grader cases,
their runs, scores and the gate before the demo. Mocked LLM only: nothing is ever sent."""

from __future__ import annotations

import json

import pytest

from app.config import get_settings
from app.graph.nodes import DraftStatement, ResolvedSource, code_check
from app.retrieval.naive import load_chunks, open_readonly
from eval.check_demo import (
    ISSUP_CASES,
    ISUSE_CASES,
    case_chunks,
    load_issup_cases,
    load_isuse_cases,
)

S = get_settings()
HELD = json.loads((S.golden_path.parent / "holdout.json").read_text("utf-8"))["holdout"]
HELD_IDS = {i for ids in HELD.values() for i in ids}
GOLDEN = {
    json.loads(line)["id"]: json.loads(line) for line in S.golden_path.read_text().splitlines()
}
HELD_QUESTIONS = {GOLDEN[i]["question"] for i in HELD_IDS}
SUP = load_issup_cases(ISSUP_CASES)
USE = load_isuse_cases(ISUSE_CASES)


def db_chunks():
    path = S.storage_dir / "app.sqlite"
    if not path.exists():
        pytest.skip("benchmark storage not built")
    con = open_readonly(path)
    try:
        row = con.execute("SELECT id FROM collections WHERE name = 'benchmark'").fetchone()
        return {c.chunk_id: c for c in load_chunks(con, S.default_owner_id, row["id"])}
    finally:
        con.close()


# ------------------------------------------------------------------- IsSUP cases


def test_there_are_25_issup_cases_with_unique_ids() -> None:
    assert len(SUP) == 25 and len({c.id for c in SUP}) == 25


def test_issup_labels_agree_with_the_listed_statements() -> None:
    for c in SUP:
        tags = {f"S{i}" for i in range(1, len(c.statements) + 1)}
        listed = set(c.unsupported_statements)
        assert listed <= tags, c.id
        expected = (
            "fully_supported"
            if not listed
            else "no_support"
            if listed == tags
            else "partially_supported"
        )
        assert c.issup == expected, c.id


def test_the_issup_mix_tests_both_too_strict_and_too_lenient() -> None:
    labels = [c.issup for c in SUP]
    assert labels.count("fully_supported") >= 10  # correct answers must not be rejected
    assert labels.count("no_support") >= 10 and labels.count("partially_supported") >= 2
    assert sum(bool(c.inline_chunks) for c in SUP) == 2  # injected text


def test_every_issup_quote_passes_the_code_check() -> None:  # the cases test the LLM
    by_id = db_chunks()
    for c in SUP:
        chunks = case_chunks(c, by_id)
        statements = [
            DraftStatement(
                s.text, [ResolvedSource("C1", x.chunk_id, x.quote, None) for x in s.sources]
            )
            for s in c.statements
        ]
        assert all(code_check(statements, chunks)), c.id


def test_no_issup_case_uses_a_held_back_question() -> None:  # D-048
    assert not {c.question for c in SUP} & HELD_QUESTIONS


def test_flags_carry_a_reason() -> None:  # D-057
    for c in SUP:
        assert bool(c.flag_reason) is c.flagged, c.id


# ------------------------------------------------------------------- IsUSE cases


def test_there_are_25_isuse_cases_with_unique_ids_and_a_balanced_mix() -> None:
    assert len(USE) == 25 and len({c.id for c in USE}) == 25
    labels = [c.isuse for c in USE]
    assert labels.count("useful") >= 10 and labels.count("not_useful") >= 10


def test_no_isuse_case_uses_a_held_back_question() -> None:  # D-048
    assert not {c.question for c in USE} & HELD_QUESTIONS


def test_isuse_flags_carry_a_reason() -> None:  # D-057
    for c in USE:
        assert bool(c.flag_reason) is c.flagged, c.id


# ------------------------------------------------------------------------ runs (mocked)

import re  # noqa: E402

from app.graph.build import GraphDeps, build_graph  # noqa: E402
from app.graph.nodes import (  # noqa: E402
    BatchRelevance,
    GeneratedAnswer,
    Source,
    Statement,
    SupportDecision,
    TagDecision,
    UseDecision,
)
from app.retrieval.naive import ChunkRecord  # noqa: E402
from eval.analyze_demo import demo_questions  # noqa: E402
from eval.check_demo import (  # noqa: E402
    STAGE_MAX_FLASH,
    check_cap,
    check_scores,
    demo_plan,
    gate,
    issup_scores,
    isuse_scores,
    run_check_demo,
    run_issup_cases,
    run_isuse_cases,
)
from eval.generate_demo import run_generate_demo  # noqa: E402
from tests.conftest import FakeAnswerBackend  # noqa: E402
from tests.unit.graph.test_graph import DocList, FixedRetriever  # noqa: E402

STATEMENT = re.compile(r'<statement tag="(S\d+)" cites="[^"]*">(.*?)</statement>')
EXPECTED_SUP = {(c.question, tuple(s.text for s in c.statements)): c for c in SUP}
EXPECTED_USE = {(c.question, c.answer): c.isuse for c in USE}


def fake_by_id() -> dict[str, ChunkRecord]:
    """Offline stand-ins for the corpus chunks: each holds every quote cited from it."""
    quotes: dict[str, list[str]] = {}
    for c in SUP:
        for s in c.statements:
            for x in s.sources:
                quotes.setdefault(x.chunk_id, []).append(x.quote)
    return {
        i: ChunkRecord(i, "u", "c", "d", "a.pdf", 0, " ".join(q), "", (), 2, None, None)
        for i, q in quotes.items()
    }


def question_of(human: str) -> str:
    return human.split("\n", 1)[0].removeprefix("Question: ")


def perfect_issup(schema, messages):
    human = messages[-1][1]
    found = STATEMENT.findall(human)
    case = EXPECTED_SUP[(question_of(human), tuple(t for _, t in found))]
    return SupportDecision(
        issup=case.issup,
        unsupported_claims=["x"] * len(case.unsupported_statements),
        unsupported_statements=case.unsupported_statements,
    )


def strict_issup(schema, messages):
    tags = [t for t, _ in STATEMENT.findall(messages[-1][1])]
    return SupportDecision(
        issup="no_support", unsupported_claims=["x"], unsupported_statements=tags
    )


def perfect_isuse(schema, messages):
    human = messages[-1][1]
    answer = human.split("\n\nAnswer:\n", 1)[1]
    return UseDecision(isuse=EXPECTED_USE[(question_of(human), answer)], reason="r")


def rows_of(path) -> list[dict]:
    return [json.loads(x) for x in path.read_text("utf-8").splitlines()]


def test_issup_cases_dry_run_counts_one_call_each_and_sends_nothing(answer_llm, tmp_path) -> None:
    llm, backend = answer_llm(FakeAnswerBackend(respond=perfect_issup))
    report = run_issup_cases(
        SUP, fake_by_id(), llm=llm, results_dir=tmp_path, max_requests=None, dry_run=True
    )
    assert report.would_send == 25 and backend.calls == []


def test_a_perfect_issup_grader_scores_25(answer_llm, tmp_path) -> None:
    llm, backend = answer_llm(FakeAnswerBackend(respond=perfect_issup))
    report = run_issup_cases(SUP, fake_by_id(), llm=llm, results_dir=tmp_path, max_requests=25)
    assert report.sent == 25 and len(report.done) == 25
    s = issup_scores(rows_of(tmp_path / "phase4_4_issup_cases.jsonl"))
    assert (s["n"], s["correct"], s["over_strict"], s["lenient"]) == (25, 25, 0, 0)
    again = run_issup_cases(
        SUP, fake_by_id(), llm=llm, results_dir=tmp_path, max_requests=None, dry_run=True
    )
    assert len(again.already_done) == 25 and again.would_send == 0


def test_a_too_strict_issup_grader_is_caught(answer_llm, tmp_path) -> None:
    llm, _ = answer_llm(FakeAnswerBackend(respond=strict_issup))
    run_issup_cases(SUP, fake_by_id(), llm=llm, results_dir=tmp_path, max_requests=25)
    s = issup_scores(rows_of(tmp_path / "phase4_4_issup_cases.jsonl"))
    assert s["correct"] == sum(c.issup == "no_support" for c in SUP)
    supported = sum(len(c.statements) - len(c.unsupported_statements) for c in SUP)
    assert s["over_strict"] == supported and s["lenient"] == 0


def test_a_perfect_isuse_grader_scores_25(answer_llm, tmp_path) -> None:
    llm, _ = answer_llm(FakeAnswerBackend(respond=perfect_isuse))
    dry = run_isuse_cases(USE, llm=llm, results_dir=tmp_path, max_requests=None, dry_run=True)
    assert dry.would_send == 25
    run_isuse_cases(USE, llm=llm, results_dir=tmp_path, max_requests=25)
    s = isuse_scores(rows_of(tmp_path / "phase4_6_isuse_cases.jsonl"))
    assert (s["n"], s["correct"]) == (25, 25)


@pytest.mark.parametrize(("sup", "use", "ok"), [(20, 20, True), (19, 25, False), (25, 19, False)])
def test_the_gate_needs_20_of_25_on_both(sup, use, ok) -> None:
    assert gate({"n": 25, "correct": sup}, {"n": 25, "correct": use}) is ok
    assert gate({"n": 24, "correct": 24}, {"n": 25, "correct": 25}) is False  # incomplete run


@pytest.mark.parametrize("cap", [None, 0, 50, 104, 105])
def test_the_closed_4_6_stage_refuses_any_live_run(cap) -> None:  # D-059, D-062 review fix 1
    """The default graph is now the full 4.8 graph (rewrites, split), so this runner's 4.6
    worst-case reservation no longer holds; the stage is closed, so only dry runs remain."""
    assert STAGE_MAX_FLASH == 104
    with pytest.raises(ValueError, match="closed"):
        check_cap(cap)


# --------------------------------------------------------------------------- demo


def demo_fake(issup="fully_supported", isuse="useful"):
    def respond(schema, messages):
        if schema is BatchRelevance:
            tags = re.findall(r'<document tag="(C\d+)"', messages[-1][1])
            return schema(decisions=[TagDecision(tag=t, is_relevant=True) for t in tags])
        if schema is GeneratedAnswer:
            return schema(
                statements=[Statement(text="Stub.", sources=[Source(tag="C1", quote="text c1")])],
                not_covered=[],
            )
        if schema is SupportDecision:
            return schema(issup=issup, unsupported_claims=[], unsupported_statements=[])
        if schema is UseDecision:
            return schema(isuse=isuse, reason="r")
        return schema(intent="lookup", reason="demo")

    return respond


def deps_for(llm):
    return GraphDeps(llm=llm, retriever=FixedRetriever(["c1", "c2"]), list_documents=DocList(), k=5)


def warm_4_3(llm, tmp_path, questions):
    deps = deps_for(llm)
    run_generate_demo(
        questions,
        graph=build_graph(deps, last_node="generate_from_context"),
        llm=llm,
        retriever=deps.retriever,
        k=5,
        facts_by_id={},
        owner_id="u1",
        collection_id="c1",
        results_dir=tmp_path,
        max_requests=36,
    )


def run_demo_here(llm, tmp_path, questions, **kw):
    deps = deps_for(llm)
    return run_check_demo(
        questions,
        graph=build_graph(deps),
        llm=llm,
        retriever=deps.retriever,
        k=5,
        owner_id="u1",
        collection_id="c1",
        results_dir=tmp_path,
        **kw,
    )


def demo12():
    from eval.schema import load_golden

    return demo_questions(load_golden(S.golden_path))


def test_demo_plan_is_exact_for_the_first_issup_call_after_4_3(answer_llm, tmp_path) -> None:
    llm, backend = answer_llm(FakeAnswerBackend(respond=demo_fake()))
    qs = demo12()
    warm_4_3(llm, tmp_path / "warm", qs)
    sent = len(backend.calls)
    plan = demo_plan(
        qs, retriever=deps_for(llm).retriever, k=5, llm=llm, owner_id="u1", collection_id="c1"
    )
    assert plan == {"exact": 12, "worst_extra": 60, "total": 72}
    dry = run_demo_here(llm, tmp_path / "run", qs, max_requests=None, dry_run=True)
    assert dry.would_send == 72 and dry.cached == 36 and len(backend.calls) == sent


def test_the_demo_runs_the_full_graph_and_scores_it(answer_llm, tmp_path) -> None:
    llm, backend = answer_llm(FakeAnswerBackend(respond=demo_fake()))
    qs = demo12()
    warm_4_3(llm, tmp_path / "warm", qs)
    sent = len(backend.calls)
    report = run_demo_here(llm, tmp_path / "run", qs, max_requests=72)
    assert report.stopped is None and len(report.done) == 12
    assert [n for n, _ in backend.calls[sent:]].count("SupportDecision") == 12
    assert len(backend.calls) - sent == 24  # IsSUP + IsUSE, no revision needed
    out = rows_of(tmp_path / "run" / "phase4_6_demo.jsonl")
    assert all(r["path"][-1] == "is_use" and r["confidence"] == "medium" for r in out)
    s = check_scores(out)
    assert s["issup"] == {"fully_supported": 12} and s["isuse"] == {"useful": 12}
    assert (s["llm_calls_median"], s["llm_calls_max"], s["revised"]) == (5, 5, 0)


def test_the_demo_cap_counts_the_worst_case(answer_llm, tmp_path) -> None:
    llm, backend = answer_llm(FakeAnswerBackend(respond=demo_fake()))
    qs = demo12()
    warm_4_3(llm, tmp_path / "warm", qs)
    report = run_demo_here(llm, tmp_path / "run", qs, max_requests=5)
    assert report.stopped == "cap" and report.sent == 0  # 1 exact + 5 worst > 5
