"""Phase 4 follow-up live checks, tested offline (D-062): generate-2 premise and regression
cases, the revision loop live, fresh rewrite cases, and T04/T07 through the full graph.
Mocked LLM only: nothing is ever sent."""

from __future__ import annotations

import json

import pytest

from app.graph.nodes import GeneratedAnswer, Source, Statement, SupportDecision
from eval.followup_demo import (
    STAGE_MAX_FLASH,
    adopt_generate_v2,
    check_cap,
    gen_ok,
    load_gen_cases,
    load_revise_cases,
    revise_ok,
    run_gen_cases,
    run_revise_cases,
)
from eval.group3_demo import load_rewrite_cases
from tests.conftest import FakeAnswerBackend
from tests.unit.graph.test_generate import rec


def test_cap_is_60() -> None:
    assert STAGE_MAX_FLASH == 60
    check_cap(60)
    for bad in (None, 61, -1):
        with pytest.raises(ValueError):
            check_cap(bad)


def test_case_files() -> None:
    gen = load_gen_cases()
    assert len(gen) == 8 and sum(c.kind == "premise" for c in gen) == 6
    assert len(load_revise_cases()) == 3
    fresh = load_rewrite_cases(
        __import__("eval.followup_demo", fromlist=["FRESH_REWRITE_CASES"]).FRESH_REWRITE_CASES
    )
    old = {c.question for c in load_rewrite_cases()}
    assert len(fresh) == 10 and not {c.question for c in fresh} & old  # really fresh


def test_gen_ok_needs_a_cited_statement_with_the_expected_phrase() -> None:
    passing = ["The warranty is 3 years from purchase."]
    assert gen_ok(passing, ["3 years", "5 years"])
    assert not gen_ok(passing, ["2 years"])
    assert not gen_ok([], ["3 years"])  # nothing passed the code check


def test_revise_ok() -> None:
    good = {"revise_tries": 1, "answer": "Replace it every 90 days. [a.pdf, p.2]",
            "keep": "90 days", "forbidden": "30 minutes"}  # fmt: skip
    assert revise_ok(good)
    assert not revise_ok({**good, "revise_tries": 0})
    assert not revise_ok({**good, "answer": "Every 90 days; the cycle runs 30 minutes."})
    assert not revise_ok({**good, "answer": None})


def test_adoption_rule_is_fixed_before_results() -> None:  # D-062
    assert adopt_generate_v2(premise_correct=5, premise_n=6, regular_correct=2, regular_n=2,
                             t04_verified=True)  # fmt: skip
    assert not adopt_generate_v2(premise_correct=4, premise_n=6, regular_correct=2,
                                 regular_n=2, t04_verified=True)  # fmt: skip
    assert not adopt_generate_v2(premise_correct=6, premise_n=6, regular_correct=1,
                                 regular_n=2, t04_verified=True)  # fmt: skip
    assert not adopt_generate_v2(premise_correct=6, premise_n=6, regular_correct=2,
                                 regular_n=2, t04_verified=False)  # fmt: skip


def chunks_for(cases):
    return {cid: rec(cid, text=f"The warranty is 3 years from purchase. {cid}")
            for c in cases for cid in c.chunk_ids}  # fmt: skip


def test_gen_cases_run_generate_v2_and_score_in_code(answer_llm, tmp_path) -> None:
    from app.prompts import GENERATE_SYSTEM_V2

    cases = load_gen_cases()[:1]
    out = GeneratedAnswer(statements=[Statement(
        text="The warranty is 3 years.", sources=[Source(tag="C1", quote="3 years from purchase")]
    )], not_covered=[])  # fmt: skip
    llm, backend = answer_llm(FakeAnswerBackend(respond=lambda s, m: out))
    dry = run_gen_cases(cases, chunks_for(cases), llm=llm, results_dir=tmp_path,
                        max_requests=None, dry_run=True)  # fmt: skip
    assert dry.would_send == 1 and backend.calls == []
    run_gen_cases(cases, chunks_for(cases), llm=llm, results_dir=tmp_path, max_requests=1)
    assert backend.calls[0][1][0][1] == GENERATE_SYSTEM_V2
    row = json.loads((tmp_path / "followup_gen_cases.jsonl").read_text())
    assert row["passing"] == ["The warranty is 3 years."]


def test_revise_cases_loop_is_sup_and_revise(answer_llm, tmp_path) -> None:
    cases = load_revise_cases()[:1]
    case = cases[0]
    quotes = [x for st in case.statements for x in st.sources]
    by_id = {
        cid: rec(cid, text=" ".join(x.quote for x in quotes if x.chunk_id == cid))
        for cid in case.chunk_ids
    }
    verdicts = [("partially_supported", ["S2"]), ("fully_supported", [])]

    def respond(schema, messages):
        if schema is SupportDecision:
            v, tags = verdicts.pop(0)
            return SupportDecision(issup=v, unsupported_claims=["x"] if tags else [],
                                   unsupported_statements=tags)  # fmt: skip
        s = case.statements[0]
        return GeneratedAnswer(statements=[Statement(text=s.text, sources=[
            Source(tag="C1", quote=s.sources[0].quote)])], not_covered=[])  # fmt: skip

    llm, backend = answer_llm(FakeAnswerBackend(respond=respond))
    dry = run_revise_cases(cases, by_id, llm=llm, results_dir=tmp_path, max_requests=None,
                           dry_run=True)  # fmt: skip
    assert dry.would_send == 5  # 1 known IsSUP + worst 2 x (revise + IsSUP)
    run_revise_cases(cases, by_id, llm=llm, results_dir=tmp_path, max_requests=5)
    row = json.loads((tmp_path / "followup_revise_cases.jsonl").read_text())
    assert row["revise_tries"] == 1 and row["issup"] == "fully_supported" and row["correct"]
    assert [n for n, _ in backend.calls] == ["SupportDecision", "GeneratedAnswer",
                                             "SupportDecision"]  # fmt: skip
