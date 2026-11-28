"""IsSUP premise fix live check, tested offline (D-063): 10 premise cases and the 25 old IsSUP
cases on issup-2, then T04 and T07 through the full graph with generate-2 + issup-2.
Mocked LLM only: nothing is ever sent."""

from __future__ import annotations

import json

import pytest

from app.graph.nodes import SupportDecision
from app.prompts import ISSUP_SYSTEM_V2
from eval.check_demo import case_chunks, load_issup_cases
from eval.issup_fix_demo import (
    PREMISE_CASES,
    STAGE_MAX_FLASH,
    adopt_issup_v2,
    check_cap,
    lenient_ids,
    run_issup_cases_v2,
    traps_accepted,
)
from tests.conftest import FakeAnswerBackend
from tests.unit.graph.test_generate import rec


def test_cap_is_75() -> None:
    assert STAGE_MAX_FLASH == 75
    check_cap(75)
    for bad in (None, 76, -1):
        with pytest.raises(ValueError):
            check_cap(bad)


def test_premise_case_file() -> None:
    cases = load_issup_cases(PREMISE_CASES)
    assert len(cases) == 10
    assert sum(c.issup == "fully_supported" for c in cases) == 6  # corrections to accept
    assert sum(c.issup == "no_support" for c in cases) == 4  # traps to reject


ROW = {"n_statements": 1, "expected_unsupported": [], "predicted_unsupported": [],
       "expected_issup": "fully_supported", "predicted_issup": "fully_supported"}  # fmt: skip


def test_lenient_ids_and_trap_accepts() -> None:
    rows = [
        {**ROW, "id": "A"},
        {**ROW, "id": "B", "expected_unsupported": ["S1"], "expected_issup": "no_support"},
        {**ROW, "id": "C", "expected_unsupported": ["S1"], "expected_issup": "no_support",
         "predicted_unsupported": ["S1"], "predicted_issup": "no_support"},
    ]  # fmt: skip
    assert lenient_ids(rows) == ["B"]
    assert traps_accepted(rows) == ["B"]


def test_adoption_rule_is_fixed_before_results() -> None:  # D-063
    ok = {"premise_correct": 9, "premise_n": 10, "traps_accepted": [], "old_correct": 24,
          "old_n": 25, "old_lenient": ["SUP16"], "t04_verified": True, "t07_verified": True,
          "t07_names_ceo": True}  # fmt: skip
    assert adopt_issup_v2(**ok)
    for key, bad in [("premise_correct", 8), ("traps_accepted", ["SUPP07"]),
                     ("old_correct", 23), ("old_lenient", ["SUP16", "SUP03"]),
                     ("t04_verified", False), ("t07_verified", False),
                     ("t07_names_ceo", False), ("old_n", 24)]:  # fmt: skip
        assert not adopt_issup_v2(**{**ok, key: bad}), key


def test_cases_run_on_issup_v2(answer_llm, tmp_path) -> None:
    cases = load_issup_cases(PREMISE_CASES)[:1]
    by_id = {c.chunk_id: rec(c.chunk_id, text=c.quote)
             for case in cases for s in case.statements for c in s.sources}  # fmt: skip
    assert case_chunks(cases[0], by_id)
    decision = SupportDecision(issup="fully_supported", unsupported_claims=[],
                               unsupported_statements=[])  # fmt: skip
    llm, backend = answer_llm(FakeAnswerBackend(respond=lambda s, m: decision))
    run_issup_cases_v2(cases, by_id, llm=llm, results_dir=tmp_path, max_requests=1,
                       out_name="x.jsonl")  # fmt: skip
    assert backend.calls[0][1][0][1] == ISSUP_SYSTEM_V2
    row = json.loads((tmp_path / "x.jsonl").read_text())
    assert row["predicted_issup"] == "fully_supported"
