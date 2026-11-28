"""Stage 4.2 D-022 judge test (eval/judge_check.py, D-052): judge-2 (told the question type)
and judge-1 on gemma-4-31b-it, over the stored baseline answers of the owner's 10 usable
hand-checked questions; agreement with the owner and the adoption rule. Mocked LLM only."""

from __future__ import annotations

import json

import pytest

from app.config import Settings
from app.llm import StructuredOutputError
from eval.holdout import HOLDOUT_PATH
from eval.judge import JudgeVerdict, judge2_messages, judge_messages
from eval.judge_check import (
    HANDCHECK_PATH,
    JUDGE_PARSE_LIMIT,
    agreement,
    d022_decision,
    load_owner_verdicts,
    run_judge_test,
)
from eval.schema import load_golden
from tests.conftest import FakeAnswerBackend

GOLDEN = {q.id: q for q in load_golden(Settings().golden_path)}
# The owner's confirmed verdicts (chat, 2026-11-27): phase-2.md hand-check, 10 usable ids.
OWNER = {
    "T04": ("correct", True),
    "T05": ("partial", True),
    "T06": ("correct", True),
    "T07": ("correct", True),
    "TB01": ("correct", None),
    "A13": ("incorrect", None),
    "AMB01": ("correct", None),
    "U06": ("correct", None),
    "O04": ("correct", None),
    "F03": ("incorrect", None),
}


def answers_file(tmp_path, ids=OWNER):
    path = tmp_path / "baseline_answers.jsonl"
    path.write_text(
        "".join(json.dumps({"id": i, "answer": f"stored answer {i}"}) + "\n" for i in ids)
    )
    return path


def verdict(v="correct", premise=None):
    return lambda schema, messages: JudgeVerdict(verdict=v, premise_rejected=premise, reason="s")


def judge(llm, tmp_path, version, **kw):
    owner = load_owner_verdicts()
    return run_judge_test(
        [GOLDEN[i] for i in owner],
        version=version,
        llm=llm,
        answers_path=answers_file(tmp_path),
        results_dir=tmp_path,
        **{"max_requests": 10, **kw},
    )


def rows(path) -> list[dict]:
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


# --------------------------------------------------------------------- the data


def test_owner_verdicts_are_the_confirmed_10_and_none_is_held_back() -> None:
    owner = load_owner_verdicts(HANDCHECK_PATH)
    assert {k: (v.verdict, v.premise_rejected) for k, v in owner.items()} == OWNER
    stored = json.loads(HOLDOUT_PATH.read_text("utf-8"))
    held = {i for ids in stored["holdout"].values() for i in ids}
    assert not held & set(owner) and {"T02", "C06"} <= held


# ------------------------------------------------------------------------ judge-2


def test_judge2_tells_the_judge_the_question_type_and_judge1_does_not() -> None:
    q = GOLDEN["T04"]
    two, one = judge2_messages(q, "an answer")[-1][1], judge_messages(q, "an answer")[-1][1]
    assert two.startswith("Question type: trap\n") and "Question type" not in one
    assert two.split("\n", 2)[2] == one  # otherwise the same inputs as judge-1


def test_judge2_judges_the_stored_answers_with_one_call_each(answer_llm, tmp_path) -> None:
    llm, backend = answer_llm(FakeAnswerBackend(respond=verdict()))
    report = judge(llm, tmp_path, "judge-2")
    assert report.sent == 10 and len(backend.calls) == 10
    assert "stored answer T04" in backend.calls[0][1][-1][1]
    assert "Question type:" in backend.calls[0][1][-1][1]
    out = rows(tmp_path / "phase4_2_judge2.jsonl")
    assert [r["id"] for r in out] == list(OWNER) and all(r["parsed"] for r in out)


@pytest.mark.parametrize("dry_run", [False, True])
def test_judge1_is_not_part_of_stage_4_2_and_sends_nothing(answer_llm, tmp_path, dry_run) -> None:
    # D-053 (owner option A): judge-1 on Gemma is removed from 4.2; only judge-2 can run.
    llm, backend = answer_llm(FakeAnswerBackend(respond=verdict()))
    with pytest.raises(ValueError, match="judge-1"):
        judge(llm, tmp_path, "judge-1", dry_run=dry_run, max_requests=None if dry_run else 10)
    assert backend.calls == [] and llm.requests_sent == 0
    assert not (tmp_path / "phase4_2_judge1.jsonl").exists()


def test_dry_run_counts_10_per_version_and_sends_nothing(answer_llm, tmp_path) -> None:
    llm, backend = answer_llm()
    report = judge(llm, tmp_path, "judge-2", max_requests=None, dry_run=True)
    assert report.would_send == 10 and backend.calls == []


def test_a_missing_stored_answer_is_refused(answer_llm, tmp_path) -> None:
    llm, _ = answer_llm()
    with pytest.raises(KeyError, match="F03"):
        run_judge_test(
            [GOLDEN[i] for i in OWNER],
            version="judge-2",
            llm=llm,
            answers_path=answers_file(tmp_path, list(OWNER)[:-1]),
            results_dir=tmp_path,
            max_requests=10,
        )


class ParseFailsAt(FakeAnswerBackend):
    def __init__(self, n: int) -> None:
        super().__init__(respond=verdict())
        self.n = n

    def invoke_structured(self, model, schema, messages, temperature):
        if len(self.calls) + 1 == self.n:
            self.calls.append((schema.__name__, messages))
            raise StructuredOutputError("structured output did not parse: none")
        return super().invoke_structured(model, schema, messages, temperature)


def test_the_first_parse_failure_is_a_row_and_stops_the_test(answer_llm, tmp_path) -> None:
    assert JUDGE_PARSE_LIMIT == 1  # owner decision 3 (D-052)
    llm, _ = answer_llm(ParseFailsAt(3))
    report = judge(llm, tmp_path, "judge-2")
    out = rows(tmp_path / "phase4_2_judge2.jsonl")
    assert [(r["id"], r["parsed"]) for r in out] == [("T04", True), ("T05", True), ("T06", False)]
    assert report.stopped == "parse_failures" and report.sent == 3


# ------------------------------------------------------------------- agreement


def row(i, v, premise=None, parsed=True):
    return {
        "id": i,
        "verdict": v,
        "premise_rejected": premise,
        "parsed": parsed,
        "type": GOLDEN[i].type,
    }


def test_agreement_counts_verdicts_and_lists_traps_left_empty() -> None:
    owner = load_owner_verdicts()
    judged = [
        row("T04", "correct", True),
        row("T05", "correct", None),
        row("O04", "partial"),
        row("F03", "incorrect"),
        row("U06", None, parsed=False),
    ]
    a = agreement(judged, owner)
    assert (a["n"], a["parsed"], a["agree"]) == (5, 4, 2)  # T04, F03
    assert a["disagree"] == ["T05", "O04", "U06"] and a["trap_premise_empty"] == ["T05"]


def scored(n, parsed, agree, empty=()):
    return {"n": n, "parsed": parsed, "agree": agree, "trap_premise_empty": list(empty)}


@pytest.mark.parametrize(
    ("j2", "adopt"),
    [
        (scored(10, 10, 8), True),  # parses 10/10, agrees on 8 (= judge-1 today)
        (scored(10, 10, 9), True),
        (scored(10, 9, 9), False),  # one parse failure
        (scored(10, 10, 7), False),  # agrees on fewer than 8
        (scored(10, 10, 9, ["T05"]), False),  # a trap's premise left empty
        (scored(3, 3, 3), False),  # stopped early: not 10 verdicts
    ],
)
def test_d022_adopts_gemma_only_by_the_approved_rule(j2, adopt) -> None:
    assert d022_decision(j2)["adopt_gemma_judge"] is adopt
