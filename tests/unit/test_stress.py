"""The stress test's own code (D-083): grading, the request limit, stopping. 0 requests."""

from __future__ import annotations

import re
from types import SimpleNamespace

import pytest

from eval.stress.docs import STRESS_DOCS
from eval.stress.run import (
    grade,
    load_questions,
    mixed_order,
    read_rows,
    run_answers,
    stress_settings,
    worst_case,
)


def test_there_are_100_different_questions_with_valid_patterns() -> None:
    questions = load_questions()
    golden = {q.question for q in _golden()}
    assert len({q["id"] for q in questions}) == len({q["question"] for q in questions}) == 100
    assert not golden & {q["question"] for q in questions}  # new ones, not the benchmark's
    for q in questions:
        assert q["kind"] in ("answer", "refuse", "chat")
        for pattern in [*q["must"], *q["must_not"]]:
            re.compile(pattern)


def _golden():
    from app.config import get_settings
    from eval.schema import load_golden

    return load_golden(get_settings().golden_path)


def test_every_document_can_be_read_and_keeps_its_evidence(tmp_path) -> None:
    from app.ingestion.parse import parse_file
    from app.textnorm import normalize_for_match

    text = ""
    for name, build in STRESS_DOCS.items():
        path = tmp_path / name
        path.write_bytes(build())
        text += " ".join(b.text for b in parse_file(path, path.suffix[1:]).blocks) + " "
    text = normalize_for_match(text)
    for fact in ("Jürgen Müller", "Quiet hours are from 22:00", "cure for 36 hours", "4,750"):
        assert normalize_for_match(fact) in text


QUESTION = {"id": "x", "category": "c", "question": "q", "kind": "answer", "must": [r"\b22\b"],
            "must_not": ["186"], "history": []}  # fmt: skip


@pytest.mark.parametrize(
    ("kind", "answer", "answer_kind", "passed"),
    [
        ("answer", "22 trams", "verified", True),
        ("answer", "22 trams", "not_found", False),
        ("answer", "20 trams", "verified", False),
        ("answer", "22 of 186", "verified", False),
        ("refuse", "Nothing found.", "not_found", True),
        ("refuse", "The documents do not say.", "partial", True),
        ("refuse", "It is 22.", "verified", False),
        ("chat", "22 files", None, True),
        ("chat", "22 files", "verified", False),
    ],
)
def test_grading(kind, answer, answer_kind, passed) -> None:
    assert grade({**QUESTION, "kind": kind}, answer, answer_kind)[0] is passed


class Chats:
    """Each question costs `cost` requests; ids in `fail` raise."""

    def __init__(self, cost=5, fail=()) -> None:
        self.sent, self.cost, self.fail, self.asked = 0, cost, fail, []

    def start(self, owner, cid, question):
        return "conv"

    def ask(self, owner, conv, question):
        self.sent += self.cost
        self.asked.append(question)
        if question in self.fail:
            raise RuntimeError("503")
        return SimpleNamespace(answer="22", answer_kind="verified", confidence="high",
                               standalone_question=question, trace=[])  # fmt: skip


def ask_all(chats, out, n=10, **kwargs):
    questions = [{**QUESTION, "id": f"q{i}", "question": f"q{i}"} for i in range(n)]
    env = {"services": SimpleNamespace(chats=chats), "owner": "o", "collection": "c"}
    return run_answers(env, questions, out, sent=lambda: chats.sent, reserve=20, **kwargs)


def test_the_request_limit_is_never_passed_and_a_rerun_continues(tmp_path) -> None:
    out, chats = tmp_path / "a.jsonl", Chats(cost=20)
    assert ask_all(chats, out, max_requests=70).stopped == "request limit"
    assert chats.sent == 60  # a fourth question could have cost 20 more
    again = Chats(cost=1)
    assert ask_all(again, out, max_requests=100).answered == 7
    assert len(read_rows(out)) == 10 and not set(again.asked) & {"q0", "q1", "q2"}


def test_two_provider_errors_in_a_row_end_the_run(tmp_path) -> None:
    chats = Chats(fail=("q1", "q3", "q4"))
    report = ask_all(chats, tmp_path / "a.jsonl", max_requests=1000)
    assert report.stopped == "provider errors" and chats.asked[-1] == "q4"
    assert report.answered == 2


def test_the_first_questions_cover_every_category() -> None:
    questions = load_questions()
    categories = {q["category"] for q in questions}
    assert {q["category"] for q in mixed_order(questions)[: len(categories)]} == categories


def test_after_a_provider_error_the_run_waits_before_the_next_question(tmp_path) -> None:
    """Found in the first live run: without the wait (D-043) the client's own pause refused the
    next question, and that counted as a second provider error."""
    chats, waited = Chats(fail=("q1", "q3")), []
    ask_all(chats, tmp_path / "a.jsonl", n=5, max_requests=1000,
            wait=lambda: waited.append(chats.asked[-1]))  # fmt: skip
    assert waited == ["q1", "q3"]


def test_the_reserve_counts_every_retry() -> None:
    settings = stress_settings()
    assert settings.max_llm_retries == 2 and worst_case(settings) == 60
