"""Stage 4.1 grader cases for analyze_query (rule 22 data; rule 6: no test-question words).
The held-back guard (tests/unit/test_holdout.py) also scans this file."""

from __future__ import annotations

import re
from collections import Counter

from app.config import Settings
from eval.analyze_demo import CASES_PATH, load_cases
from eval.schema import load_golden
from tests.unit.test_baseline_prompts import found_terms

CASES = load_cases(CASES_PATH)
GOLDEN = load_golden(Settings().golden_path)
STOP = frozenset(
    re.findall(
        r"\w+",
        "a an the of to in on for and or is are was were be do does did what which who whom how "
        "when where why can could should would i me my you your it its this that these those there "
        "any each from with by at as about into than then so if not no",
    )
)


def content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.casefold()) if w not in STOP}


def test_there_are_28_cases_in_tests_graders() -> None:
    assert CASES_PATH.parent.name == "graders" and CASES_PATH.suffix == ".jsonl"
    assert len(CASES) == 28 and len({c.id for c in CASES}) == 28


def test_three_borderline_cases_open_with_a_greeting_or_thanks() -> None:
    borderline = [c for c in CASES if c.note.startswith("borderline")]
    assert [c.id for c in borderline] == ["AQ26", "AQ27", "AQ28"]
    for c in borderline:
        assert c.expected_intent != "chat"
        assert re.match(r"(hi|hello|hey|thanks|thank you|good morning)\b", c.question.casefold())


def test_every_intent_has_at_least_5_cases() -> None:
    counts = Counter(c.expected_intent for c in CASES)
    assert set(counts) == {"chat", "lookup", "overview", "comparison"}
    assert min(counts.values()) >= 5


def test_cases_use_no_benchmark_names_or_codes() -> None:  # rule 6
    assert {c.id: found_terms(c.question) for c in CASES if found_terms(c.question)} == {}


def test_no_case_copies_or_paraphrases_a_golden_question() -> None:  # rule 6
    for c in CASES:
        mine = content_words(c.question)
        for g in GOLDEN:
            theirs = content_words(g.question)
            assert g.question.casefold() not in c.question.casefold(), (c.id, g.id)
            overlap = len(mine & theirs) / max(1, len(mine | theirs))
            assert overlap < 0.5, (c.id, g.id, sorted(mine & theirs))
