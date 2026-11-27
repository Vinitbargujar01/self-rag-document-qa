"""Phase 2 prompts: rule 8 (generation rules, template test), rule 14 (no domain words),
rule 6 (judge prompt has no test words), rule 19 (document text is data)."""

from __future__ import annotations

import re
from string import Formatter

import pytest

from app import prompts
from app.config import get_settings
from app.prompts import (
    BASELINE_GEN_SYSTEM,
    BASELINE_GEN_USER,
    BASELINE_GEN_VERSION,
    DATA_NOT_INSTRUCTIONS,
    JUDGE_SYSTEM,
    JUDGE_USER,
    JUDGE_VERSION,
)
from eval.schema import load_facts, load_golden

S = get_settings()
PHASE2_PROMPTS = ("BASELINE_GEN_SYSTEM", "BASELINE_GEN_USER", "JUDGE_SYSTEM", "JUDGE_USER")
WORD = re.compile(r"[\w][\w-]*")


def domain_terms() -> set[str]:
    """Names and codes from the benchmark: mid-sentence capitalized words (proper nouns) and
    tokens that mix letters and digits (E-47, PX-114, T1)."""
    texts = [f.evidence for f in load_facts(S.corpus_dir / "facts.json")]
    texts += [f"{q.question} {q.expected_answer}" for q in load_golden(S.golden_path)]
    terms: set[str] = set()
    for text in texts:
        terms |= {m.casefold() for m in re.findall(r"(?<=[a-z,] )[A-Z][\w-]+", text)}
        terms |= {
            t.casefold()
            for t in WORD.findall(text)
            if re.search(r"\d", t) and re.search(r"[A-Za-z]", t)
        }
    return terms


TERMS = domain_terms()


def found_terms(text: str) -> set[str]:
    return {w.casefold() for w in WORD.findall(text)} & TERMS


def fields(template: str) -> set[str]:
    return {name for _, name, _, _ in Formatter().parse(template) if name}


def test_detector_knows_benchmark_names_and_codes() -> None:
    assert {"velmora", "px-114", "e-47"} <= TERMS


def test_detector_catches_a_planted_name() -> None:
    assert found_terms(BASELINE_GEN_SYSTEM + " Ask about Velmora.") == {"velmora"}


@pytest.mark.parametrize("name", PHASE2_PROMPTS)
def test_phase2_prompt_has_no_domain_words(name: str) -> None:
    assert not found_terms(getattr(prompts, name)), name


def test_prompt_versions_are_set_and_distinct() -> None:
    assert BASELINE_GEN_VERSION == "baseline-gen-1"
    assert JUDGE_VERSION == "judge-1"
    assert len({BASELINE_GEN_VERSION, JUDGE_VERSION, prompts.SUMMARY_MAP_VERSION}) == 3


def test_templates_have_exactly_their_fields() -> None:
    assert fields(BASELINE_GEN_USER) == {"question", "history", "context"}
    # The judge never sees the documents: only the reference and the answer.
    assert fields(JUDGE_USER) == {
        "question",
        "expected_answer",
        "expected_behavior",
        "rubric",
        "answer",
    }
    assert not fields(BASELINE_GEN_SYSTEM) and not fields(JUDGE_SYSTEM)


def test_templates_format_without_leftover_braces() -> None:
    gen = BASELINE_GEN_USER.format(question="QQQ", history="HHH", context="CCC")
    judge = JUDGE_USER.format(
        question="QQQ", expected_answer="EEE", expected_behavior="BBB", rubric="RRR", answer="AAA"
    )
    for text, values in ((gen, "QQQ HHH CCC"), (judge, "QQQ EEE BBB RRR AAA")):
        assert all(v in text for v in values.split())
        assert "{" not in text and "}" not in text


@pytest.mark.parametrize("name", PHASE2_PROMPTS)
def test_no_words_glued_by_string_concatenation(name: str) -> None:
    text = getattr(prompts, name)
    assert not re.search(r"[a-z][.,:;!?][A-Za-z]", text), "missing space after punctuation"
    assert not re.search(r"[a-z]{2}[A-Z]", text), "two words glued together"


def test_generation_prompt_states_rule_8() -> None:
    lower = BASELINE_GEN_SYSTEM.casefold()
    assert re.search(r"\bonly\b.*\bcontext\b", lower), "must use only the context"
    assert "cite" in lower and "quote" in lower, "must cite chunks with a quote"
    assert any(p in lower for p in ("not enough", "does not answer", "cannot answer")), (
        "must say when the context is not enough"
    )


def test_generation_prompt_adds_no_checking() -> None:
    """Owner, 2026-11-26: the baseline may only say when the context does not answer."""
    lower = BASELINE_GEN_SYSTEM.casefold()
    for word in ("premise", "verif", "double-check", "fact-check"):
        assert word not in lower, word


def test_generation_prompt_declares_document_text_as_data() -> None:
    assert DATA_NOT_INSTRUCTIONS in BASELINE_GEN_SYSTEM
    assert "<document" in BASELINE_GEN_SYSTEM or "<document" in BASELINE_GEN_USER
