"""Phase 4 grader prompts: rule 6 (no words copied from test questions), rule 7 (a schema
field description never contradicts the prompt that uses it), templates and versions."""

from __future__ import annotations

import re
from string import Formatter

import pytest

from app import prompts
from app.graph.nodes import (
    BatchRelevance,
    ChunkRelevance,
    GeneratedAnswer,
    Source,
    Statement,
    TagDecision,
)
from app.prompts import (
    GENERATE_SYSTEM,
    GENERATE_USER,
    ISREL_BATCH_USER,
    ISREL_CHUNK_USER,
    JUDGE2_USER,
    JUDGE_USER,
)
from eval.analyze_demo import CASES_PATH as ANALYZE_CASES
from eval.analyze_demo import load_cases as load_analyze_cases
from eval.isrel_demo import CASES_PATH as ISREL_CASES
from eval.isrel_demo import load_cases as load_isrel_cases
from eval.schema import load_golden
from tests.unit.test_baseline_prompts import S, found_terms

GRADER_PROMPTS = (
    "ANALYZE_SYSTEM",
    "ISREL_BATCH_SYSTEM",
    "ISREL_BATCH_USER",
    "ISREL_CHUNK_SYSTEM",
    "ISREL_CHUNK_USER",
    "JUDGE2_SYSTEM",
    "JUDGE2_USER",
    "GENERATE_SYSTEM",
    "GENERATE_USER",
)
WORDS = re.compile(r"[a-z0-9][a-z0-9-]*")


def all_test_questions() -> list[str]:
    out = [q.question for q in load_golden(S.golden_path)]
    out += [c.question for c in load_analyze_cases(ANALYZE_CASES)]
    out += [c.question for c in load_isrel_cases(ISREL_CASES)]
    return out


def phrases(text: str, n: int = 5) -> set[tuple[str, ...]]:
    """Every run of n words. Five words is a copied clause; shorter runs match ordinary
    wording ("in the documents", "the main points of") that no question owns."""
    w = WORDS.findall(text.casefold())
    return set(zip(*(w[i:] for i in range(n)), strict=False))


QUESTION_PHRASES = set().union(*(phrases(q) for q in all_test_questions()))


def fields(template: str) -> set[str]:
    return {name for _, name, _, _ in Formatter().parse(template) if name}


def test_the_copy_detector_catches_a_phrase_from_a_test_question() -> None:
    planted = prompts.ISREL_CHUNK_SYSTEM + " For example: How often should the sediment filter."
    assert phrases(planted) & QUESTION_PHRASES


@pytest.mark.parametrize("name", GRADER_PROMPTS)
def test_grader_prompt_copies_no_phrase_and_no_name_from_test_questions(name) -> None:  # rule 6
    text = getattr(prompts, name)
    assert not found_terms(text), name
    assert not phrases(text) & QUESTION_PHRASES, (name, phrases(text) & QUESTION_PHRASES)


STRICT_WORDS = ("strict", "fully", "only if", "exact", "must answer", "directly answers")


@pytest.mark.parametrize("schema", [ChunkRelevance, TagDecision, BatchRelevance])
def test_isrel_field_descriptions_defer_to_the_loose_prompt(schema) -> None:  # rule 7
    for name, field in schema.model_fields.items():
        text = (field.description or "").casefold()
        assert text, (schema.__name__, name)
        assert not any(w in text for w in STRICT_WORDS), (schema.__name__, name, text)
    for prompt in (prompts.ISREL_BATCH_SYSTEM, prompts.ISREL_CHUNK_SYSTEM):
        assert "loosely" in prompt  # rule 15: the prompt is the loose one


def test_batched_prompt_names_the_tag_field_its_schema_uses() -> None:  # rule 7
    assert "tag" in prompts.ISREL_BATCH_SYSTEM and "tag" in TagDecision.model_fields


def test_phase4_2_templates_have_exactly_their_fields() -> None:
    assert fields(ISREL_BATCH_USER) == {"question", "passages"}
    assert fields(ISREL_CHUNK_USER) == {"question", "passage"}
    # judge-2 = judge-1's inputs plus the question type (the T02 fix); still no documents
    assert fields(JUDGE2_USER) == fields(JUDGE_USER) | {"question_type"}


def test_every_prompt_version_is_distinct() -> None:
    versions = [getattr(prompts, n) for n in dir(prompts) if n.endswith("_VERSION")]
    assert len(versions) == len(set(versions)) >= 8
    assert {"isrel-batch-1", "isrel-chunk-1", "judge-2", "generate-1"} <= set(versions)
    assert prompts.JUDGE_VERSION == "judge-1"  # the baseline judge stays as it was


def test_isrel_prompts_treat_document_text_as_data() -> None:  # rule 19
    for p in (prompts.ISREL_BATCH_SYSTEM, prompts.ISREL_CHUNK_SYSTEM):
        assert prompts.DATA_NOT_INSTRUCTIONS in p


# --------------------------------------------------------------- generation (4.3)


def test_generation_template_has_exactly_its_fields() -> None:  # rule 8
    assert fields(GENERATE_USER) == {"question", "passages"}  # no history (D-055)
    out = GENERATE_USER.format(question="QQQ", passages="PPP")
    assert "QQQ" in out and "PPP" in out and "{" not in out and "}" not in out


@pytest.mark.parametrize("name", ["GENERATE_SYSTEM", "GENERATE_USER"])
def test_generation_prompt_has_no_words_glued_by_concatenation(name) -> None:  # rule 8
    text = getattr(prompts, name)
    assert not re.search(r"[a-z][.,:;!?][A-Za-z]", text), "missing space after punctuation"
    assert not re.search(r"[a-z]{2}[A-Z]", text), "two words glued together"
    assert "\n\n\n" not in text


def test_generation_prompt_states_rule_8() -> None:
    lower = GENERATE_SYSTEM.casefold()
    assert re.search(r"\bonly\b.*\bpassages\b", lower), "must use only the context"
    assert "quote" in lower and "tag" in lower, "must cite passages with a quote"
    assert "do not answer" in lower and "not_covered" in lower, "must say what is missing"
    assert "disagree" in lower, "conflicting sources: say so and cite both (SPEC.md:59)"
    assert "directly" in lower, "direct answer first (SPEC.md:59)"


def test_generation_prompt_treats_document_text_as_data() -> None:  # rule 19
    assert prompts.DATA_NOT_INSTRUCTIONS in GENERATE_SYSTEM


@pytest.mark.parametrize("schema", [GeneratedAnswer, Statement, Source])
def test_generation_fields_are_described_and_named_in_the_prompt(schema) -> None:  # rule 7
    for name, field in schema.model_fields.items():
        assert field.description, (schema.__name__, name)
        assert name in GENERATE_SYSTEM, (schema.__name__, name)


def test_quote_rule_is_the_same_in_the_schema_and_the_prompt() -> None:  # rule 7
    assert "exactly" in Source.model_fields["quote"].description
    assert "exactly" in GENERATE_SYSTEM
