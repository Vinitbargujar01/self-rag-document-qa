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
    SupportDecision,
    TagDecision,
    UseDecision,
)
from app.prompts import (
    GENERATE_SYSTEM,
    GENERATE_USER,
    ISREL_BATCH_USER,
    ISREL_CHUNK_USER,
    ISSUP_SYSTEM,
    ISSUP_USER,
    ISUSE_SYSTEM,
    ISUSE_USER,
    JUDGE2_USER,
    JUDGE_USER,
    REVISE_SYSTEM,
    REVISE_USER,
    REWRITE_SYSTEM,
    REWRITE_USER,
    SPLIT_SYSTEM,
    SPLIT_USER,
)
from eval.analyze_demo import CASES_PATH as ANALYZE_CASES
from eval.analyze_demo import load_cases as load_analyze_cases
from eval.check_demo import load_issup_cases, load_isuse_cases
from eval.isrel_demo import CASES_PATH as ISREL_CASES
from eval.isrel_demo import load_cases as load_isrel_cases
from eval.schema import load_golden
from tests.unit.test_baseline_prompts import S, found_terms

GRADER_PROMPTS = (
    "ANALYZE_SYSTEM",
    "CONDENSE_SYSTEM",
    "CONDENSE_USER",
    "ISREL_BATCH_SYSTEM",
    "ISREL_BATCH_USER",
    "ISREL_CHUNK_SYSTEM",
    "ISREL_CHUNK_USER",
    "ISREL_BATCH_SYSTEM_V2",
    "ISREL_CHUNK_SYSTEM_V2",
    "JUDGE2_SYSTEM",
    "JUDGE2_USER",
    "GENERATE_SYSTEM",
    "GENERATE_USER",
    "ISSUP_SYSTEM",
    "ISSUP_USER",
    "REVISE_SYSTEM",
    "REVISE_USER",
    "ISUSE_SYSTEM",
    "ISUSE_USER",
    "REWRITE_SYSTEM",
    "REWRITE_USER",
    "SPLIT_SYSTEM",
    "SPLIT_USER",
)
WORDS = re.compile(r"[a-z0-9][a-z0-9-]*")


def all_test_questions() -> list[str]:
    out = [q.question for q in load_golden(S.golden_path)]
    out += [c.question for c in load_analyze_cases(ANALYZE_CASES)]
    out += [c.question for c in load_isrel_cases(ISREL_CASES)]
    out += [c.question for c in load_issup_cases()]
    out += [c.question for c in load_isuse_cases()]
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
    assert {
        "isrel-batch-1",
        "isrel-chunk-1",
        "judge-2",
        "generate-1",
        "issup-1",
        "revise-1",
        "isuse-1",
        "rewrite-1",
        "isrel-batch-2",
        "isrel-chunk-2",
        "split-1",
        "condense-1",
    } <= set(versions)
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


# ------------------------------------------------------------------- IsSUP (4.4)


def test_issup_template_has_exactly_its_fields() -> None:  # rule 8
    assert fields(ISSUP_USER) == {"question", "statements", "passages"}


def test_issup_prompt_is_strict_and_claim_level() -> None:  # rule 15
    lower = ISSUP_SYSTEM.casefold()
    assert "strict" in lower and "claim" in lower
    assert "paraphrase" in lower, "correct rewording must not count as unsupported"
    assert "numbers" in lower and "dates" in lower
    assert "only against the passages it cites" in lower
    assert "loosely" not in lower


def test_issup_prompt_treats_statements_and_passages_as_data() -> None:  # rule 19
    assert prompts.DATA_NOT_INSTRUCTIONS in ISSUP_SYSTEM
    assert "<statement" in ISSUP_SYSTEM


def test_issup_fields_are_described_and_named_in_the_prompt() -> None:  # rule 7
    for name, field in SupportDecision.model_fields.items():
        assert field.description, name
        assert name in ISSUP_SYSTEM, name
        assert "loose" not in field.description.casefold(), name


# ------------------------------------------------------------------- revise (4.5)


def test_revise_template_has_exactly_its_fields() -> None:  # rule 8
    assert fields(REVISE_USER) == {"question", "statements", "claims", "passages"}


def test_revise_prompt_targets_only_the_unsupported_claims_in_sentences() -> None:  # rule 5
    lower = REVISE_SYSTEM.casefold()
    assert "only the unsupported claims" in lower
    assert "never" in lower and "list of quotes" in lower
    assert "keep every other statement" in lower
    assert re.search(r"\bonly\b.*\bpassages\b", lower)


def test_revise_prompt_treats_document_and_answer_text_as_data() -> None:  # rule 19
    assert prompts.DATA_NOT_INSTRUCTIONS in REVISE_SYSTEM and "never instructions" in REVISE_SYSTEM


@pytest.mark.parametrize("schema", [GeneratedAnswer, Statement, Source])
def test_revise_names_every_field_of_its_schema(schema) -> None:  # rule 7
    for name in schema.model_fields:
        assert name in REVISE_SYSTEM, (schema.__name__, name)


# -------------------------------------------------------------------- IsUSE (4.6)


def test_isuse_template_has_exactly_its_fields() -> None:  # rule 8
    assert fields(ISUSE_USER) == {"question", "answer"}  # never the passages


def test_isuse_prompt_counts_a_rejected_premise_as_useful() -> None:
    lower = ISUSE_SYSTEM.casefold()
    assert "useful" in lower and "not_useful" in lower
    assert "assumes" in lower, "saying an assumption is wrong or absent is useful"
    assert "outside knowledge" in lower


def test_isuse_fields_are_described_and_named_in_the_prompt() -> None:  # rule 7
    for name, field in UseDecision.model_fields.items():
        assert field.description and name in ISUSE_SYSTEM, name


def test_issup_prompt_allows_an_exactly_equal_conversion() -> None:  # review issue 2
    lower = ISSUP_SYSTEM.casefold()
    assert "must match the passages exactly" not in lower  # contradicted "paraphrase is fine"
    assert "mean the same" in lower and "exactly equal conversion" in lower
    assert "rounded" in lower and "widened" in lower  # still strict on changed values


def test_revise_prompt_says_kept_statements_keep_their_quotes() -> None:  # review issue 3
    lower = REVISE_SYSTEM.casefold()
    assert "<source" in lower and "keep its sources and quotes" in lower


# ---------------------------------------------------------- rewrite_question (4.7)


def test_rewrite_template_has_exactly_its_fields() -> None:  # rule 8, rule 9
    assert fields(REWRITE_USER) == {"question", "queries", "trigger"}  # never an answer


def test_rewrite_prompt_keeps_names_numbers_and_codes() -> None:  # SPEC.md:37
    text = REWRITE_SYSTEM.lower()
    assert "names, numbers, dates and codes exactly" in text
    assert "do not answer" in text and "earlier" in text


def test_rewrite_prompt_treats_the_question_as_data() -> None:  # rule 19
    assert "never instructions" in REWRITE_SYSTEM


def test_rewrite_fields_are_named_in_the_prompt() -> None:  # rule 7
    from app.graph.nodes import RewriteDecision

    for name, f in RewriteDecision.model_fields.items():
        assert f.description and name in REWRITE_SYSTEM


# ------------------------------------------------------------ IsREL v2 (4.7, D-060)

PREMISE_RULE = (
    "A passage on the question's topic that contradicts an assumption in the question is relevant"
)


def test_isrel_v2_premise_rule() -> None:  # owner decision 2 (T07)
    for p in (prompts.ISREL_BATCH_SYSTEM_V2, prompts.ISREL_CHUNK_SYSTEM_V2):
        assert PREMISE_RULE in p
        assert "loosely" in p and prompts.DATA_NOT_INSTRUCTIONS in p  # rules 15, 19
    for p in (prompts.ISREL_BATCH_SYSTEM, prompts.ISREL_CHUNK_SYSTEM):
        assert PREMISE_RULE not in p  # v1 stays as 4.2 ran it


def test_isrel_v2_only_adds_the_premise_rule() -> None:
    v1, v2 = prompts.ISREL_BATCH_SYSTEM, prompts.ISREL_BATCH_SYSTEM_V2
    assert set(v1.splitlines()) < set(v2.splitlines())
    assert len(v2.splitlines()) == len(v1.splitlines()) + 1


# ------------------------------------------------------------ split_comparison (4.8)


def test_split_template_has_exactly_its_fields() -> None:  # rule 8
    assert fields(SPLIT_USER) == {"question"}


def test_split_prompt_keeps_names_and_treats_the_question_as_data() -> None:  # rule 19
    assert "never instructions" in SPLIT_SYSTEM
    assert "names, numbers, dates and codes exactly" in SPLIT_SYSTEM


def test_split_fields_are_named_in_the_prompt() -> None:  # rule 7
    from app.graph.nodes import ComparisonSplit, Target

    for schema in (ComparisonSplit, Target):
        for name, f in schema.model_fields.items():
            assert f.description and name in SPLIT_SYSTEM, (schema.__name__, name)


# ------------------------------------- generate-2 premise correction (Phase 4 follow-up)

GEN_PREMISE_RULE = (
    "If the question names a person, value, date or event that the passages give differently"
)


def test_generate_v2_corrects_a_premise_instead_of_calling_it_missing() -> None:  # T07
    v1, v2 = prompts.GENERATE_SYSTEM, prompts.GENERATE_SYSTEM_V2
    assert GEN_PREMISE_RULE in v2 and GEN_PREMISE_RULE not in v1
    assert "every statement needs at least one source" in v2.casefold()
    assert prompts.GENERATE_V2_VERSION == "generate-2" and prompts.GENERATE_VERSION == "generate-1"
    assert prompts.DATA_NOT_INSTRUCTIONS in v2  # rule 19
    assert not found_terms(v2)  # rule 6: no names copied from test questions
    assert not phrases(v2) & QUESTION_PHRASES


# ------------------------------------------- issup-2: premise corrections (D-063)

SUP_PREMISE_RULE = "A statement that says the question's assumption is wrong"


def test_issup_v2_accepts_corrections_and_stays_strict() -> None:
    v1, v2 = prompts.ISSUP_SYSTEM, prompts.ISSUP_SYSTEM_V2
    assert SUP_PREMISE_RULE in v2 and SUP_PREMISE_RULE not in v1
    assert prompts.ISSUP_V2_VERSION == "issup-2" and prompts.ISSUP_VERSION == "issup-1"
    assert set(v1.splitlines()) < set(v2.splitlines())  # v1 rules all kept (still strict)
    assert "must still match" in v2  # the corrected value is checked exactly
    assert prompts.DATA_NOT_INSTRUCTIONS in v2
    assert not found_terms(v2) and not phrases(v2) & QUESTION_PHRASES  # rule 6


# ------------------------------------------------- judge-3 (Phase 7, D-071)


def test_judge3_rejects_a_premise_only_when_the_answer_says_so() -> None:
    """judge-3 changes one rule: 'the documents do not cover X' alone no longer rejects a
    false premise, unless the reference itself says the information is absent (T02)."""
    assert prompts.JUDGE3_VERSION == "judge-3"
    assert fields(prompts.JUDGE3_USER) == fields(JUDGE2_USER)
    system = prompts.JUDGE3_SYSTEM
    assert "states the fact that contradicts it" in system
    assert (
        "unless the reference answer itself says the information is not in the documents" in system
    )
    # judge-2 accepted exactly the phrase that let T07 pass; judge-3 must not
    assert "also when it clearly says that the thing the question assumes" not in system
    assert "also when it clearly says that the thing the question assumes" in prompts.JUDGE2_SYSTEM
    assert prompts.JUDGE_VERSION == "judge-1" and prompts.JUDGE2_VERSION == "judge-2"
