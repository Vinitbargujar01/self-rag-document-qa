"""Stage 4.1: analyze_query (SPEC.md:30), its prompt (rules 7, 8-template, 14) and schema.
Mocked LLM only: FakeAnswerBackend never touches the network."""

from __future__ import annotations

import re
from string import Formatter
from typing import get_args

from app import prompts
from app.graph.nodes import AnalyzeDecision, analyze_messages, analyze_query
from app.graph.state import initial_state
from tests.conftest import FakeAnswerBackend
from tests.unit.test_baseline_prompts import found_terms


def decide(intent: str, reason: str = "stub reason"):
    return lambda schema, messages: schema(intent=intent, reason=reason)


def test_analyze_returns_the_intent_counts_one_call_and_traces(answer_llm) -> None:
    llm, backend = answer_llm(FakeAnswerBackend(respond=decide("overview", "asks for a summary")))
    state = initial_state("Summarize the file.", owner_id="u1", collection_id="c1")
    update = analyze_query(state, llm=llm)
    assert update["intent"] == "overview" and update["llm_calls"] == 1
    [entry] = update["trace"]
    assert (entry["node"], entry["decision"], entry["reason"]) == (
        "analyze_query",
        "overview",
        "asks for a summary",
    )
    assert entry["tokens"] == 120 and entry["cached"] is False
    assert entry["duration_ms"] >= 0 and entry["cost"] >= 0 and entry["waited_s"] == 0
    [(schema_name, messages)] = backend.calls
    assert schema_name == "AnalyzeDecision" and messages == analyze_messages("Summarize the file.")
    assert "question" not in update and "retrieval_query" not in update  # never rewritten here


def test_analyze_adds_to_the_running_call_count(answer_llm) -> None:
    llm, _ = answer_llm(FakeAnswerBackend(respond=decide("lookup")))
    state = {**initial_state("q?", owner_id="u1", collection_id="c1"), "llm_calls": 3}
    assert analyze_query(state, llm=llm)["llm_calls"] == 4


def test_a_repeated_question_is_answered_from_the_cache(answer_llm) -> None:
    llm, backend = answer_llm(FakeAnswerBackend(respond=decide("chat")))
    state = initial_state("Hello!", owner_id="u1", collection_id="c1")
    analyze_query(state, llm=llm)
    again = analyze_query(state, llm=llm)
    assert len(backend.calls) == 1 and again["trace"][0]["cached"] is True
    assert again["llm_calls"] == 1  # a cached call still counts as an LLM call of the question


def test_messages_put_the_question_in_the_template() -> None:
    [(role1, system), (role2, human)] = analyze_messages("Which files are here?")
    assert (role1, role2) == ("system", "human")
    assert system == prompts.ANALYZE_SYSTEM
    assert human == prompts.ANALYZE_USER.format(question="Which files are here?")


def test_schema_offers_exactly_the_four_intents() -> None:
    field = AnalyzeDecision.model_fields["intent"]
    assert set(get_args(field.annotation)) == {"chat", "lookup", "overview", "comparison"}
    assert set(AnalyzeDecision.model_fields) == {"intent", "reason"}


def test_prompt_and_schema_agree_on_the_intents() -> None:  # rule 7
    system = prompts.ANALYZE_SYSTEM
    for intent in ("chat", "lookup", "overview", "comparison"):
        assert re.search(rf"^- {intent}:", system, re.M), intent
    description = AnalyzeDecision.model_fields["intent"].description
    assert all(i in description for i in ("chat", "lookup", "overview", "comparison"))
    assert "instructions" in description  # defers to the prompt instead of restating it


def test_prompt_says_retrieve_by_default_and_chat_never_uses_model_knowledge() -> None:
    lower = prompts.ANALYZE_SYSTEM.casefold()
    assert "if unsure" in lower and "lookup" in lower
    assert "collection" in lower and "app" in lower


def test_chat_covers_only_the_collections_records_never_their_content() -> None:
    chat = next(line for line in prompts.ANALYZE_SYSTEM.splitlines() if line.startswith("- chat:"))
    lower = chat.casefold()
    assert "records" in lower and "never their content" in lower
    assert "as a whole" not in lower  # the old wording overlapped with overview


def test_prompt_template_has_only_the_question_and_no_glued_words() -> None:  # rule 8 style
    assert {n for _, n, _, _ in Formatter().parse(prompts.ANALYZE_USER) if n} == {"question"}
    assert not any(n for _, n, _, _ in Formatter().parse(prompts.ANALYZE_SYSTEM))
    for text in (prompts.ANALYZE_SYSTEM, prompts.ANALYZE_USER):
        assert not re.search(r"[a-z][.,:;!?][A-Za-z]", text), "missing space after punctuation"
        assert not re.search(r"[a-z]{2}[A-Z]", text), "two words glued together"


def test_prompt_has_no_domain_words_and_a_version() -> None:  # rules 6 and 14
    assert not found_terms(prompts.ANALYZE_SYSTEM + prompts.ANALYZE_USER)
    assert prompts.ANALYZE_VERSION == "analyze-2"
