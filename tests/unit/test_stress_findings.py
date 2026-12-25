"""Bugs found by the 100-question stress test (D-083). 0 requests."""

from __future__ import annotations

import pytest

from app import prompts
from app.graph.nodes import generate_messages, render_answer
from app.ingestion.chunk import Chunker
from app.ingestion.embed import FakeEmbedder
from app.ingestion.parse import Block
from app.retrieval.overview import pick_summaries
from tests.unit.test_baseline_prompts import found_terms
from tests.unit.test_overview import BUDGET, PUMP
from tests.unit.test_production_review import WordTokenizer


# ST086: "these documents" was answered from one file, because all summaries matched equally.
@pytest.mark.parametrize(
    "question",
    [
        "What are the main points of these documents?",
        "Summarize all the files",
        "Summarize my documents",
        "What topics does the collection cover?",
        "Give me an overview of everything",
    ],
)
def test_a_question_about_all_documents_uses_every_summary(question) -> None:
    out = pick_summaries(question, [PUMP, BUDGET], FakeEmbedder(),
                         min_score=-1.0, margin=9.0, per_doc=1)  # fmt: skip
    assert out.mode == "collection"
    assert {r.file_name for r in out.records} == {"pump_manual.pdf", "city_budget.txt"}


@pytest.mark.parametrize("question", ["Summarize the document", "Summarize the filing rules"])
def test_an_unclear_question_about_one_document_is_still_searched(question) -> None:
    out = pick_summaries(question, [PUMP, BUDGET], FakeEmbedder(),
                         min_score=-1.0, margin=9.0, per_doc=1)  # fmt: skip
    assert out.mode == "search"


# ST098: the end of a long table cell no longer said which row it belongs to.
def test_every_part_of_a_split_table_row_names_its_row() -> None:
    words = " ".join(f"w{i}" for i in range(300))
    table = (
        f"| Part | Note |\n|---|---|\n| K-1 | ok |\n| K-2 | {words} cure 36 hours. |\n| K-3 | ok |"
    )
    chunks = Chunker(WordTokenizer(), 80, 100, 0.15).chunk("d", "T", [Block(table, "table")])
    parts = [c.text for c in chunks if " w" in c.text]
    assert len(parts) > 2 and all("K-2" in p for p in parts)
    assert "36 hours" in parts[-1]
    assert all(c.token_count <= 100 for c in chunks)
    text = " ".join(c.text for c in chunks)
    assert all(text.count(f" w{i} ") == 1 for i in range(300))  # nothing lost or doubled


def test_a_long_first_cell_is_not_repeated() -> None:
    words = " ".join(f"w{i}" for i in range(300))
    table = f"| Note |\n|---|\n| {words} |"
    chunks = Chunker(WordTokenizer(), 80, 100, 0.15).chunk("d", "T", [Block(table, "table")])
    assert " ".join(c.text for c in chunks).count(" w0 ") == 1


# ST054: "... two plants.."
def test_the_not_covered_line_ends_with_one_full_stop() -> None:
    assert render_answer([], ["The opening date.", "the cost"]) == (
        "The documents do not cover: The opening date; the cost."
    )


# ST028, ST030, ST081: values found, but not calculated or not given for both sides.
def test_generate_3_adds_calculation_and_comparison_rules_to_generate_1() -> None:
    v1, v3 = prompts.GENERATE_SYSTEM, prompts.GENERATE_SYSTEM_V3
    assert set(v1.splitlines()) < set(v3.splitlines())
    added = "\n".join(set(v3.splitlines()) - set(v1.splitlines()))
    assert "calculat" in added and "compar" in added and not found_terms(added)
    assert prompts.GENERATE_V3_VERSION == "generate-3"
    assert generate_messages("q", [], 3)[0] == ("system", v3)
    assert generate_messages("q", [], 1)[0] == ("system", v1)


# Found while preparing the second run: a numbered choice could not be set from the environment.
@pytest.mark.parametrize("name", ["generate_prompt", "issup_prompt", "isrel_prompt"])
def test_a_prompt_version_can_be_set_from_the_environment(name, monkeypatch) -> None:
    from pydantic import ValidationError

    from app.config import Settings, get_settings

    monkeypatch.setenv(f"SELFRAG_{name.upper()}", "2")
    assert getattr(get_settings.__wrapped__(), name) == 2
    monkeypatch.setenv(f"SELFRAG_{name.upper()}", "9")
    with pytest.raises(ValidationError):
        get_settings.__wrapped__()
    assert Settings.model_fields[name].default in (1, 2, 3)


# ------------------------------------------------------------------ run 2 (2026-12-23)
def test_generate_3_is_the_default_after_its_live_check() -> None:
    from app.config import Settings

    assert Settings().generate_prompt == 3


# ST055, ST056: the passage that disproves the question was found, then graded not relevant.
@pytest.mark.parametrize("mode", ["batched", "per_chunk"])
def test_isrel_3_keeps_passages_that_state_what_really_happened(mode) -> None:
    from app.graph.nodes import isrel_batch_messages, isrel_chunk_messages, isrel_version
    from app.retrieval.naive import ChunkRecord

    chunk = ChunkRecord("k", "u", "c", "d", "a.pdf", 0, "text", "k", ("S",), 1, None, None)

    def system(prompt):
        if mode == "batched":
            return isrel_batch_messages("q", [chunk], prompt)[0][1]
        return isrel_chunk_messages("q", chunk, prompt)[0][1]

    added = set(system(3).splitlines()) - set(system(2).splitlines())
    assert len(added) == 1 and set(system(2).splitlines()) < set(system(3).splitlines())
    assert "happened" in next(iter(added)) and not found_terms(next(iter(added)))
    assert isrel_version(mode, 3).endswith("-3") and isrel_version(mode, 2).endswith("-2")


# ST092: "Thanks, that helped a lot." was answered with the list of all files.
@pytest.mark.parametrize(
    ("message", "thanked"),
    [
        ("Thanks, that helped a lot.", True),
        ("thank you!", True),
        ("Thanks! Which files do I have?", False),
        ("Hello!", False),
    ],
)
def test_a_thank_you_gets_a_short_reply(message, thanked) -> None:
    from app.graph.nodes import chat_answer
    from app.graph.state import initial_state

    docs = [{"id": "d1", "file_name": "a.pdf", "status": "ready"}]
    state = initial_state(message, owner_id="u1", collection_id="c1")
    out = chat_answer(state, list_documents=lambda o, c: docs)
    assert ("a.pdf" not in out["answer"]) is thanked
    assert ("welcome" in out["answer"]) is thanked


# ---------- benchmark on generate-3 (P06): "the passages do not mention X" is never verified


P06 = (
    "Velmora Dynamics was founded in Port Senna, but the passages do not mention electricity "
    "issues specifically at the Port Senna plant, only mentioning a power outage at their main "
    "plant."
)


@pytest.mark.parametrize(
    "text",
    [
        P06,
        "The passages do not state the exact difference in rent.",
        "The document doesn't say who approved the budget.",
        "The documents contain no information about the outage.",
    ],
)
def test_a_claim_that_something_is_missing_is_not_a_fact(text):
    from app.graph.nodes import claims_absence

    assert claims_absence(text)


@pytest.mark.parametrize(
    "text",
    [
        "The question assumes the plant closed, but the passages do not state that it closed; "
        "instead, they state that it opened in March 2025.",
        "The passages do not state 30 days, but instead specify 90 days.",
        "The passages do not state that it is replaced every 30 days; they say every 90 days.",
        "The passages contradict the assumption that the filter is replaced every 30 days.",
        "Velmora paid no dividend for 2025.",
        "The clinic committee did not approve a third Halcyon-7.",
        "The maintenance log does not agree with the annual report.",
        "The plant headcount in the maintenance log does not match the annual report.",
        "The manual states that the unit does not include a filter.",
    ],
)
def test_corrections_and_negative_facts_still_count(text):
    from app.graph.nodes import claims_absence

    assert not claims_absence(text)


def test_an_absence_claim_is_not_sent_to_the_model_or_verified():
    from app.graph.nodes import DraftStatement, ResolvedSource, support_check
    from tests.unit.test_baseline_pinned import CHUNKS

    chunk = CHUNKS[2]
    source = ResolvedSource("C1", chunk.chunk_id, "pump replaced", None)
    result = support_check("q", [DraftStatement(text=P06, sources=[source])], [chunk], llm=None)
    assert result.issup == "no_support"
    assert result.verified == []
    assert "missing" in result.unsupported_claims[0]
