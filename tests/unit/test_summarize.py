import pytest

from app.config import get_settings
from app.ingestion.chunk import Chunk, Chunker
from app.ingestion.parse import parse_file
from app.ingestion.summarize import locator_label, plan_batches, summarize_document
from app.prompts import SUMMARY_MAP_USER, SUMMARY_REDUCE_USER
from tests.conftest import CORPUS

S = get_settings()


def _chunks(tokenizer, name, kind):
    parsed = parse_file(CORPUS / name, kind)
    chunker = Chunker(tokenizer, S.chunk_target_tokens, S.chunk_max_tokens, S.chunk_overlap_ratio)
    return parsed.title, chunker.chunk("d", parsed.title, parsed.blocks)


def _fake_chunk(i: int, chars: int = 4000) -> Chunk:
    return Chunk(f"c{i}", "d", i, "x" * chars, "x", "text", ("S",), i + 1, None, None, 100)


def test_small_document_uses_one_call(fake_llm, tokenizer) -> None:
    title, chunks = _chunks(tokenizer, "velmora_annual_report_2025.pdf", "pdf")
    result = summarize_document(fake_llm, title, "pdf", chunks, max_calls=12)
    assert result.llm_steps == 1 and result.llm_calls == 1
    assert result.sentences
    pages = {loc["page"] for _, locs in result.sentences for loc in locs}
    assert pages <= {1, 2, 3, 4, 5, 6}


def test_bogus_source_tags_are_dropped(fake_llm, tokenizer) -> None:
    title, chunks = _chunks(tokenizer, "lake_orvane_field_notes.md", "md")
    result = summarize_document(fake_llm, title, "md", chunks, max_calls=12)
    assert all(text != "Unsupported sentence." for text, _ in result.sentences)
    assert all(locs for _, locs in result.sentences)
    assert all("section" in loc for _, locs in result.sentences for loc in locs)


def test_long_document_is_map_reduced_within_the_cap(fake_llm, tokenizer) -> None:
    title, chunks = _chunks(tokenizer, "northbridge_transit_handbook.pdf", "pdf")
    result = summarize_document(fake_llm, title, "pdf", chunks, max_calls=4, batch_tokens=2000)
    assert result.llm_steps <= 4 + 1
    assert result.llm_steps > 1  # map + reduce happened
    pages = {loc["page"] for _, locs in result.sentences for loc in locs}
    assert pages and pages <= set(range(1, 41)) - {39}


def test_map_batches_only_cite_their_own_passages(fake_llm, tokenizer) -> None:
    title, chunks = _chunks(tokenizer, "northbridge_transit_handbook.pdf", "pdf")
    summarize_document(fake_llm, title, "pdf", chunks, max_calls=4, batch_tokens=2000)
    for messages in fake_llm.backend.calls[:-1]:  # map calls; the last one is the reduce
        assert "[S" in messages[-1][1]


@pytest.mark.parametrize("n", [1, 5, 50, 600])
def test_plan_batches_never_exceeds_the_cap(n) -> None:
    batches = plan_batches([_fake_chunk(i) for i in range(n)], max_calls=12, batch_tokens=6000)
    assert len(batches) <= 12
    assert sorted(i for b in batches for i in b) == list(range(n))


def test_locator_labels() -> None:
    assert locator_label({"page": 3}) == "p.3"
    assert locator_label({"section": "Troubleshooting"}) == "§ Troubleshooting"
    assert locator_label({"lines": [3, 5]}) == "lines 3-5"


def test_prompt_templates_format_cleanly() -> None:
    text = SUMMARY_MAP_USER.format(title="T", passages="[S1] {not a field}")
    assert "{not a field}" in text and "{title}" not in text
    assert "{" not in SUMMARY_REDUCE_USER.format(title="T", sentences="s")
