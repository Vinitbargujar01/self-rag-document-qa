"""The Phase 2 baseline cannot change silently (Phase 3 step 8).

1. The baseline prompt and its LLM cache key are pinned by hash. The expected values were
   computed from the committed (pre-Phase-3) app/baseline.py on 2026-11-27, so the step 7
   refactor (`format_document`) is proven to send byte-identical prompts. If this test
   fails, the stored baseline answers no longer match their cache keys.
2. The baseline pins vector retrieval with no expansion, no budget and no reranker, and its
   output does not depend on the Phase 3 retrieval defaults.
"""

from __future__ import annotations

import hashlib
import json

from app.baseline import BaselineAnswer, answer_question, build_messages
from app.config import Settings
from app.ingestion.embed import FakeEmbedder
from app.llm import cache_key
from app.prompts import BASELINE_GEN_VERSION
from app.retrieval.naive import ChunkRecord, NaiveRetriever
from app.storage.vectors import InMemoryVectorStore
from eval.baseline_run import BASELINE_RETRIEVAL, baseline_settings

CHUNKS = [
    ChunkRecord("c-pdf", "local", "col", "d1", "report.pdf", 2,
                "Revenue rose 12 percent in 2025.\nCosts fell.", "x", ("Results",), 3, None, None),
    ChunkRecord("c-docx", "local", "col", "d2", "manual.docx", 0,
                "Error E-47 means low inlet pressure.", "x", ("Troubleshooting", "Errors"),
                None, None, None),
    ChunkRecord("c-txt", "local", "col", "d3", "log.txt", 1, "2025-03-02 pump replaced", "x",
                ("log.txt",), None, 4, 6),
]  # fmt: skip
HISTORY = [("user", "Tell me about the report."), ("assistant", "It covers 2025.")]
MESSAGES_SHA256 = "3b9ad88513a36ffa873f5fd62d26f83017c1a76c68c5f31f41d6e4a4216420da"
CACHE_KEY = "34eacea3f4503a1fd0f802ccc7bfbc4c5a51a9523c8bff5ce5057af980a9d67f"

# The Phase 3 winner (D-046); the baseline must not care.
WINNER = {"retrieval_mode": "hybrid", "neighbor_expansion": True, "neighbor_window": 1,
          "context_budget": True, "reranker": "none"}  # fmt: skip


def test_baseline_prompt_and_cache_key_are_pinned() -> None:
    messages = build_messages("How much did revenue rise?", HISTORY, CHUNKS)
    assert hashlib.sha256(json.dumps(messages).encode()).hexdigest() == MESSAGES_SHA256
    s = Settings()
    key = cache_key(
        s.generator_model, messages, s.temperature, BaselineAnswer, BASELINE_GEN_VERSION
    )
    assert key == CACHE_KEY


def test_baseline_settings_pin_vector_without_expansion_budget_or_reranker() -> None:
    assert BASELINE_RETRIEVAL == {"retrieval_mode": "vector", "neighbor_expansion": False,
                                  "context_budget": False, "reranker": "none"}  # fmt: skip
    pinned = baseline_settings(Settings(**{**WINNER, "reranker": "cross_encoder"}))
    assert (pinned.retrieval_mode, pinned.neighbor_expansion, pinned.context_budget,
            pinned.reranker) == ("vector", False, False, "none")  # fmt: skip


def _retriever() -> NaiveRetriever:
    texts = {n: f"Fact number {n} about the plant and its output." for n in range(1, 9)}
    chunks = [ChunkRecord(f"p{n}", "local", "c1", "d1", "r.pdf", n, t, t, ("R",), n, None, None)
              for n, t in texts.items()]  # fmt: skip
    store = InMemoryVectorStore()
    meta = {"owner_id": "local", "collection_id": "c1", "document_id": "d1"}
    for c in chunks:
        store.upsert("c1", [c.chunk_id], FakeEmbedder().embed_documents([c.embed_text]), [meta])
    return NaiveRetriever(store, chunks, FakeEmbedder())


def test_baseline_answer_does_not_depend_on_the_phase3_defaults(answer_llm) -> None:
    runs = []
    for overrides in (BASELINE_RETRIEVAL, WINNER):
        llm, backend = answer_llm(**overrides, llm_cache_enabled=False)  # both reach the backend
        result = answer_question("What is fact number 3?", [], _retriever(), llm, "local", "c1")
        runs.append((result.chunk_ids, backend.calls))
    (pinned_ids, pinned_calls), (winner_ids, winner_calls) = runs
    assert len(pinned_ids) == 5  # vector top-5, nothing expanded or trimmed
    assert winner_ids == pinned_ids
    assert winner_calls == pinned_calls
