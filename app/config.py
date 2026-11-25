"""All settings and MAX_* limits live here (spec: coding_style).

Every value can be overridden with an environment variable named SELFRAG_<FIELD_NAME>,
for example SELFRAG_GENERATOR_MODEL=gemini-3.6-flash. The Google API key is NOT a setting:
langchain-google-genai reads GOOGLE_API_KEY from the environment at runtime, and this
module never reads or logs it.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PREFIX = "SELFRAG_"


class Settings(BaseModel):
    model_config = ConfigDict(frozen=True)

    # --- identity (single local user; every record still carries owner_id) ---
    default_owner_id: str = "local"

    # --- LLM provider and models (confirm ids with scripts/list_models.py) ---
    llm_provider: Literal["google"] = "google"
    generator_model: str = "gemini-3.8-flash"
    grader_model: str = "gemini-3.8-flash"  # IsREL, IsUSE, analyze_query, rewrite
    issup_model: str = "gemini-3.8-flash"  # rule 16: may differ from the generator
    judge_model: str = "gemini-3.6-flash"  # RAGAS judge: different model, same family
    temperature: float = 0.0

    # Shadow cost: paid-tier USD per 1M tokens, logged even though the free tier is $0.
    # Source: aistudio.google.com/docs/pricing, read 2026-11-25 (prices change 2027-01-01).
    shadow_price_input_per_m: float = 0.75
    shadow_price_output_per_m: float = 3.75

    # --- free-tier rate limiting ---
    max_llm_concurrency: int = 2
    max_llm_retries: int = 5
    backoff_base_seconds: float = 2.0
    backoff_max_seconds: float = 60.0
    llm_timeout_seconds: float = 60.0

    # --- embeddings (local) ---
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_max_tokens: int = 512  # model limit; chunks must fit (decision D-003)

    # --- chunking (decision D-003: sized for BGE's 512-token window) ---
    chunk_target_tokens: int = 400  # includes the title/section prefix
    chunk_overlap_ratio: float = 0.12
    pipeline_version: str = "1"

    # --- upload limits ---
    max_file_bytes: int = 50 * 1024 * 1024
    max_pages: int = 400
    max_decompression_ratio: float = 100.0
    max_docs_per_collection: int = 50
    parse_timeout_seconds: float = 120.0

    # --- summaries ---
    max_summary_map_calls: int = 12

    # --- retrieval ---
    hybrid_candidates: int = 25  # rerank pool (spec: 20 to 30)
    rerank_keep: int = 5  # spec: keep 4 to 6
    rrf_k: int = 60
    reranker: Literal["cross_encoder", "none"] = "cross_encoder"
    reranker_model: str = "BAAI/bge-reranker-base"
    context_budget_tokens: int = 3000

    # --- Self-RAG caps (rule 13; decision D-002) ---
    grading_mode: Literal["batched", "per_chunk"] = "batched"  # decision D-001
    max_rewrites: int = 2
    max_revisions: int = 2  # global per question
    max_web_tries: int = 1
    max_llm_calls_per_question: int = 20
    recursion_limit: int = 50  # safety net only
    web_search_enabled: bool = False

    # --- confidence thresholds per reranker (set from the benchmark in Phase 7) ---
    confidence_strong_score: dict[str, float] = Field(
        default_factory=lambda: {"cross_encoder": 0.5, "none": 0.0}
    )

    # --- dev/eval LLM cache (decision D-004): never used for live answers ---
    llm_cache_enabled: bool = False

    # --- tracing ---
    langsmith_enabled: bool = False  # opt-in: sends document text to a third party

    # --- paths ---
    storage_dir: Path = PROJECT_ROOT / "storage"
    corpus_dir: Path = PROJECT_ROOT / "eval" / "corpus"
    golden_path: Path = PROJECT_ROOT / "eval" / "golden.jsonl"


def _env_overrides() -> dict[str, str]:
    fields = Settings.model_fields
    out: dict[str, str] = {}
    for key, value in os.environ.items():
        if key.startswith(ENV_PREFIX):
            name = key[len(ENV_PREFIX) :].lower()
            if name in fields:
                out[name] = value
    return out


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Build settings once from defaults plus SELFRAG_* environment overrides."""
    return Settings.model_validate(_env_overrides())
