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
from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PREFIX = "SELFRAG_"
# Environment values are text, and a numbered choice accepts only numbers (D-083).
_FROM_TEXT = BeforeValidator(lambda v: int(v) if isinstance(v, str) and v.isdigit() else v)


class Settings(BaseModel):
    model_config = ConfigDict(frozen=True)

    # --- identity (single local user; every record still carries owner_id) ---
    default_owner_id: str = "local"

    # --- LLM provider and models, one per role (decision D-012) ---
    llm_provider: Literal["google"] = "google"
    analyze_model: str = "gemini-3.5-flash-lite"
    isrel_model: str = "gemini-3.5-flash-lite"  # pending the IsREL experiment (D-023)
    generator_model: str = "gemini-3.5-flash-lite"
    issup_model: str = "gemini-3.5-flash-lite"  # rule 16: may differ from the generator
    isuse_model: str = "gemini-3.5-flash-lite"
    rewrite_model: str = "gemini-3.5-flash-lite"
    splitter_model: str = "gemini-3.5-flash-lite"  # comparison split (4.8, D-060)
    condense_model: str = "gemini-3.5-flash-lite"  # follow-up condensing (Phase 5, D-064)
    summarizer_model: str = "gemini-3.5-flash-lite"
    judge_model: str = "gemini-3.5-flash-lite"  # D-022: gemma-4-31b-it if it passes 4.2
    temperature: float = 0.0
    # Models with a 20 requests/day free quota: unusable for this project (D-012).
    blocked_models: tuple[str, ...] = (
        "gemini-3.8-flash",
        "gemini-3.6-flash",
        "gemini-3-flash",
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
    )

    # Shadow cost: paid-tier USD per 1M tokens, logged even though the free tier is $0.
    # Source: aistudio.google.com/docs/pricing, read 2026-11-25 (gemini-3.5-flash-lite).
    shadow_price_input_per_m: float = 0.30
    shadow_price_output_per_m: float = 2.50

    # --- free-tier rate limits per model: (requests/min, input tokens/min, requests/day) ---
    # From the owner's AI Studio rate-limit page, 2026-11-25 (D-021). Limits are per project;
    # requests/day resets at midnight Pacific time.
    model_limits: dict[str, tuple[int, int, int]] = Field(
        default_factory=lambda: {
            "gemini-3.5-flash-lite": (15, 250_000, 500),
            "gemma-4-26b-a4b-it": (30, 16_000, 14_400),
            "gemma-4-31b-it": (30, 16_000, 14_400),
        }
    )
    # The limiter allows max(1, rpm - margin) requests/minute, to stay below Google's limit
    # instead of exactly on it (D-041: a 429 at the 16th request in 60.003 s, limit 15).
    rate_limit_margin: int = 3
    daily_budget_fraction: float = 0.9  # stop at 90% of requests/day (450 of 500)
    max_llm_concurrency: int = 2
    max_llm_retries: int = 3  # retries per call (4 attempts); every attempt counts as a request
    backoff_base_seconds: float = 4.0
    # Circuit breaker: after a call exhausts its retries, refuse calls to that model for this
    # long without sending anything, so an outage can't drain the daily quota (D-026).
    circuit_cooldown_seconds: float = 300.0
    backoff_max_seconds: float = 60.0
    llm_timeout_seconds: float = 60.0
    # One row per request sent (and per breaker/budget block) in llm_attempts (D-036).
    llm_attempt_log_enabled: bool = True

    # --- embeddings (local) ---
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_max_tokens: int = 512  # model limit; chunks must fit (decision D-003)

    # --- chunking (decision D-003: sized for BGE's 512-token window) ---
    chunk_target_tokens: int = 400  # includes the title/section prefix
    chunk_max_tokens: int = 480  # hard limit; leaves room for [CLS]/[SEP] under 512
    chunk_overlap_ratio: float = 0.12
    pipeline_version: str = "1"

    # --- upload limits ---
    max_file_bytes: int = 50 * 1024 * 1024
    max_pages: int = 400
    max_decompression_ratio: float = 100.0
    max_docs_per_collection: int = 50
    parse_timeout_seconds: float = 120.0
    max_job_attempts: int = 3  # automatic retries per document job

    # --- summaries ---
    max_summary_map_calls: int = 12
    # A failed summary leaves the document ready (searchable) with summary "pending" and is
    # retried automatically (D-034): first after this delay, doubling per attempt, at most 24 h.
    summary_retry_delay_seconds: float = 3600.0
    max_summary_attempts: int = 5  # then "failed": no more automatic retries
    summary_budget_reserve: int = 50  # automatic retries never use the last 50 daily requests

    # --- retrieval ---
    # Defaults = hybrid_kw4_expand_budget: the Phase 3 winner (D-046) with a keyword pool
    # of 4 (D-047). The Phase 2 baseline pins its own settings (eval/baseline_run.py
    # BASELINE_RETRIEVAL).
    retrieval_mode: Literal["vector", "keyword", "hybrid"] = "hybrid"
    hybrid_candidates: int = 25  # rerank pool (spec: 20 to 30)
    fts_candidates: int = 4  # keyword pool in hybrid = final k - 1 (D-047)
    rerank_keep: int = 5  # spec: keep 4 to 6
    rrf_k: int = 60
    reranker: Literal["cross_encoder", "none"] = "none"  # tried and rejected (D-046)
    reranker_device: str = "cpu"  # explicit, so timings repeat
    reranker_max_tokens: int = 512  # bge-reranker-base window (D-003); longer pairs are cut
    reranker_text: Literal["text", "embed_text"] = "text"  # body, or title + section + body
    reranker_model: str = "BAAI/bge-reranker-base"
    neighbor_expansion: bool = True  # add chunk_index ± neighbor_window after the final 5
    neighbor_window: int = 1
    context_budget: bool = True  # trim the context to context_budget_tokens (BGE tokens)
    context_budget_tokens: int = 3000

    # --- Phase 2 baseline (D-037, D-039; owner-approved 2026-11-26) ---
    baseline_top_k: int = 5  # vector-only, no rerank; equals rerank_keep for a fair Phase 3
    baseline_max_failures_per_day: int = 25  # per Pacific day; above this a run won't start
    # D-043 (owner-approved): a 503 skips its question; these end the run
    baseline_max_consecutive_failures: int = 2
    baseline_max_failures_per_run: int = 5

    # --- Self-RAG caps (rule 13; decision D-002) ---
    grading_mode: Literal["batched", "per_chunk"] = "batched"  # decision D-001
    max_rewrites: int = 2
    max_revisions: int = 2  # global per question
    max_web_tries: int = 1
    max_llm_calls_per_question: int = 20
    # Phase 8 (D-075): a whole question stops starting model calls after this many seconds
    question_time_limit_seconds: float = Field(default=180.0, gt=0)
    validate_timeout_seconds: float = Field(default=30.0, gt=0)  # checking one uploaded file
    quick_check_questions: int = Field(default=3, gt=0)  # questions per quick check
    recursion_limit: int = 50  # safety net only
    web_search_enabled: bool = False

    # generate-2 kept but not adopted: D-062 rule failed (T04); generate-3 adopted (D-083)
    generate_prompt: Annotated[Literal[1, 2, 3], _FROM_TEXT] = 3
    issup_prompt: Annotated[Literal[1, 2], _FROM_TEXT] = (
        1  # issup-2 accepts premise corrections; adopted by D-063 rule
    )
    isrel_prompt: Annotated[Literal[1, 2, 3], _FROM_TEXT] = (
        2  # IsREL v2 adds the premise rule (D-060); 1 if the gate fails
    )

    # --- chat history and condensing (Phase 5, D-064) ---
    chat_history_turns: int = Field(default=3, gt=0)  # exchanges the condense step sees
    chat_turn_max_chars: int = Field(default=1000, gt=0)  # each history turn is cut to this
    condense_max_chars: int = Field(default=500, gt=0)  # longer standalone -> "too long"
    max_question_chars: int = Field(default=4000, gt=0)  # the API refuses a longer question
    min_credential_chars: int = Field(default=30, gt=0)  # Gemini keys are 39; shorter is a typo

    # --- overview and comparison paths (stage 4.8, D-060) ---
    max_comparison_targets: int = 4
    comparison_k: int = 3  # chunks kept per comparison sub-question
    overview_sentences_per_doc: int = 5  # collection-level overview
    overview_min_score: float = 0.57  # tuned offline on 12 probes, 12/12 (range 0.56-0.58)
    overview_margin: float = 0.06  # tuned offline (range 0.040-0.080), eval/overview_tune.py

    # --- confidence thresholds per reranker (set from the benchmark in Phase 7) ---
    confidence_strong_score: dict[str, float] = Field(
        default_factory=lambda: {"cross_encoder": 0.5, "none": 0.0}
    )

    # --- on-disk LLM response cache (decision D-004, revised): reruns spend no quota ---
    llm_cache_enabled: bool = True
    # D-069: a separate cache file (Phase 7 runs start empty); None = the usage database
    llm_cache_path: Path | None = None

    # --- tracing ---
    langsmith_enabled: bool = False  # opt-in: sends document text to a third party

    # --- paths ---
    storage_dir: Path = PROJECT_ROOT / "storage"
    # D-066: the daily request counter and the LLM cache stay here when the app's data
    # (storage_dir) moves to /appdata, so one counter covers every run.
    usage_db_path: Path = PROJECT_ROOT / "storage" / "llm.sqlite"
    corpus_dir: Path = PROJECT_ROOT / "eval" / "corpus"
    golden_path: Path = PROJECT_ROOT / "eval" / "golden.jsonl"

    @model_validator(mode="after")
    def _check_models(self) -> Settings:
        for field in ROLE_MODEL_FIELDS:
            model = getattr(self, field)
            if model in self.blocked_models:
                raise ValueError(f"{field}={model} is blocked (20 requests/day free quota)")
            if model not in self.model_limits:
                raise ValueError(f"{field}={model} has no entry in model_limits")
        smallest_rpm = min(rpm for rpm, _, _ in self.model_limits.values())
        if not 0 <= self.rate_limit_margin < smallest_rpm:
            raise ValueError(
                f"rate_limit_margin={self.rate_limit_margin} must be 0 or more and below "
                f"the smallest rpm in model_limits ({smallest_rpm})"
            )
        if not self.chunk_target_tokens <= self.chunk_max_tokens < self.embedding_max_tokens:
            raise ValueError("need chunk_target_tokens <= chunk_max_tokens < embedding_max_tokens")
        return self


ROLE_MODEL_FIELDS = (
    "analyze_model",
    "isrel_model",
    "generator_model",
    "issup_model",
    "isuse_model",
    "rewrite_model",
    "splitter_model",
    "condense_model",
    "summarizer_model",
    "judge_model",
)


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
