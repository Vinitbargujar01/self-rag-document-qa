# Decisions

Every spec change or design choice, with the reason. "Approved" means the owner approved it
(plan approval of 2026-11-25 accepted the defaults for Q1 to Q3). docs/SPEC.md stays verbatim;
amendments live here.

## Spec amendments (approved 2026-11-25 with the plan)

| ID | Decision | Why |
|----|----------|-----|
| D-001 | IsREL has two modes: `batched` (one call returns one decision per chunk) and `per_chunk` (parallel, concurrency 2). Default `batched` until the benchmark compares them. Amends rule 12. | Free-tier RPM: per-chunk grading costs 6 calls per pass. |
| D-002 | `max_revisions` is global per question (not per pass). `MAX_LLM_CALLS_PER_QUESTION = 20`. | Bounds the worst case to about 26 calls before the cap; the typical path is 5 to 10. |
| D-003 | **Spec change (approved 2026-11-25, refined).** Chunks target 400 BGE tokens including the title/section prefix, hard maximum 480 (room for [CLS]/[SEP] under 512), 12% overlap (about 48 tokens), counted with BGE's own tokenizer. Replaces "500 to 1000 tokens". Test: `test_no_chunk_exceeds_embedding_limit` (Phase 1). | BGE-small and bge-reranker-base silently truncate input at 512 tokens. |
| D-004 | **Revised 2026-11-25.** An on-disk SQLite LLM-response cache, on by default everywhere. Key = sha256(model, messages, temperature, output schema JSON, prompt version). | At temperature 0 the same inputs give the same output; reruns must spend no quota. |
| D-007 | Rule 11 reads: every document-derived statement carries a verified citation; chat answers name their database source; not-found answers say what was searched. | Chat and not-found answers have nothing to cite. |
| D-008 | Confidence score thresholds are stored per reranker. | Scores from different rerankers aren't comparable. |
| D-009 | Extra state fields: `doc_ids`, `verified_statements`, `rerank_scores`, `confidence`, `citations`, `chat_history` (Phase 5), `comparison_targets`. | Needed by the document filter, the fallback, confidence, and comparison. |
| D-010 | Per-pass fields (reset by `rewrite_question`): docs, relevant_docs, statements, answer, issup, unsupported_claims, isuse, use_reason, rerank_scores. Global: question, retrieval_query, collection_id, owner_id, doc_ids, intent, rewrite_tries, revise_tries, llm_calls, verified_statements, trace. | Rule 9. |
| D-011 | Quote matching (rule 17) is an exact substring check on normalized text: NFKC, curly quotes and dashes made straight, soft hyphens removed, hyphenated line breaks joined, whitespace collapsed, casefold. No fuzzy matching. `app/textnorm.py`. | PDF extraction noise causes false failures. |
| D-013 | Web search: no (inputs). Phase 4.9 ships only a disabled, tested interface. | Inputs say "Web search fallback: no". |
| D-014 | Deleting a document keeps past chats; their citations are marked "document deleted". | Chat history stays readable. |

## Phase 0 choices

| ID | Decision | Why |
|----|----------|-----|
| D-005 | *Superseded by D-019.* (Was: DOCX page = explicit page breaks + 1; TXT/MD = page 1.) | |
| D-012 | **Revised 2026-11-25 (owner).** Every LLM role (analyze, generator, IsSUP, IsUSE, rewrite, summarizer, judge) uses `gemini-3.5-flash-lite`; IsREL pending D-023. Models with a 20 requests/day free quota (gemini-3.8-flash, 3.6-flash, 3-flash, 2.5-flash, 2.5-flash-lite) are in `blocked_models` and rejected by the config validator. Shadow price $0.30/$2.50 per 1M tokens. | The owner's rate-limit page: 3.8/3.6 Flash allow only 20 requests/day. |
| D-015 | uv project without packaging (`package = false`), code in `app/`. The key is loaded with `uv run --env-file .env` (no python-dotenv). | No extra dependency; the key comes only from the environment. |
| D-016 | Facts are stored as JSON, not YAML. | No new direct dependency. |
| D-017 | SPEC.md integrity is a SHA-256 in docs/SPEC.sha256, checked by `scripts/check_spec.py` and a test. | Makes "never change the spec silently" checkable. |
| D-018 | `print` is banned in `app/` by ruff rule T20; scripts and eval may print. | Coding style: logging, not print. |

## Added 2026-11-25 (approved with the Phase 0 wrap-up plan)

| ID | Decision | Why |
|----|----------|-----|
| D-019 | **Spec change to "[file, p.N]".** Citation locator by format: PDF `[file, p.N]` (section in metadata); DOCX `[file, § Heading > Subheading]`; MD `[file, § Heading]`; TXT `[file, lines 12–13]`. A benchmark hit = same file and same page (PDF), same section (DOCX/MD), or overlapping lines (TXT). DOCX page-break indexes are kept internally only. | Word pages depend on layout; MD/TXT have no pages. |
| D-020 | **Newer information vs conflict.** If two sources give *dated* values for the same thing: answer with the newest value first, mention the older one as superseded, cite both (tag `newer_info`). If the dates are unknown or not comparable: state both values, pick neither, cite both (tag `conflict`). Corpus: report p.3 says "As of 30 June 2025" for PX-114's 220,000, so the log's 2025-12-15 entry (240,000) is newer (A19, C02, C04 → `newer_info`). Warranty (A18, C01) stays `conflict`. | Owner request; makes the expected behavior testable. |
| D-021 | **Rate limiting.** Per-model sliding-window limiters for requests/minute and *input* tokens/minute, plus a persistent daily request counter (Pacific-time day) that stops at `daily_budget_fraction` (0.9) of requests/day. Limits from the owner's AI Studio page: flash-lite 15 / 250K / 500; gemma-4-26b-a4b-it and gemma-4-31b-it 30 / 16K / 14,400. Units verified at aistudio.google.com/docs/rate-limits: "Tokens per minute (input)"; RPD resets at midnight Pacific; limits are per project. | Free-tier limits. |
| D-022 | **Judge model (pending the 4.2 test).** Judge = `gemma-4-31b-it` if it passes the structured-output check; otherwise flash-lite, reported as "self-judged" (a recorded deviation from "judge different from generator"). | The owner's model rule makes judge = generator. |
| D-023 | **IsREL experiment (stage 4.2).** (a) List-wise flash-lite, one call per question, vs (b) per-chunk `gemma-4-26b-a4b-it` (thinking minimal). Report accuracy, requests, tokens and time. (a) is the default and fallback; (b) is adopted only if it wins and parses ≥95% of the time. | Owner request; Gemma's 16K TPM and its structured output are unknowns. |
| D-024 | **Rubrics.** Golden questions may carry a `rubric`. C06: 2 pts Corvel batch ↔ supplier risk; 2 pts outage/G-2 ↔ CEO letter setback; 1 pt cites both documents with valid locators; 1 pt nothing beyond the documents; penalty (fail) for an invented causal link. Pass ≥ 4/6 with no penalty. *Added 2026-11-26:* AMB01 has a rubric too: accept either a clarifying question (which plant?) or an answer covering both plants; pass at 3 of 4 with no penalty (fail: answers for one plant without calling the question ambiguous). | Multi-fact synthesis can't be scored by exact match. |
| D-025 | **Request budget per phase** (flash-lite, 450/day): P0 0; P1 ≤40; P2 ≤220; P3 0; P4 ~400 + ~75 Gemma over ≥2 days; P5 ~80; P6 ~60; P7 ~2,000 generation + ~1,150 judge over 7–8 days (days 1–2 Self-RAG full, 3–4 vector-only, 5–6 ablations, 7–8 RAGAS); P8 ~50; P9 ~10. | Spread work under the daily limit; the cache makes reruns free. |

## Phase 1 (2026-11-25)

| ID | Decision | Why |
|----|----------|-----|
| D-026 | **Fewer retries plus a circuit breaker.** `max_llm_retries` 5 → 3, backoff base 4 s. After a call exhausts its retries, calls to that model are refused for `circuit_cooldown_seconds` (300 s) without sending anything (`ProviderUnavailableError`). Every attempt counts as a request. | The first live run hit Gemini 503 "high demand" and spent most of its requests on failed retries. *Corrected 2026-11-26:* per-run counts (previously "23 of 26", then "4") are UNVERIFIED; the records hold only daily totals (35 requests on 2026-11-25 PT, `usage`). |
| D-027 | **`gemini-3.5-flash-lite` ignores `temperature`** (the SDK warns "uses fixed sampling defaults"). Outputs aren't guaranteed deterministic; reproducibility comes from the response cache (D-004). The temperature setting stays at 0 for models that honor it. | Observed in the first live run. |
| D-028 | **Storage layout.** One SQLite file `storage/app.sqlite` (records, FTS5, summaries, jobs; later chats) with owner_id and collection_id on every row. One Chroma collection per app collection under `storage/chroma`. LLM usage and the cache in `storage/llm.sqlite`. Files as `storage/files/<owner>/<collection>/<uuid>`. Chroma telemetry is off, and Chroma's own embedding function is disabled (it would download a model). | "Storage per collection" met by scoping; simpler backups and deletes. |
| D-029 | **Chunks never cross a page (PDF) or a section**, so each chunk has exactly one locator. TXT/MD chunks keep exact line ranges. Overlap is token-based (12% of the target, about 48 tokens) within a page/section. | Exact citations (D-019); a quote's locator is known from its chunk. |
| D-030 | **Summary locators are generic.** Summary sentences store `locators` (page / section / lines) instead of only pages; code drops any tag the model wasn't shown. | Generalizes "keeps the pages" to D-019. |
| D-031 | **Job steps:** pending → chunked → embedded → indexed → summarized. Each step is idempotent and saved; a failure leaves the document `failed` with its error, and a retry resumes from the last saved step. At most `max_job_attempts` (3) automatic attempts. `recover()` requeues jobs left `running` by a crash. | Rule 10, safe retry after a crash. |
| D-032 | **Upload validation:** PDF must open and must not be encrypted; DOCX zip must contain `[Content_Types].xml` and `word/document.xml`, with a declared-uncompressed-size ratio ≤ 100× and ≤ 500 MB; TXT/MD must be UTF-8 without NUL bytes; known executable/image headers are rejected. The extension only chooses MD vs TXT; a mismatch is noted in the report. | Content, not extension. |
| D-033 | **Parsing runs in a spawned subprocess** that is killed after `parse_timeout_seconds`. | A hostile or broken file can't hang the worker. |
| D-034 | **Owner decision 2026-11-25: a failed summary doesn't fail the document.** After indexing, the document is `ready` (searchable) with `summary_status` = pending / done / failed / skipped. Automatic retry (`run_due_summaries`, run by every `process_pending`): first after 1 h, doubling per attempt, at most 24 h; after 5 failed attempts the status is `failed` (manual `retry_summary` only). Retries run only if the daily budget can cover the estimated calls and still keep a reserve of 50 requests; otherwise they wait for the next Pacific midnight. "Not now" outcomes (budget, open circuit) send nothing, don't count as attempts, and stop the retry loop. Existing databases are migrated on open: indexed-but-failed documents become ready + pending, retried no sooner than 1 h after the failure. | Chunks, vectors and keyword rows are already usable; the summary is only needed for overview questions. |
| D-035 | **Keep Google's error text.** When a call gives up, `RateLimitedError` carries the provider's status and message (`HTTP 503 UNAVAILABLE: <message>`; also in `.provider_error`), found by walking the exception's cause chain (LangChain wraps the SDK error). It goes into the stored `summary_error` and the backoff log line, truncated to 300 characters. | With retries at 0, the stored error only said "rate limited or overloaded", so 429 (our quota) couldn't be told apart from 503 (Google overloaded). |
| D-036 | **Per-attempt LLM log** (2026-11-26, owner-approved). Table `llm_attempts` in `storage/llm.sqlite`: one row per request sent (`ok` or `failed`; attempt number and `call_id` grouping a call's retries; UTC and PT time; model; label such as `summary map`, `summary reduce`, `control`; output mode; input characters; provider tokens; HTTP status; Google's error text ≤ 300 chars; duration in ms), plus one `sent=0` row with `blocked` = `circuit` or `budget` for a call refused before sending. Cache hits write no row. Observational only: `usage` stays the request counter and the budget's source of truth; check order, retries and the breaker are unchanged; writes are best-effort and can't change a call. Switch: `llm_attempt_log_enabled` (default on). No backfill. Shown by `scripts/usage.py --attempts`. Tests: `tests/unit/test_llm_attempts.py`. | The 2026-11-26 offline analysis couldn't separate random overload from request-specific failure: only daily totals, the last error per document and cached successes were stored. |

## Phase 2 (2026-11-26; owner answers given in chat; not yet implemented)

| ID | Decision | Why |
|----|----------|-----|
| D-037 | **Baseline definition and read-only index access.** Vector-only retrieval of `baseline_top_k` = 5 chunks (owner-approved; inside SPEC's "keep 4 to 6"), then one generator call (`baseline-gen-1`) with structured output {answer, citations [chunk_id, quote], not_found}. No grading, verification, rewriting or fallback. The prompt may say when the context does not answer; nothing about premises or verification. Follow-ups: history goes into the prompt; retrieval uses only the last question (rule 1; condensing is Phase 5); an offline diagnostic also reports hit@5 for "previous user turn + question" (0 requests). Locators come from chunk records, never from the model. **Index:** SQLite is opened with `mode=ro&immutable=1` (refused if `app.sqlite-wal` is not empty), never through the `Database` class, whose migrations write. Vectors are the real Phase 1 vectors: `storage/chroma` is copied to a temp folder outside storage (2026-11-26: 59 vectors of 384 dimensions, 548 KB; 59 chunks in SQLite) and Chroma is opened only on the copy. Chunks are never re-embedded; only the question is embedded, with the collection's own embedding model (a mismatch is refused). A fingerprint of the original storage (all files except `llm.sqlite*`, which every LLM call writes) must be equal before and after. The baseline never ingests and never calls `process_pending`, `recover` or `run_due_summaries`. | The owner wants the Phase 1 index reused and provably unchanged, with the pending report summary untouched (D-034). |
| D-038 | **Baseline scoring.** Deterministic, 0 requests: retrieval hit@1/3/5, MRR and "all facts @5" for the 75 questions with facts (83 − 8 unanswerable); refusal accuracy from `not_found` vs `should_refuse` (9 should refuse: U01–U07, S01, T02; 74 should answer); citation validity (chunk in context and quote found in code, D-011); latency p50/p95 from the latency stored with each answer in `eval/results/baseline_answers.jsonl`; an answer whose latency is unknown (cache hit without a results row) is recorded as null, left out of p50/p95, and the number left out is reported. Correctness: one judge call per answer (`judge-1`), flash-lite, labeled **self-judged** (a recorded deviation from "judge different from generator", see D-022). The judge sees the question, expected answer, expected behavior and rubric (C06, AMB01) and the answer, never the documents. **Pass rule (owner-approved 2026-11-26):** unanswerable → `not_found` decides; trap → verdict `correct` **and** `premise_rejected` true (`partial` never passes; partial counts are reported separately per type); `not_found` never decides a trap and only feeds refusal accuracy (so T02 can pass and still count as a missed refusal); every other type → verdict `correct`. The judge also scores unanswerable questions; its verdict is recorded, and every case where the judge says `incorrect` while `not_found` is true is listed for the owner (the flag still decides the pass). The owner hand-checks 15 verdicts (all 7 traps plus 8 across the other types) and the agreement rate is reported with a small-sample caveat. RAGAS waits for Phase 7 (D-025). | `expected_answer`s are free text; refusal and citations can be checked in code. |
| D-039 | **Baseline runner safety.** Live stages need `--max-requests` and `SELFRAG_MAX_LLM_RETRIES=0` (refused otherwise). The cap counts requests sent, failed attempts included; cache hits are free. Every failure ends the run, and the owner decides each rerun. Failures go to `eval/results/baseline_failures.jsonl`; a run refuses to start when more than `baseline_max_failures_per_day` = 10 (owner-approved) are recorded for the current Pacific day. A summary guard snapshots every document's `summary_*` fields before the run and after each question and stops on any change. Resume order: the results file first (no call at all), the cache second. `--dry-run` prints how many questions are already answered, cached, and to send (expected before the full generate run: 5 already answered, 78 to send). After every live command the attempt log is printed (`usage.py --attempts`). Budget: 5 + 5 staged + 78 + 78 full = 166 requests, under 220 (D-025). | Free-tier outages (D-026, D-034 to D-036): never retry into a 503, and spend nothing twice. |

## Design rule tracker

| Rule | Test (planned location) | Phase |
|------|-------------------------|-------|
| 1 question vs retrieval_query | tests/unit/graph/test_state.py | 4.1 |
| 2 zero relevant → rewrite | tests/unit/graph/test_routing.py | 4.7 |
| 3 never show unverified as verified | tests/unit/graph/test_fallback.py | 4.7 |
| 4 web capped/off/labeled | tests/unit/graph/test_web.py | 4.9 |
| 5 revision targets unsupported_claims | tests/unit/graph/test_revise.py | 4.5 |
| 6 no test words in grader prompts | tests/unit/test_prompts.py | 4.2 |
| 7 schema descriptions match prompts | tests/unit/test_prompts.py | 4.2 |
| 8 generation prompt rules + template test | tests/unit/test_prompts.py | 4.3 |
| 9 per-pass/global state; rewriter input | tests/unit/graph/test_rewrite.py | 4.7 |
| 10 persistent, idempotent ingestion | tests/integration/test_ingest.py ✅ | 1 |
| 11 citations (as amended, D-007) | tests/unit/graph/test_answer_format.py | 4.3 |
| 12 parallel grading (D-001) | tests/unit/graph/test_grading.py | 4.2 |
| 13 caps | tests/unit/graph/test_routing.py; tests/unit/test_config.py ✅ | 0 / 4.7 |
| 14 no domain words; optional state | tests/unit/test_no_domain_words.py | 4.1 |
| 15 loose relevance, strict support | grader JSONL accuracy | 4.2 / 4.4 |
| 16 configurable grader / IsSUP model | tests/unit/test_config.py ✅ (env override) | 0 / 4.4 |
| 17 citations verified in code | tests/unit/test_textnorm.py ✅ (matcher); test_issup.py | 0 / 4.4 |
| 18 own overview/comparison paths | tests/unit/graph/test_paths.py | 4.8 |
| 19 injection is data | tests/security/test_injection.py | 4.4 / 8 |
| 20 owner isolation | tests/security/test_isolation.py ✅ (mutation-checked) | 1 |
| 21 delete leaves nothing | tests/security/test_delete.py ✅ | 1 |
| 22 grader accuracy | tests/graders/*.jsonl + live run | 4.2 to 4.6 |

Phase 2 baseline tests (written 2026-11-26, failing until the code exists; not ticked): rule 1 `tests/unit/test_baseline.py` (follow-up retrieval); rule 8 and 14 `tests/unit/test_baseline_prompts.py`; rule 11 and 17 `tests/unit/test_baseline.py` (citations, locators); rule 19 `test_baseline.py` and `test_baseline_prompts.py` (document text as data); rule 20 `tests/security/test_isolation.py::test_baseline_retrieval_never_returns_other_owner_chunks`.
