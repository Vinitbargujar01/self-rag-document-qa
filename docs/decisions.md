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
| D-024 | **Rubrics.** Golden questions may carry a `rubric`. C06: 2 pts Corvel batch ↔ supplier risk; 2 pts outage/G-2 ↔ CEO letter setback; 1 pt cites both documents with valid locators; 1 pt nothing beyond the documents; penalty (fail) for an invented causal link. Pass ≥ 4/6 with no penalty. | Multi-fact synthesis can't be scored by exact match. |
| D-025 | **Request budget per phase** (flash-lite, 450/day): P0 0; P1 ≤40; P2 ≤220; P3 0; P4 ~400 + ~75 Gemma over ≥2 days; P5 ~80; P6 ~60; P7 ~2,000 generation + ~1,150 judge over 7–8 days (days 1–2 Self-RAG full, 3–4 vector-only, 5–6 ablations, 7–8 RAGAS); P8 ~50; P9 ~10. | Spread work under the daily limit; the cache makes reruns free. |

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
| 10 persistent, idempotent ingestion | tests/integration/test_ingest.py | 1 |
| 11 citations (as amended, D-007) | tests/unit/graph/test_answer_format.py | 4.3 |
| 12 parallel grading (D-001) | tests/unit/graph/test_grading.py | 4.2 |
| 13 caps | tests/unit/graph/test_routing.py; tests/unit/test_config.py ✅ | 0 / 4.7 |
| 14 no domain words; optional state | tests/unit/test_no_domain_words.py | 4.1 |
| 15 loose relevance, strict support | grader JSONL accuracy | 4.2 / 4.4 |
| 16 configurable grader / IsSUP model | tests/unit/test_config.py ✅ (env override) | 0 / 4.4 |
| 17 citations verified in code | tests/unit/test_textnorm.py ✅ (matcher); test_issup.py | 0 / 4.4 |
| 18 own overview/comparison paths | tests/unit/graph/test_paths.py | 4.8 |
| 19 injection is data | tests/security/test_injection.py | 4.4 / 8 |
| 20 owner isolation | tests/security/test_isolation.py | 1 |
| 21 delete leaves nothing | tests/security/test_delete.py | 1 |
| 22 grader accuracy | tests/graders/*.jsonl + live run | 4.2 to 4.6 |
