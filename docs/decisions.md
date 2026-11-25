# Decisions

Every spec change or design choice, with the reason. "Approved" means the owner approved it
(plan approval of 2026-11-25 accepted the defaults for Q1 to Q3). docs/SPEC.md stays verbatim;
amendments live here.

## Spec amendments (approved 2026-11-25 with the plan)

| ID | Decision | Why |
|----|----------|-----|
| D-001 | IsREL has two modes: `batched` (one call returns one decision per chunk) and `per_chunk` (parallel, concurrency 2). Default `batched` until the benchmark compares them. Amends rule 12. | Free-tier RPM: per-chunk grading costs 6 calls per pass. |
| D-002 | `max_revisions` is global per question (not per pass). `MAX_LLM_CALLS_PER_QUESTION = 20`. | Bounds the worst case to about 26 calls before the cap; the typical path is 5 to 10. |
| D-003 | Chunks of about 400 tokens (prefix included), 12% overlap, counted with the embedding model's tokenizer. Amends "500 to 1000 tokens". | BGE-small and bge-reranker-base truncate input at 512 tokens. |
| D-004 | (a) A SQLite LLM-response cache for dev/eval only, off by default, never used for live answers. (b) The RAGAS judge is a different Gemini model (`gemini-3.6-flash`) than the generator, reported as "same family". | Daily free quota vs repeated eval runs; no independent free judge exists. |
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
| D-005 | Page rules: PDF = physical page; DOCX = explicit page breaks + 1 (python-docx has no layout pages); TXT/MD = page 1, located by section path. | DOCX/TXT/MD have no fixed pages. |
| D-012 | Default models (confirmed from aistudio.google.com/docs on 2026-11-25): generator, graders and IsSUP use `gemini-3.8-flash`; the judge uses `gemini-3.6-flash`. The free-tier RPM/RPD for text models isn't published on those pages, so concurrency stays at 2 until we see real limits. Shadow price $0.75/$3.75 per 1M tokens (it doubles on 2027-01-01). | Spec: confirm free model names from Google's docs. |
| D-015 | uv project without packaging (`package = false`), code in `app/`. The key is loaded with `uv run --env-file .env` (no python-dotenv). | No extra dependency; the key comes only from the environment. |
| D-016 | Facts are stored as JSON, not YAML. | No new direct dependency. |
| D-017 | SPEC.md integrity is a SHA-256 in docs/SPEC.sha256, checked by `scripts/check_spec.py` and a test. | Makes "never change the spec silently" checkable. |
| D-018 | `print` is banned in `app/` by ruff rule T20; scripts and eval may print. | Coding style: logging, not print. |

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
