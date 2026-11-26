# Phase 1 report: Ingestion

**Goal:** turn uploaded files into searchable, cited chunks, safely and repeatably.

## (a) What was built
| Module | What it does |
|---|---|
| `app/ingestion/validate.py` | Checks the real file type from its content (PDF / DOCX zip / UTF-8 text). Enforces size, page and zip-bomb limits, rejects encrypted PDFs and disguised executables. |
| `app/ingestion/parse.py` | Turns each file into blocks with locators: PDF page + outline (TOC) headings, with a font-size fallback and tables as markdown; DOCX heading styles and tables; MD headings + lines; TXT lines. Reports pages with no text. Runs in a subprocess that is killed on timeout. |
| `app/ingestion/chunk.py` | Chunks of about 400 BGE tokens (hard max 480, special tokens included) with 12% token overlap and a title/section prefix. Never crosses a page or section. Stable ids. |
| `app/ingestion/embed.py` | Local BGE-small (normalized vectors, query instruction), plus a deterministic fake for tests. |
| `app/ingestion/summarize.py` | Map-reduce summary. Every sentence keeps its locators, and source tags the model wasn't shown are dropped. |
| `app/ingestion/service.py` | Collections (with a settings snapshot and a re-index flag), upload + dedup, the checkpointed job, recovery, background runner, list, parse report, delete. |
| `app/llm.py` | Rate limiter (requests/min + input tokens/min), daily budget (stops at 90%), on-disk cache, backoff and a circuit breaker; wait events for the trace. |
| `app/storage/*` | SQLite (records, FTS5, summaries, jobs), Chroma (one collection per app collection), files under random names. |
| Benchmark | `northbridge_transit_handbook.pdf` (40 pages, a route table on p.4, image-only p.39). Facts 63 → 84, all with format-specific locators. Golden 52 → 71 questions (8 paraphrase, 3 table, 2 arithmetic, 1 ambiguous, 1 scanned, 4 long-document). `newer_info` retags, expected behaviors, the C06 rubric, and a checksum manifest. |

## (b) Why this design
- Chunks never cross pages or sections, so each chunk has exactly one citation locator.
- Token counts use BGE's own tokenizer, so the 512 limit is measured, not guessed.
- Every job step is idempotent and checkpointed, so a crash or an outage only costs a resume.
- The LLM client spends quota only when it has to: cache first, then the budget check, then the limiter, then the breaker.

## (c) How to run
```
uv run python scripts/fetch_models.py                              # once
HF_HUB_OFFLINE=1 uv run pytest -q                                  # offline
uv run --env-file .env python scripts/ingest_demo.py eval/corpus   # live (summaries)
uv run python scripts/usage.py                                     # requests today
uv run --env-file .env pytest -m live tests/live                   # live smoke (2 requests)
```

## (d) Test and lint output
```
343 passed, 2 deselected in 38.47s      (2 deselected = the opt-in live tests)
16 passed (pytest -m security)
All checks passed! / 60 files already formatted
OK: SPEC.md matches the approved version
```

## Acceptance criteria
| # | Criterion | Result |
|---|---|---|
| 1 | offline tests pass | ✅ 343 passed |
| 2 | lint clean | ✅ |
| 3 | 5 documents `ready`, image-only page reported | ✅ after D-034: all 5 are ready (searchable); p.39 is reported. ⏳ 2 PDF summaries pending after Gemini 503s; automatic retry is due from 22:28 (owner: retry tomorrow or ≥ 1 h later). |
| 4 | rerun: duplicates skipped, 0 requests | ⚠️ "5 duplicates skipped" ✅. Reruns also retried the 2 pending summaries; how many requests each rerun spent is UNVERIFIED (no per-run records before D-036). |
| 5 | requests today ≤ 40 | ✅ 35 recorded on 2026-11-25 PT (`usage.py --all`; corrected 2026-11-26 from 34) |
| 6 | live smoke test | ⏳ deferred by the owner until both summaries succeed |

**Gemini requests used in Phase 1 (corrected 2026-11-26 from the records):** 35 on 2026-11-25 PT and 4 on 2026-11-26 PT (the summary diagnostic), 39 in total (`usage.py --all`; estimate ≤ 40).
- Succeeded on 2026-11-25: DOCX, MD and TXT summaries plus the handbook's 3 map batches (6 rows in `llm_cache`). On 2026-11-26: the control call and the report map in function_calling mode (`eval/results/diagnose_summary.json`); the second was not stored.
- `summaries.llm_calls` counts sent requests including failed retries: DOCX 1, MD 2, TXT 3. With one cache row each, that implies 1 failed attempt on the MD call and 2 on the TXT call (status codes not stored).
- The other 26 requests of 2026-11-25 went to the handbook reduce, the report map, or handbook map retries; the split is UNVERIFIED. The earlier figures ("34", "28 failed = 23 + 4 + 4", which adds up to 31) are withdrawn.
- Every failure recorded with a status is `HTTP 503 UNAVAILABLE … high demand` (the 2026-11-26 diagnostic; older stored errors have no code). The statement that "the failing calls were always the same two" is withdrawn: the MD and TXT calls also had failed attempts.
- **Selection effect:** a call that succeeds is cached and never sent again, so every retry run sends only the still-pending calls. Random 503s will therefore always look as if they cluster on those calls. From D-036 on, `llm_attempts` records every attempt so this can be checked.

## Follow-up (owner decision 2)
A failed summary no longer fails the document (D-034): the document is `ready` with summary `pending`, and it is retried automatically with backoff, inside the daily budget and its 50-request reserve. 7 new tests cover this (`tests/integration/test_summary_status.py`), including the migration of an old database. The real database was migrated without any Gemini call.

## (e) Design rules covered
- Rule 10: indexes persist after reopening; re-uploads are skipped; a crash resumes without duplicates.
- Rule 20: owner isolation across vector search, FTS, list, report, summary, delete and upload. A mutation check showed 3 of 4 tests fail if the owner filter is removed.
- Rule 21: delete leaves 0 rows in every table, 0 vectors, and no file.
- Rule 14: prompts contain no domain words.
- Rule 8 (partly): summary prompt templates are tested for formatting.
- Malformed, oversized, zip-bomb, encrypted and disguised uploads are rejected before anything is stored.

## (f) Check by hand
1. `sqlite3 storage/app.sqlite "select file_name,status,error from documents"` shows the 2 failed PDFs and their errors.
2. Read the summary samples printed by ingest_demo. Do the sections they cite look right?
3. `docs/benchmark_review.md` lists the 19 new questions, the C06 rubric and the `newer_info` behavior.
4. Don't open corpus files with an app that may re-save them. Something modified the handbook PDF at 21:31 and corrupted it. I restored it from the ingested copy (hashes now match), and the new manifest test will flag any future change.

## (g) Checkpoint questions (answers withheld)
1. Chunk ids are a hash of (document id, index, text) instead of random. What would go wrong during a crash-and-resume if they were random?
2. Page 39 of the handbook looks readable to a person, but the parser returns no text for it. Why, and how should the app answer a question whose answer is only on that page?
3. During the 503 outage, why does a circuit breaker protect the daily quota better than retrying each call more patiently? And why do we count failed attempts as requests?
