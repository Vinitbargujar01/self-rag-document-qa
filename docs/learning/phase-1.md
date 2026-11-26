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
HF_HUB_OFFLINE=1 uv run --env-file .env python scripts/ingest_demo.py eval/corpus   # live (summaries)
uv run python scripts/usage.py [--all] [--attempts]                                  # requests, attempt log
HF_HUB_OFFLINE=1 SELFRAG_MAX_LLM_RETRIES=0 uv run --env-file .env pytest -m live tests/live -x   # live smoke (max 2)
```

## (d) Test and lint output
```
2026-11-26, final (HF_HUB_OFFLINE=1 uv run pytest -q; ruff; check_spec.py):
368 passed, 2 deselected in 40.83s      (2 deselected = the opt-in live tests)
All checks passed! / 65 files already formatted
OK: SPEC.md matches the approved version (b7ded423d5e7...)
Live smoke test (2026-11-26 03:04 PT): 2 passed in 2.75s
```

## Acceptance criteria
| # | Criterion | Result |
|---|---|---|
| 1 | offline tests pass | ✅ 368 passed |
| 2 | lint clean | ✅ |
| 3 | 5 documents `ready`, image-only page reported | ✅ after D-034: all 5 are ready (searchable); p.39 is reported. 4 of 5 summaries done (handbook done 2026-11-26); ⏳ the report summary is pending after a 503 (owner: acceptable until stage 4.8). |
| 4 | rerun: duplicates skipped, 0 requests | ⚠️ "5 duplicates skipped" ✅. Reruns also retried the 2 pending summaries; how many requests each rerun spent is UNVERIFIED (no per-run records before D-036). |
| 5 | Phase 1 requests ≤ 40 | ⚠️ 43 recorded: 35 on 2026-11-25 + 8 on 2026-11-26 (`usage.py --all`); 3 over the estimate, all on 2026-11-26 diagnosis and retries the estimate didn't plan for. Each day stayed far under 450. |
| 6 | live smoke test | ✅ 2 passed (2026-11-26; owner relaxed the "both summaries first" rule after the handbook succeeded) |

**Gemini requests used in Phase 1 (recorded):** 35 on 2026-11-25 PT and 8 on 2026-11-26 PT, **43 in total** vs the estimate of 40 (`usage.py --all`).
- 2026-11-26, every attempt recorded (`diagnose_summary.json` for the 4 diagnostic requests, `llm_attempts` for the other 4): 5 OK, **3 failed**, all `HTTP 503 UNAVAILABLE` "high demand".

  | time (PT) | call | mode | chars | outcome | ms |
  |---|---|---|---|---|---|
  | 00:32 | control | json_schema | 48 | ok | – |
  | 00:32 | report map | json_schema | 3,342 | 503 | – |
  | 00:32 | report map | function_calling | 3,342 | ok (not stored) | – |
  | 00:32 | handbook reduce | function_calling | 1,845 | 503 | – |
  | 02:59 | handbook reduce | json_schema | 1,845 | **ok → summary done** | 4,794 |
  | 02:59 | report map | json_schema | 3,342 | 503 | 2,102 |
  | 03:04 | smoke test ×2 | json_schema | 73, 34 | ok, ok | 1,712, 1,015 |

  The diagnostic rows have no per-attempt durations (the JSON stores call seconds only: 3.3, 1.1, 1.5, 3.6 s).
- The report summary is still pending: `HTTP 503 UNAVAILABLE: This model is currently experiencing high demand. Spikes in demand are usually temporary. Please try again later.`
- Evidence: the two calls show opposite mode patterns (handbook: function_calling failed, json_schema worked; report: json_schema failed twice, function_calling worked once). Three samples per call fit random overload but don't prove it, and don't prove a mode or request effect either: UNVERIFIED.
- 2026-11-25 has no per-attempt record: 35 requests and 6 recorded successes (DOCX, MD and TXT summaries plus the handbook's 3 map batches, 6 rows in `llm_cache`).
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
1. `sqlite3 storage/app.sqlite "select file_name,status,summary_status,summary_error from documents"` shows 5 ready documents, 4 summaries done and the report pending with its 503 text.
2. Read the summary samples printed by ingest_demo. Do the sections they cite look right?
3. `docs/benchmark_review.md` lists the 19 new questions, the C06 rubric and the `newer_info` behavior.
4. Don't open corpus files with an app that may re-save them. Something modified the handbook PDF at 21:31 and corrupted it. I restored it from the ingested copy (hashes now match), and the new manifest test will flag any future change.

## (g) Checkpoint questions, with the owner's answers (2026-11-26): 3 of 3 correct
1. Chunk ids are a hash of (document id, index, text) instead of random. What would go wrong during a crash-and-resume if they were random?
   - **Answer (correct):** If chunk ids were random, a resume after a crash would add the same text again under new ids. Search would return duplicate hits, deletes would miss the old rows, and the vector store and keyword index could drift apart. A deterministic id (hash of document id, index and text) makes re-running a step an overwrite.
2. Page 39 of the handbook looks readable to a person, but the parser returns no text for it. Why, and how should the app answer a question whose answer is only on that page?
   - **Answer (correct):** The parser reads the PDF's text layer. Page 39 is only pixels, so there is no text to extract and no chunk exists for it. The app should say the answer isn't in the extractable text, name the image-only page, and say OCR is off.
3. During the 503 outage, why does a circuit breaker protect the daily quota better than retrying each call more patiently? And why do we count failed attempts as requests?
   - **Answer (correct):** Patient per-call retries keep spending quota on a service that is down. The breaker stops after one call exhausts its retries and refuses the following calls without sending anything. We count failed attempts as requests because we can't see Google's counter, so the only safe assumption is that every request sent counts.
