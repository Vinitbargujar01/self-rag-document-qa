# Progress

Read [SPEC.md](SPEC.md) and this file at the start of every session. Decisions: [decisions.md](decisions.md). Phase reports: [learning/](learning/).
Evidence for each claim is in parentheses. Audit run on 2026-11-25 (PT).

## RESUME HERE
- Branch `phase-1-ingestion`; `main` = `8b92a78` (Phase 0) (`git branch --show-current`, `git rev-parse --short main`).
- State: Phase 1 is built and all 5 documents are ready (searchable). The handbook and report summaries are still pending. Nothing is committed yet (`sqlite documents`, `git status --porcelain`).
- Done 2026-11-26:
  - Diagnostic G1 at 14:02 local (00:32 PT), 4 of 4 requests (`eval/results/diagnose_summary.json`): 1 control json_schema OK · 2 report map json_schema **503** · 3 report map function_calling OK (5 sentences, not stored: cache off) · 4 handbook reduce function_calling **503**. Every failure: `HTTP 503 UNAVAILABLE … high demand`.
  - Offline analysis of the records: the evidence favours **random overload**. The MD and TXT calls also had failed attempts (`summaries.llm_calls`), and successes are cached and never re-sent, so failures can only show up on the pending calls (selection effect). The output mode and the specific requests as causes are not proven (one sample each).
  - Attempt log D-036: `llm_attempts` table, `scripts/usage.py --attempts`, 15 tests in `tests/unit/test_llm_attempts.py`; 368 passed, 2 live deselected; ruff clean, 65 files formatted; spec hash OK. The real `llm_attempts` table is empty (no request since).
  - Docs corrected: `learning/phase-1.md` and D-026 now give only recorded numbers (35 on 2026-11-25, 4 on 2026-11-26, 39 in total) and mark the rest UNVERIFIED.
- Requests: 4 today (2026-11-26 PT), 39 in total (`usage.py --all`).
- Owner decision 2026-11-26: a pending summary is acceptable until stage 4.8 (overview path).
- Next action, **only when the owner says so** (planned for about 16:15 local): retry both summaries in normal mode with retries 0 and the attempt log on (about 2 requests):
  `HF_HUB_OFFLINE=1 SELFRAG_MAX_LLM_RETRIES=0 uv run --env-file .env python scripts/retry_summaries.py`
  then `uv run python scripts/usage.py --attempts`. If both succeed, continue with G2 (live smoke test, 2 requests); if not, leave them pending on the automatic schedule.

## Phase 0 – Setup — done, on main (2026-11-25)
- Built the scaffold, config, spec with its hash check, decisions D-001 to D-025, the corpus and the golden set. Checkpoints: 3 of 3 correct (reported by user).

## Phase 1 – Ingestion (2026-11-25) — open, not committed
### B. State (audit 2026-11-25)
- **Git:** 48 staged, 9 changed again after staging, 2 untracked (`git status --porcelain`).
  - Untracked: `scripts/retry_summaries.py`, `tests/integration/test_summary_status.py`.
  - Changed after staging: `app/config.py`, `app/ingestion/service.py`, `app/llm.py`, `app/storage/db.py`, `docs/PROGRESS.md`, `docs/decisions.md`, `docs/learning/phase-1.md`, `scripts/ingest_demo.py`, `tests/unit/test_llm.py`.
  - **The staged snapshot is out of date: re-stage everything before committing.**
- **Ignore rules:** `.env`, `.vscode`, `/storage`, `.venv`, `.pytest_cache`, `.ruff_cache` and `__pycache__` are ignored; `app/storage` (the code) is not; no forbidden path is staged (`git check-ignore -v`, `git diff --cached`).
- **Corpus:** 5 files match `MANIFEST.sha256` and the hashes stored at ingest, so re-ingesting creates no duplicates (`shasum -c`, sqlite `documents.sha256`). Against Phase 0, only report p.3 text changed (the dated PX-114 edit, D-020). The manual's text is identical; only its bytes differ, because a rebuilt DOCX gets new zip timestamps (`git diff --stat ef7e1e2`, text comparison).
- **Data:** collection `benchmark`, owner `local` (sqlite `collections`).

  | document | status | summary | attempts | chunks |
  |---|---|---|---|---|
  | halcyon7_user_manual.docx | ready | done | 0 | 5 |
  | lake_orvane_field_notes.md | ready | done | 0 | 6 |
  | northbridge_transit_handbook.pdf | ready | pending | 1 | 41 |
  | px114_maintenance_log.txt | ready | done | 0 | 1 |
  | velmora_annual_report_2025.pdf | ready | pending | 0 | 6 |

  Both pending summaries retry next at 2026-11-26 13:31 local = 00:01 PT (sqlite `documents`).
- **Numbers:** Gemini requests 2026-11-25: 35 of 450, 9 cache hits; Phase 1 estimate was ≤ 40 (`scripts/usage.py --all`). 6 cached responses (sqlite `llm_cache`). 353 passed, 2 live deselected (`HF_HUB_OFFLINE=1 pytest -q`). ruff clean, 63 files formatted (`ruff check`, `ruff format --check`). Spec hash OK (`check_spec.py`). 71 golden questions, 84 facts (`grep -c`, facts.json). `eval/results` holds only the tracked `.gitkeep`; results are ignored (`ls`, `git check-ignore`). `app/api`, `app/graph`, `app/retrieval` and `app/ui` hold only `__init__.py` (`ls`).

### C. Done (details: [learning/phase-1.md](learning/phase-1.md); its test and request counts are a snapshot from before the follow-ups; UNVERIFIED in this audit)
- `ingestion/validate.py`: checks file type by content, plus size, page, zip-bomb, encryption and executable checks.
- `ingestion/parse.py`: PDF/DOCX/MD/TXT → blocks with page, section or line locators; tables; empty pages; subprocess timeout.
- `ingestion/chunk.py`: ~400 BGE tokens (max 480), 12% overlap, prefix, stable ids, never crosses a page or section.
- `ingestion/embed.py`: local BGE-small plus a deterministic fake. `ingestion/summarize.py`: map-reduce with checked locators.
- `ingestion/service.py`: collections, upload + dedup, checkpointed jobs, recovery, summary pending/retry, list, report, delete.
- `llm.py`: RPM/TPM limiter, daily budget, cache, backoff, circuit breaker, Google's error text. `prompts.py`: summary prompts.
- `storage/db.py`, `vectors.py`, `files.py`: SQLite + FTS5 with migrations, Chroma, random file names.
- Scripts: `fetch_models`, `ingest_demo`, `retry_summaries`, `usage`, `build_corpus` + `build_handbook`, `benchmark_sheet`.
- Decisions (one line each; full text in decisions.md):
  - D-019 citation locator per format · D-020 newer info vs conflict · D-021 rate limiting · D-022 judge model (pending the 4.2 test)
  - D-023 IsREL experiment plan · D-024 rubrics (C06) · D-025 request budget per phase · D-026 circuit breaker, 3 retries
  - D-027 flash-lite ignores temperature · D-028 storage layout · D-029 chunks never cross a page or section · D-030 summary locators
  - D-031 job steps and resume · D-032 upload validation rules · D-033 parse subprocess with timeout
  - D-034 failed summary → document ready, summary pending, automatic retry in budget · D-035 keep Google's error text

### D. Open problems and hypotheses
1. The handbook and report summaries are pending, scheduled for the next Pacific midnight (13:31 local) (sqlite `documents`).
2. The same two calls keep failing while other calls succeed: the handbook reduce step and the report's single map call (earlier session; UNVERIFIED in this audit; the 6 cache rows fit 3 finished summaries + 3 cached handbook map batches, but that split is inferred). Hypothesis: something about these requests (perhaps the structured-output mode), not general overload. UNVERIFIED.
   - 2026-11-26 diagnostic: weak evidence either way. The mode switch fixed the report call but not the handbook call; every failure is a 503 "high demand", while the tiny control and one summary call succeeded minutes apart. Not proven to be the output mode.
3. The live smoke test hasn't run (`pytest -m live` was never executed).
4. Failures now store Google's status code and message (D-035, offline tests). The two stored errors predate that fix and lack it (sqlite `summary_error`).

### E. Owner decisions (reported by user)
- A document whose summary fails stays ready and searchable, with the summary pending (implemented as D-034).
- No more retries on 2026-11-25. Tomorrow: a diagnostic of 2–4 requests in a different output mode. The smoke test runs only after both summaries succeed.

### F. Benchmark
- Checked against copies of the real files by the user's Claude chat assistant, not by the user: 71 questions, 84 facts, no errors found; the user relayed the result.
- Known coverage gaps: report p.5 and other unused facts (the list is coming from the user).
- Never open corpus files in an editor: the VS Code text editor rewrote the handbook PDF once (the restore from `storage/files` was an earlier session; UNVERIFIED here, but all corpus hashes now match: `shasum -c`).

### G. Next, in order
1. ~~Diagnostic~~ done 2026-11-26 14:02 local (4 requests; see RESUME HERE).
2. Checkpoint commit on `phase-1-ingestion` (WIP: summaries pending, smoke test not run; see `git log`). Not merged.
3. When the owner says so (about 16:15 local), retry both summaries, about 2 requests:
   `HF_HUB_OFFLINE=1 SELFRAG_MAX_LLM_RETRIES=0 uv run --env-file .env python scripts/retry_summaries.py`, then `uv run python scripts/usage.py --attempts`.
   Still failing → leave them pending (acceptable until stage 4.8).
4. Only if both summaries are done: `uv run --env-file .env pytest -m live tests/live` (2 requests). Stop at the first failure.
5. When the phase is approved: `git checkout main && git merge --no-ff phase-1-ingestion`.
6. Plan Phase 2 (baseline) in plan mode, with a request estimate (≤ 220, D-025).

### H. Traps and rules
- There are two folders named storage: `app/storage/` is code (tracked); `/storage/` at the root is runtime data (ignored).
- Show the staged files before every commit. Never stage `.env`, `.vscode`, `.venv`, `/storage`, `.pytest_cache` or `.ruff_cache`.
- One phase at a time; stop for approval at the end of each phase. Estimate the cost before any paid or large job.
- Live commands need `--env-file .env`. Never read or print `.env`. Offline tests: `HF_HUB_OFFLINE=1 uv run pytest -q`.
- `retry_summaries.py` ignores the retry schedule; any `ingest_demo` run also retries due summaries.
