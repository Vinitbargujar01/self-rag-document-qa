# Progress

Read [SPEC.md](SPEC.md) and this file at the start of every session. Decisions: [decisions.md](decisions.md). Phase reports: [learning/](learning/).
Evidence for each claim is in parentheses. Audit run on 2026-11-25 (PT).

## RESUME HERE
- **Phase 1 is merged into `main`** (merge commit `27b7413`, `--no-ff`, 2026-11-26; `main` was `8b92a78`). Branch commits: `e97747d` (WIP), `42a80b7` (permissions, CLAUDE.md), `bf95463` (complete except the report summary) (`git log --graph`). Not pushed.
- State: all 5 documents ready (searchable). Summaries: 4 done, **report pending** (`sqlite documents`).
- 2026-11-26, live (all retries 0; evidence: `usage.py --attempts`, `eval/results/diagnose_summary.json`):
  - 14:02 local, diagnostic, 4 requests: control OK; report map json_schema 503; report map function_calling OK (not stored); handbook reduce function_calling 503.
  - 16:29 local (02:59 PT), `retry_summaries.py`, 2 requests: **handbook reduce json_schema OK** (1,845 chars, 530/384 tokens, 4,794 ms; summary done, 8 sentences); **report map json_schema 503** (3,342 chars, 2,102 ms).
  - 16:34 local (03:04 PT), live smoke test, 2 requests: **2 passed** (`pytest -m live tests/live -x`).
- Report error (sqlite `summary_error`): `RateLimitedError: gemini-3.5-flash-lite: HTTP 503 UNAVAILABLE: This model is currently experiencing high demand. Spikes in demand are usually temporary. Please try again later. (gave up after 1 attempts; pausing calls for 300 s)`
- Evidence: the two calls show opposite mode patterns (handbook: function_calling 503, json_schema OK; report: json_schema 503 twice, function_calling OK once), 3 samples each. That fits random overload but proves nothing about mode or request; UNVERIFIED.
- Requests: 35 on 2026-11-25, 8 on 2026-11-26, **43 in Phase 1** vs the estimate of 40 (`usage.py --all`). Failed attempts recorded: 3 of the 8 on 2026-11-26; 2026-11-25 has no per-attempt record (35 requests, 6 recorded successes in `llm_cache`).
- Owner decisions 2026-11-26: no more live retries today; the report summary stays pending (acceptable until stage 4.8) and **must not be retried by any run until the owner says so**.
- **Data change (ignored `/storage`, not in git), 2026-11-26:** `documents.summary_next_at` for `velmora_annual_report_2025.pdf` moved by a local sqlite UPDATE from 1795694361.2 (2026-11-26 17:29:21 local) to 1795766460 (2026-11-27 13:31 local = 00:01 PT). Before that time no run retries it automatically. **After it, an `ingest_demo.py` run would retry it**, and `retry_summaries.py` ignores the schedule at any time, so don't run either until the owner says so.
- Next: plan Phase 2 (baseline) on a new branch `phase-2-baseline`, in plan mode, with a request estimate (≤ 220, D-025) (section G).

## Phase 0 – Setup — done, on main (2026-11-25)
- Built the scaffold, config, spec with its hash check, decisions D-001 to D-025, the corpus and the golden set. Checkpoints: 3 of 3 correct (reported by user).

## Phase 1 – Ingestion (2026-11-25 to 2026-11-26) — done, merged into main (`27b7413`), except the report summary (pending)
- Checkpoints: 3 of 3 correct (2026-11-26; answers in [learning/phase-1.md](learning/phase-1.md)).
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

### D. Open problems and hypotheses (updated 2026-11-26)
1. The report summary is pending after a 503; the handbook summary is done (2026-11-26 02:59 PT, json_schema) (sqlite `documents`). Its next automatic retry is deferred to 2026-11-27 13:31 local (see RESUME HERE).
2. Why the two calls failed: the evidence fits random overload. Per call, the output modes show opposite patterns (handbook: function_calling 503, json_schema OK; report: json_schema 503 twice, function_calling OK once), with 3 samples each, and every recorded failure is `HTTP 503 UNAVAILABLE` "high demand" (`usage.py --attempts`, `diagnose_summary.py` results). A mode or request effect is not ruled out: UNVERIFIED.
3. ~~Live smoke test~~ passed 2026-11-26 03:04 PT, 2 of 2 (`pytest -m live tests/live -x`).
4. Requests: 43 recorded in Phase 1 (35 on 2026-11-25, 8 on 2026-11-26) vs the estimate of 40. 2026-11-25 has no per-attempt record; from 2026-11-26 on, every attempt is in `llm_attempts` (D-036).

### E. Owner decisions (reported by user)
- A document whose summary fails stays ready and searchable, with the summary pending (implemented as D-034).
- 2026-11-25: no more retries that day; a 2–4 request diagnostic the next day.
- 2026-11-26: a pending summary is acceptable until stage 4.8. The smoke test rule ("only after both summaries succeed") was relaxed once the handbook succeeded. No more live retries on 2026-11-26; the report summary is retried only when the owner says so.

### F. Benchmark
- Checked against copies of the real files by the user's Claude chat assistant, not by the user: 71 questions, 84 facts, no errors found; the user relayed the result.
- Known coverage gaps: report p.5 and other unused facts (the list is coming from the user).
- Never open corpus files in an editor: the VS Code text editor rewrote the handbook PDF once (the restore from `storage/files` was an earlier session; UNVERIFIED here, but all corpus hashes now match: `shasum -c`).

### G. Next, in order
1. ~~Diagnostic~~ done 2026-11-26 14:02 local (4 requests).
2. ~~Checkpoint commits~~ `e97747d`, `42a80b7`, `bf95463` on `phase-1-ingestion`.
3. ~~Summary retry~~ done 16:29 local (2 requests): handbook done, report pending (503).
4. ~~Live smoke test~~ done 16:34 local (2 requests): 2 passed.
5. ~~Phase 1 approved~~ by the owner 2026-11-26; checkpoints 3 of 3 correct.
6. ~~Merged~~ into `main` with `--no-ff`: merge commit `27b7413` (not pushed).
7. Plan Phase 2 (baseline) in plan mode, with a request estimate (≤ 220, D-025).
8. The report summary: retry only when the owner says so (by stage 4.8 at the latest).

### H. Traps and rules
- There are two folders named storage: `app/storage/` is code (tracked); `/storage/` at the root is runtime data (ignored).
- Show the staged files before every commit. Never stage `.env`, `.vscode`, `.venv`, `/storage`, `.pytest_cache` or `.ruff_cache`.
- One phase at a time; stop for approval at the end of each phase. Estimate the cost before any paid or large job.
- Live commands need `--env-file .env`. Never read or print `.env`. Offline tests: `HF_HUB_OFFLINE=1 uv run pytest -q`.
- `retry_summaries.py` ignores the retry schedule; any `ingest_demo` run also retries due summaries.
