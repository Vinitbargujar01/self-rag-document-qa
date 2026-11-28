# Phase 6 (API and UI) Implementation Plan

> Approved by the owner 2026-11-29 (plan mode, revision 3; D-066). Executed with
> superpowers:executing-plans + test-driven-development + verification-before-completion;
> superpowers:requesting-code-review once per group; ui-ux-pro-max only in Task 10 when the
> owner names it. Never commit, merge, install or send a Gemini request without the owner's
> direct yes in chat. Before every commit: stage, show `git status --short` and the staged list,
> wait.

**Goal:** a FastAPI server and a Streamlit UI over the existing services; the owner enters or
changes their own Gemini key in the UI (memory only, checked by a model listing, counted per
key), uploads documents and asks questions with streamed traces and verified answers.

**Spec:** docs/SPEC.md (amended by D-066: Budget line, limits line), D-066, D-067, D-064.

## Global constraints
- Offline tests only: `HF_HUB_OFFLINE=1 uv run pytest -q`; fakes from `tests/conftest.py`.
- Lint: `uv run ruff check --no-cache . && uv run ruff format --check .`; spec:
  `uv run python scripts/check_spec.py`.
- Offline commands run with `env -u GOOGLE_API_KEY -u GEMINI_API_KEY`.
- The key never appears in a response, log, trace, `llm_attempts` row, error text, database
  or file. Only the key id (first 16 hex of sha256) is shown or stored.
- Owner id is `settings.default_owner_id`; no request sets it. Every query filters by owner
  (rule 20).
- App data lives in `/appdata/` (ignored); `storage/` is only read (seed copy).
- No new library beyond fastapi, streamlit, uvicorn, httpx. logging, not print, in `app/`.
- Startup sends 0 requests. Every live run is its own owner yes; maxima: 41 (Task 8), 40 + 2
  listings (Task 15).

## Group 6.1: API, keys and streaming (its own approval)

### Task 0: Setup
- Branch `phase-6-api-ui`; docs read; `uv add fastapi streamlit uvicorn httpx`; SPEC.md and
  CLAUDE.md edits; `check_spec.py --update`; D-066, D-067; glossary; `phase-6.md` skeleton;
  this file.
- Expected: imports work; `check_spec.py` OK; full suite and lint green.

### Task 1: Switchable key (`app/llm.py`)
- `ApiKeys` thread-safe holder: `set(key)`, `clear()`, `current() -> (key | None, key_id |
  None, source)`, `status()` (never the key); environment key as fallback; SecretStr.
- `GeminiBackend` reads the active key per call, passes `google_api_key`, caches models per
  (key_id, model, schema).
- `LLMClient`: rate limiter, circuit and daily budget per (key_id, model); `NoApiKeyError`
  before anything is sent; in-flight counter.
- `UsageStore`: env key keeps the `usage` table; UI keys use `key_usage (day, key_id, model)`;
  `llm_attempts.key_id` (ADD COLUMN). A UI key equal to the env key uses the env counter.
- Redaction in `provider_error` and a logging filter. Setting `usage_db_path` (default today's
  `storage/llm.sqlite`), used by `get_llm_client`.
- Tests (`tests/unit/test_api_keys.py`, `tests/unit/test_llm.py`): next call after a switch
  uses B; separate counters; A's 503 circuit leaves B working; no key -> nothing sent; key
  absent from logs, attempt rows and error text; concurrent switching never crashes; without a
  UI key, behaviour is unchanged.
- Expected: full suite green.

### Task 2: Key check
- `check_key(key, lister) -> KeyCheck(ok, message, missing_models)`: strip, refuse empty,
  list models, every `ROLE_MODEL_FIELDS` model must be present; Google's text on failure.
- Tests: ok, invalid, missing model, network error. Expected: green.

### Task 3: On-demand summaries
- `IngestionService(..., auto_summarize=True)`, `build_service(..., auto_summarize=True)`;
  False -> `run_job` sets `summary_status="not_requested"`, sends nothing; Summarize uses
  `retry_summary`; `run_due_summaries` picks only `pending`.
- Tests (`tests/integration/test_summary_status.py`): 0 calls on upload, ready, searchable;
  then `retry_summary` -> done. Expected: green.

### Task 4: App folder
- `.gitignore` `/appdata/`; `scripts/seed_app_storage.py --dest appdata` (SQLite backup via
  `open_readonly`, copies `chroma/` and `files/`, refuses an existing destination, storage
  fingerprint unchanged, 0 requests).
- Tests (`tests/integration/test_seed_app_storage.py`). Expected: green; real run leaves
  `git status --short` with no `appdata` line.

### Task 5: Wiring and streaming
- `app/retrieval/live.py` (fresh chunk records per search, reusing `NaiveRetriever` and
  `KeywordRetriever`); `app/wiring.py` (one ApiKeys, LLMClient, IngestionService with
  auto_summarize False, retriever via `build_retriever`, overview via `service_summaries`,
  graph compiled once); `graph_deps_from_settings` in `app/graph/build.py` (fields of
  `group3_deps`, condense "continue"); `ChatService.ask_stream` (trace per node, reply after
  the store write); `ask()` consumes it.
- Tests (`tests/integration/test_wiring.py`): new upload found; deleted and other-owner chunks
  never returned; trace before reply; error stores nothing; key switch between questions makes
  question 2 use B; `test_chat.py` unchanged. Expected: green.

### Task 6: FastAPI
- `app/api/main.py`, `create_app(services, token)`. Endpoints: `GET /health`;
  `GET|PUT|DELETE /settings/api-key`; `GET /usage`; `GET|POST /collections`;
  `GET /collections/{cid}/documents`; `POST /collections/{cid}/documents?filename=` (raw
  bytes); `GET /documents/{id}/report`; `DELETE /documents/{id}`;
  `GET /documents/{id}/summary-estimate`; `POST /documents/{id}/summarize`;
  `GET|POST /collections/{cid}/conversations`; `GET /conversations/{id}/messages`;
  `POST /conversations/{id}/ask` (SSE).
- Guards: `X-SelfRAG-Token` header (403 without it); Host must be 127.0.0.1 or localhost
  (Starlette `TrustedHostMiddleware`, 400); no CORS.
- Errors: 404 not found / other owner; 422 bad doc filter, upload or key; 413 oversized; 409
  re-index or key change while busy; 428 no key; 429 budget; 503 provider (redacted).
- Tests (`tests/integration/test_api.py`, `tests/security/test_api.py`). Expected: green.

### Task 7: Offline smoke test (0 requests)
- Server without a key on `appdata`; curl with the token: health, collections, documents,
  tiny TXT upload, report, estimate, delete, ask -> 428, no token -> 403.
- Expected: `scripts/usage.py` unchanged.

### Task 8: Live check 6.1 (owner, after a yes; at most 41)
- `SELFRAG_MAX_LLM_RETRIES=0`; 2 questions with `curl -N` (lookup, follow-up) on the env key;
  Summarize the tiny TXT. Stops at the first failure with Google's status and message.

### Task 9: Group 6.1 report; code review; owner approval

## Group 6.2: Streamlit UI (its own approval)

### Task 10: Design pass with ui-ux-pro-max (when the owner names it)
- `--design-system` and `--domain ux` to stdout only; results into `[theme]` of
  `.streamlit/config.toml` plus `server.address = "127.0.0.1"`,
  `browser.gatherUsageStats = false`.
- Test `tests/unit/test_ui_theme.py`: contrast ratio >= 4.5:1.

### Task 11: Client (`app/ui/client.py`)
- httpx per endpoint with the token; SSE reader. Tests with `httpx.MockTransport`.

### Task 12: App (`app/ui/streamlit_app.py`)
- 4-step start; key panel; documents; chat with live status, answer, confidence, citations,
  trace, rate-limit notice; plain-text rendering (rule 19).
- Tests `tests/unit/test_ui_app.py` (AppTest, fake client).

### Task 13: `scripts/run_app.sh`
- Starts both processes, makes the token in `appdata/.token` (mode 600).

### Task 14: Manual check (0 requests)

### Task 15: Live check 6.2 (owner, after a yes; at most 40 + 2 listings)

### Task 16: Phase report, docs, code review, owner approval, merge `--no-ff`
