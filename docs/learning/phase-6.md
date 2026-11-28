# Phase 6: API and UI

Plan: [../plans/phase-6.md](../plans/phase-6.md). Decisions: D-066 (design, spec change), D-067 (ui-ux-pro-max).

## Goal (5 sentences)
A FastAPI server puts the existing services behind HTTP: collections, uploads, status, delete,
chat and an API-key panel. A question streams one trace event per graph node, and the answer
arrives only after verification. A Streamlit app walks the owner through four steps: add a key,
choose or create a collection, upload, ask; it shows citations, confidence and the reflection
trace. A new key is checked with a model listing before it replaces the old one; it is held only
in the API's memory and counted on its own with the same caps. The app has its own data folder
and accepts requests only from its own UI.

## Group 6.1: API, keys and streaming (offline build done 2026-11-29, 0 Gemini requests)

### (a) What was built
- `app/keys.py`: the key holder (UI key, then the environment key, then none), key id =
  first 16 hex of SHA-256, `hold()` so a key cannot change while a question or summary runs,
  redaction of every key seen (messages and tracebacks), and `check_key` (a model listing).
- `app/llm.py`: counters, rate pacing and the circuit breaker per key; no key means nothing is
  sent; a non-retryable provider error is re-raised as `ProviderRequestError` with Google's
  text redacted; `usage_db_path` keeps the counter in `storage/llm.sqlite`.
- `app/ingestion/service.py`: summaries only on request (`auto_summarize=False`),
  `summary_estimate`, `list_collections`, and a per-document lock (a delete waits for a
  running job; found in the smoke test).
- `app/retrieval/live.py`, `app/wiring.py`: retrievers that see new uploads at once; all
  services built once; the graph compiled once.
- `app/chat.py`: `ask_stream` (one trace event per node, the reply after the store write).
- `app/api/main.py`: the FastAPI app (token header, Host check, no CORS, no docs pages,
  errors as status codes, SSE for questions); `scripts/seed_app_storage.py` (appdata from
  storage, 0 requests).

### (b) Why this design
The key must never leave memory, so it sits in one object and everything else sees its id.
A question holds the key, so it never mixes two keys. A token header plus the Host check stop
other web pages in your browser from using the local API (and your quota). The app writes
only to `appdata/`, so the benchmark storage and Phase 7 checks stay intact.

### (c) How to run (offline, 0 requests)
    env -u GOOGLE_API_KEY -u GEMINI_API_KEY HF_HUB_OFFLINE=1 SELFRAG_STORAGE_DIR=appdata \
        uv run uvicorn --factory app.api.main:create_from_env --host 127.0.0.1 --port 8765
Then call it with the token from `appdata/.token`:
    H="X-SelfRAG-Token: $(cat appdata/.token)"; curl -s -H "$H" http://127.0.0.1:8765/health

### (d) Tests and lint (2026-11-29)
- `HF_HUB_OFFLINE=1 uv run pytest -q` -> 1169 passed, 2 deselected
- `uv run ruff check --no-cache . && uv run ruff format --check .` -> All checks passed;
  179 files already formatted
- `uv run python scripts/check_spec.py` -> OK
- Code review (fresh reviewer): "with fixes"; 4 important + 3 re-graded minors fixed, each
  with a test that failed first; 5 minors deferred (ledger, listed in the group report).

### (e) Design rules covered
3 (answer only after the exchange is stored; an error stores nothing), 13 (caps per key),
20 (another owner's ids are 404; an owner sent in a request is ignored), 21 (delete through
the API and during a running job leaves nothing), malformed and oversized uploads (422, 413),
new: the key never appears in a response, log, traceback, stored error or attempt row.

### (f) Checked by hand (smoke test, 0 requests)
No token 403; foreign Host 400; health "no key"; 5 benchmark documents ready; a new upload
ready and searchable with summary "not requested"; Summarize and ask without a key 428;
delete then report 404; `scripts/usage.py` unchanged (216).

### Live check 6.1 (owner ran it in Terminal, 2026-11-28 PT, `.env` key, retries 0)
Cap 41 Gemini requests; **7 sent, 0 failures** (day 216 -> 223 of 450). The script ran twice;
the second run sent 0 requests (every call came from the LLM cache: cache hits 52 -> 64).
- Q1 "What does error E-47 mean?": trace analyze_query, retrieve, is_relevant,
  generate_from_context, is_sup, is_use, then the answer; **verified**, confidence medium,
  5 LLM calls (5 requests). Answer: E-47 means the inlet pressure is too low; check that the
  supply valve is fully open; both cited [halcyon7_user_manual.docx, § Troubleshooting].
- Q2 follow-up "And what should I do about it?": condense first; standalone "And what should
  I do about error E-47?"; **verified**, confidence medium, 6 LLM calls (1 request: condense;
  the other 5 were cached from the Phase 5 F01 run). Answer: check that the supply valve is
  fully open, cited.
- Summary of a tiny uploaded note: estimate 1, max 1; done (1 request); note deleted.
- Trace events arrived before the answer both times; `/usage` and `scripts/usage.py` agree
  (223). The server log shows no key text.
- Expected answers (golden F01): both match.

## Group 6.2: Streamlit UI (offline build done 2026-11-29, 0 Gemini requests)

### (a) What was built
- `.streamlit/config.toml`: listens on 127.0.0.1 only, no usage statistics, theme colors from
  the ui-ux-pro-max design pass (contrast checked >= 4.5:1), built-in font.
- `app/ui/client.py`: the UI's HTTP client (token header, SSE reader, clear errors for a
  stopped server and for a timeout).
- `app/ui/streamlit_app.py`: key panel (check and use, change, remove, requests today against
  the cap), collections, documents (upload, status, report, Summarize with its maximum,
  delete with confirmation), chat (conversations, document filter, live steps, answer with
  confidence, citations, reflection trace, rate-limit notice). All document and model text is
  shown as plain text (rule 19).
- `scripts/run_app.sh`: one command starts both parts (checks the ports first), Ctrl-C stops
  both; `--env-key` makes the `.env` key the fallback.

### (b) Why this design
The UI never opens the stores and never keeps the key: it sends the key once and blanks the
field. Design guidance (ui-ux-pro-max): progress step by step, errors that stay and say what to
do next, empty states with an action. Its web font was not used (no web loads).

### (c) How to run
    scripts/run_app.sh              # add your key in the sidebar
    scripts/run_app.sh --env-key    # or use the .env key as the fallback

### (d) Tests and lint (2026-11-29)
- `HF_HUB_OFFLINE=1 uv run pytest -q` -> 1210 passed, 2 deselected
- ruff check and format clean (184 files); `check_spec.py` OK
- Code review (fresh reviewer): "with fixes"; 1 critical (follow-ups started a new
  conversation) + 4 important + 5 re-graded minors fixed test first; 6 minors deferred.

### (e) Design rules covered
3 (the answer is shown only when the verified answer arrives; an error shows no partial
answer), 11/17 (citations as the service built them, "document deleted" marked), 19 (plain
text everywhere, including file names and server messages), the key never kept in the UI.

## Checkpoint questions
(three questions, answers withheld, at the end of the phase)
