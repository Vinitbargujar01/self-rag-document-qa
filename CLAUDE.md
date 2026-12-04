# Self-RAG Document Q&A

**At the start of every session, read docs/SPEC.md (source of truth) and docs/PROGRESS.md.**
Spec changes need owner approval and an entry in docs/decisions.md (then `scripts/check_spec.py --update`).

## Stack
Python 3.11 (uv, lockfile), LangGraph, langchain-google-genai (Gemini free tier), local BGE
embeddings, Chroma, SQLite + FTS5, FastAPI, Streamlit, pytest, ruff. Settings: `app/config.py`.
Prompts: one prompts module. Code: `app/`, tests: `tests/`, benchmark: `eval/`.

## Commands
- Tests (offline, no API calls): `HF_HUB_OFFLINE=1 uv run pytest -q`
- Lint: `uv run ruff check --no-cache . && uv run ruff format --check .`
- Spec integrity: `uv run python scripts/check_spec.py`
- Rebuild corpus: `uv run python scripts/build_corpus.py`
- One-time model download (BGE-small, ~130 MB): `uv run python scripts/fetch_models.py`
- Gemini requests today vs budget: `uv run python scripts/usage.py` (`--all` every day;
  `--attempts` the per-request log, D-036)
- Summary diagnostic, offline dry run: `HF_HUB_OFFLINE=1 uv run python scripts/diagnose_summary.py`
  (`--run` is off-limits unless the owner says so)
- Docker (Phase 9, D-080; sends no request, the key is entered in the UI): `docker compose up --build`,
  UI at http://localhost:8501; check the running container: `docker compose exec app python scripts/docker_smoke.py`

Spends Gemini requests: state the maximum and ask first.
- Live tests: `HF_HUB_OFFLINE=1 uv run --env-file .env pytest -m live tests/live`
- Ingest a folder (Gemini summaries): `HF_HUB_OFFLINE=1 uv run --env-file .env python scripts/ingest_demo.py eval/corpus`
- Retry pending summaries: `HF_HUB_OFFLINE=1 SELFRAG_MAX_LLM_RETRIES=0 uv run --env-file .env python scripts/retry_summaries.py`

## Rules
- Never read, print or commit `.env`. The key comes from the environment or, in the running
  app, from the UI key panel (memory only, D-066).
- One phase per branch (`phase-N-name`); stop at the end of each phase for approval.
- Give an estimated call count before any live eval or large job.
- No new libraries or services without approval.
- Never open or edit files in `eval/corpus` (an editor once rewrote a PDF); change them only by
  rebuilding with `scripts/build_corpus.py`. `test_corpus_files_match_the_manifest` must pass.

## Commits
- Before every commit: stage, show `git status --short` and the full staged list, then wait.
- Never stage `.env`, `.vscode`, `.venv`, `/storage`, `.pytest_cache`, `.ruff_cache` or `eval/results/*`.
- `app/storage/` is code (committed); `/storage` at the root is runtime data (ignored).
- Merge to main with `--no-ff`, only after the owner approves the phase.

## Gemini
- Use the models in `app/config.py` (`gemini-3.5-flash-lite`); never the 20-requests-per-day models.
- Stop at 450 of 500 requests per day; the count resets at midnight Pacific.
- Before any command that sends requests, state its maximum number of requests.
- Stop at the first failure (baseline runs: the D-043 stop rules) and report Google's status
  code and message. Never retry into an outage (503 "high demand"); background:
  docs/decisions.md D-026, D-034 to D-036.
- Offline commands run with `env -u GOOGLE_API_KEY -u GEMINI_API_KEY`; live commands get the key
  only through `uv run --env-file .env`. Run Claude Code from the macOS Terminal app, not VS Code.

## Working principles
- Think before coding; ask when something is unclear.
- Make the smallest change that works, and touch only what the task needs.
- Define the check (a test or a command) before building each step.

## Learning mode
Before coding a phase: its goal in 5 sentences or fewer. Define each new concept in one line and
add it to docs/learning/glossary.md. Save the phase report to docs/learning/phase-N.md
(built, why, how to run, test+lint output, rules covered, manual checks, 3 checkpoint
questions with answers withheld). If a checkpoint answer is wrong, re-explain it a different way.
