# Self-RAG Document Q&A

**At the start of every session, read docs/SPEC.md (source of truth) and docs/PROGRESS.md.**
Spec changes need owner approval and an entry in docs/decisions.md (then `scripts/check_spec.py --update`).

## Stack
Python 3.11 (uv, lockfile), LangGraph, langchain-google-genai (Gemini free tier), local BGE
embeddings, Chroma, SQLite + FTS5, FastAPI, Streamlit, pytest, ruff. Settings: `app/config.py`.
Prompts: one prompts module. Code: `app/`, tests: `tests/`, benchmark: `eval/`.

## Commands
- Tests (offline, no API calls): `uv run pytest -q`
- Live tests (opt-in): `uv run --env-file .env pytest -m live`
- Lint: `uv run ruff check . && uv run ruff format --check .`
- Spec integrity: `uv run python scripts/check_spec.py`
- Rebuild corpus: `uv run python scripts/build_corpus.py`
- One-time model download (BGE-small, ~130 MB): `uv run python scripts/fetch_models.py`
- Ingest a folder (Gemini summaries): `uv run --env-file .env python scripts/ingest_demo.py eval/corpus`
- Gemini requests today vs budget: `uv run python scripts/usage.py`

## Rules
- Never read, print or commit `.env`. The key comes only from the environment.
- One phase per branch (`phase-N-name`); stop at the end of each phase for approval.
- Give an estimated call count before any live eval or large job.
- No new libraries or services without approval.

## Learning mode
Before coding a phase: its goal in 5 sentences or fewer. Define each new concept in one line and
add it to docs/learning/glossary.md. Save the phase report to docs/learning/phase-N.md
(built, why, how to run, test+lint output, rules covered, manual checks, 3 checkpoint
questions with answers withheld). If a checkpoint answer is wrong, re-explain it a different way.
