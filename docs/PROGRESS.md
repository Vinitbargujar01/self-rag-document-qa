# Progress

## Phase 0 – Setup (branch `phase-0-setup`) — awaiting approval
**Done:** uv project (Python 3.11.18, uv.lock), ruff + pytest, .gitignore, .env.example,
`app/config.py`, `app/textnorm.py` (the rule-17 matcher), verbatim docs/SPEC.md with a hash check,
decisions log with the rule tracker, CLAUDE.md, glossary, a synthetic corpus of 4 documents
(PDF/DOCX/MD/TXT, 63 recorded facts, 2 deliberate conflicts), and a golden set of 52 questions.

**Decisions:** D-001 to D-018 in docs/decisions.md. Key ones: 400-token chunks (D-003), batched
grading by default (D-001), global revision cap and an LLM cap of 20 (D-002), Gemini 3.8 Flash
defaults (D-012).

**Next:** after approval, merge to main and start Phase 1 (ingestion) on `phase-1-ingestion`.

**Open questions for the owner:**
1. Review docs/benchmark_review.md (52 questions). Change, add or remove any?
2. Run `uv run --env-file .env python scripts/list_models.py` once your .env exists, to confirm
   the model ids. Also check your free-tier RPM/RPD in AI Studio, so concurrency and caps can be tuned.
3. The corpus documents are short (1 to 6 pages). Do you want one long synthetic document (about
   40 pages) added in Phase 1, to stress chunking and summaries?
