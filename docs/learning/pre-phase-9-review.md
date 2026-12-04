# Pre-Phase-9 review (2026-12-04, branch `pre-phase-9-review`, D-079)

Goal: review the whole codebase before delivery and fix every confirmed bug, test first, with no
Gemini requests.

## (a) What was built
A review of `app/`, `eval/` and `scripts/` (code-review skill, high effort) gave 14 findings.
Each was checked against the code and the decisions:

| # | Finding | Result |
|---|---|---|
| 1 | A parse error quoting "503" was retried and opened the circuit breaker | fixed (`app/llm.py`) |
| 2 | A second key of the same Google project gets its own 450 budget | by design (D-066); key panel now says so |
| 3 | Any string sent as a key, even "y", was redacted from every log line | fixed: keys under 30 characters refused first |
| 4 | A duplicate collection name gave 500 with SQLite's text | fixed: 409 with a plain message and UI advice |
| 5 | A deleted file's name stayed in chat answers and traces (rule 21) | fixed: whole-name scrub, skipped while a same-named document remains |
| 6 | Two uploads of one file at once: 500 and a file with no record | fixed: checks repeated inside the write transaction, file removed |
| 7 | The app ignored `recursion_limit` (LangGraph used 25) | fixed in chat, quick check and its demo script |
| 8 | Summarizing a document that is not ready gave 500 | fixed: 409 with UI advice |
| 9 | Two threads could both pass the budget at 449 of 450 | fixed: check and count in one locked step (per process) |
| 10 | Breaker and limiter are per key | by design (D-066) |
| 11 | A summary's request count included other threads' requests | fixed: counts its own attempts |
| 12 | A failed seed left a folder that blocked every retry | fixed |
| 13 | A refused first question leaves an empty conversation | recorded gap (needs a new endpoint; owner chose to record it) |
| 14 | Empty or huge questions reached the model | fixed: 422 before any call |

A second, fresh review of the fixes (requesting-code-review) found no Critical issues. Its
Important items (UI advice for the new 409s, a scrub that could rename `annual_report.pdf`, the
missing D-079) and Minor items (a copied default, a duplicated budget check, an untested limit
race, a hard-coded "450" in the caption) are fixed.

## (b) Why this design
- Status codes, not text, decide what is retryable: a model's output can contain any digits.
- A check and the write that depends on it must run in one transaction, or another request can
  slip in between them.
- Rule 21 covers text the app wrote; the user's own words stay as typed (D-076).

## (c) How to run
`env -u GOOGLE_API_KEY -u GEMINI_API_KEY HF_HUB_OFFLINE=1 uv run pytest -q tests/integration/test_review_fixes_pre9.py`

## (d) Test and lint output (2026-12-04)
- `HF_HUB_OFFLINE=1 uv run pytest -q`: **1519 passed, 2 deselected**
- `uv run ruff check --no-cache .`: All checks passed! `ruff format --check`: 215 files already formatted
- `scripts/check_spec.py`: OK. Gemini requests: 0.

## (e) Design rules covered
Rule 3 (a refused question stores nothing), rule 13 (recursion limit as a safety net), rule 21
(delete leaves no file name in app-written text), the CLAUDE.md 450-request stop (budget race).

## (f) Manual checks
- In the app, create a collection with a name that already exists: the sidebar says "Choose
  another name."
- Paste a short string as a key: "this is too short to be an API key"; later log lines are intact.
- **Done by Claude Code (2026-12-04, 0 requests)** on the real API server with a throwaway data
  folder and no key, through the UI's own client and `hint()`: a second "Manuals" gave 409 and
  "a collection named 'Manuals' already exists. Choose another name."; "abc" gave 422 and "this is
  too short to be an API key". The check found one more bug: the key panel added "Google refused
  this key:" to every 422, though Google was never asked. Fixed test first (`KeyTooShort`); 1520
  passed. The Streamlit page itself was not opened (no browser tool in the session).

## (g) Checkpoint questions (answers withheld)
1. Why was a structured-output parse error able to open the circuit breaker, and why is
   checking the exception type safer than searching its message?
2. Two uploads of the same file both passed the duplicate check. What makes the second check
   inside `db.tx()` safe, when the first check outside it was not?
3. Deleting `report.pdf` must not change `annual_report.pdf` in a stored answer. Which part of
   the scrub's pattern prevents that, and why is the scrub skipped entirely in one case?

## Checkpoint answers (written by Claude Code at the owner's request, 2026-12-04)
1. `is_retryable()` searched the error text for "503", "429", "UNAVAILABLE" or "RESOURCE_EXHAUSTED". A
   parse error quotes the model's output, which can contain any of these (a part number like 1503),
   so it was retried up to 3 times and then opened the breaker for 5 minutes. The exception type is
   set by our code, so no document or model text can change the decision.
2. `db.tx()` starts with `BEGIN IMMEDIATE` and holds the write lock until commit, so only one upload
   can be between its check and its insert. The second upload waits, finds the first one's row,
   returns "duplicate" and deletes its own saved file. The first check had no lock, so two uploads
   could both see "new".
3. The lookbehind `(?<![\w.-])` matches `report.pdf` only when no letter, digit, `_`, `.` or `-` comes
   right before it, so `annual_report.pdf` is left alone (the lookaheads do the same after the name).
   The scrub is skipped entirely when another document of the collection still has the same file
   name (duplicates are found by content, so two files can share a name).
