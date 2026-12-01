# Phase 8 design: Hardening

Status: draft for the owner's approval (2026-12-01). Branch `phase-8-hardening`. Decisions it
builds on: D-073 (feedback, generated test questions, RAGAS gap), D-074 (LangSmith off, Phase 7
quality items later). The step plan comes after approval, in `docs/plans/phase-8.md`.

## Intent and why
After Phase 9 other people will run this app: each person clones the repository or runs the
Docker image on their own computer, with their own free Gemini key. Each install has exactly one
user (the spec's assumption), so there is no login. Phase 8 makes the app safe and predictable
for a stranger on a first run: every failure gives a plain message, deleting a file removes its
text everywhere, and nothing runs without a time limit. It also adds the two spec features D-073
put here: feedback on answers and a quick check for uploaded documents.

## Goals
1. A fresh install fails clearly, never with a stack trace or a document stuck in "processing":
   missing key, missing local models, an oversized or bad file, a slow free-tier day.
2. Deleting a document removes its text from search, from stored chat answers, and from the
   app's model cache (rule 21, completed).
3. Every expensive step has a limit: file validation, parsing (exists), each model call
   (exists) and each whole question (new, 3 minutes).
4. Feedback: a thumbs up or down on each answer, stored with that answer's trace.
5. Generated test questions: an on-demand quick check for a document (cut rule, D-073).

## Non-goals
Login or accounts; access from other machines (the app stays on 127.0.0.1); collection delete
(the spec does not ask for it); LangSmith (D-074); RAGAS (D-073); Phase 7 quality fixes
(overview, T07, IsSUP rule; D-074); Docker and the README (Phase 9).

## Anti-goals (a failure even if it works)
- Any change that touches the benchmark storage (`storage/`), its cache, or the Phase 7 results
  (`eval/results/phase7/`): those are the evaluation evidence.
- A limit that silently drops verified content: a stopped question still shows what was
  verified, or says plainly that it took too long.
- Spending Gemini requests in tests; any live step without its own dry run and the owner's yes.
- New libraries or services.

## Constraints
- CLAUDE.md and SPEC.md rules; one branch; tests first; offline tests make no requests.
- Free tier, 450 requests per day; the only live step is 8.3's check (at most 61 requests).
- The app's data lives in `appdata/` (D-066); the benchmark in `storage/` is read only.

## Approaches considered (owner picked 1)
1. **Three groups on one branch, the owner's approval after each** (picked). 8.1 hardening
   (0 requests), 8.2 feedback (0 requests), 8.3 generated test questions (small live check, its
   own yes). Small reviews, and 8.3 can be cut cleanly.
2. One group: faster, one large review, 8.3 not separable. Not chosen.
3. Two phases (features after Phase 9): reverses D-073. Ruled out.

## What the owner decided
- One user per install; no login (2026-12-01).
- Old chat answers that cite a deleted document are **removed with their questions**, and the
  conversation shows a note such as "1 answer removed: its source was deleted" (option A).
- The UI shows the real upload limit (50 MB, `max_file_bytes`).
- A time limit per question, about 3 minutes, in `app/config.py`; when reached, the user gets the
  verified part so far or a "took too long" message.
- The app's model cache is cleared when a document is deleted.
- Feedback and the minimal test-question check are built in Phase 8 (D-073).

## Group 8.1: hardening (0 requests)
1. **The app gets its own model cache file.** Found while designing: the app's cache is the same
   file as the benchmark cache (`storage/llm.sqlite`, `llm_cache_path` = None). The app uses
   `<storage_dir>/llm_cache.sqlite` (for the app, `appdata/llm_cache.sqlite`); the daily request
   counter stays shared in `storage/llm.sqlite` (D-066). Benchmark and eval runs are unchanged.
   Effect: the app starts with an empty cache once.
2. **Delete removes the document's text everywhere.** In one step with the existing delete:
   every assistant message whose citations name the document is removed together with the user
   question before it; the conversation keeps a note row or field so the UI can say how many
   answers were removed; the app's cache file (item 1) is emptied. A conversation left with no
   messages stays, showing only the note. Removing messages leaves gaps in `seq`; the history
   window and the UI must work with gaps (a test).
3. **Only ready documents are searchable.** Chunks of documents that are processing or failed
   are left out of the app's search. Summaries already require a ready document; the change
   is in the app's live retrievers only (`app/retrieval/live.py`), so the benchmark and Phase 7
   runners, which use their own snapshot loaders, cannot change.
4. **No document stays "processing".** A job's whole body, including the setup before its try
   block, ends as done or failed with a message; at startup, documents left "processing" by a
   crash are re-queued (the existing `recover`) or marked failed after the attempt limit.
5. **File validation has a time limit.** PDF validation runs in a child process with a timeout,
   the same way parsing already does (D-033), so a hostile file cannot hang the API.
6. **A time limit per question** (setting, 180 s). The graph's routing treats it like the call
   limit: when time is up, it goes to the fallback, which returns the verified statements or a
   "took too long" message; the trace says why. The UI's own wait stays longer than the limit.
7. **The UI shows the real upload limit.** Streamlit's upload limit is set to match
   `max_file_bytes` (50 MB), so the upload box says 50 MB, and a test keeps the two equal.
8. **Clear first-run messages.** Missing local models: the API starts and says to run
   `scripts/fetch_models.py` (Phase 9's Docker image will include them). No key: existing
   behaviour, checked by a test. Errors shown to the user never include a stack trace.
9. **Security tests** for each item above, in `tests/security/` or beside the code: rule 21
   extended to chats and the cache; status filter; validation timeout with a slow fake file;
   question time limit with a fake clock; upload limit match.

## Group 8.2: feedback (0 requests)
- A thumbs up or down under each assistant answer in the chat; one value per answer, can be
  changed or cleared. Stored on the answer's message row, next to its trace (spec: "user
  feedback stored with the trace"). No free-text comment (my call: smallest useful version).
- API: one endpoint to set or clear feedback on a message, refused for another owner's message
  and for user messages.
- Tests: storage, API (including refusals), UI rendering with Streamlit's AppTest.

## Group 8.3: generated test questions (live check at most 60 requests; cut rule)
- A "Quick check" button per ready document, off until pressed. Before running it shows the
  maximum request count and asks to confirm (the D-066 summary-button pattern).
- It asks the model for 3 questions about the document from its stored summary (1 request),
  runs each through the normal question pipeline, and shows each as answered (verified),
  partly answered, or not found, with the answer and sources. The results are shown on the page and not
  stored as a conversation (my call: nothing to hide from the chat list, nothing to delete
  later). The button is disabled without a key.
- No automatic scoring. A document without a summary says to make the summary first.
- Tests: offline with a fake model (prompt, parsing, the request estimate, results display).
- Live check: one document, 1 + 3 questions, at most 61 requests (1 + 3 x the 20-call limit;
  typically about 15), its own dry run and yes.
- **Cut rule (D-073):** if Phase 8 runs long, 8.3 moves to a recorded gap; nothing in 8.1 or
  8.2 depends on it.

## Checks for the whole phase (commands)
- `HF_HUB_OFFLINE=1 uv run pytest -q` passes with the new tests; ruff clean; `check_spec.py` OK.
- The benchmark is untouched: a hash of the `llm_cache` rows in `storage/llm.sqlite`, of
  `storage/app.sqlite`, and of `eval/results/phase7/` is the same before and after the phase
  (the shared daily counter in `storage/llm.sqlite` is expected to change).
- Manual check by the owner in the app (0 requests): delete a document and see its answers
  removed with the note; upload box says 50 MB; feedback buttons work.

## Requests
8.1 and 8.2: 0. 8.3: at most 61 (typically about 15), in one live check with its own yes.

## Calls made in the builder check (Claude, 2026-12-01)
- 8.3 results are shown, not stored as a conversation.
- The 8.3 maximum is 61, not 60 (1 + 3 x 20).
- The benchmark check hashes the cache rows, not the whole `storage/llm.sqlite`, because the
  shared daily counter in that file changes with any live run.
- Removing answers leaves gaps in message numbers; history and UI are tested with gaps.
- The ready-only filter sits in the app's live retrievers only, so evaluation code is not touched.

## Left to the builder
How the note about removed answers is stored (a column or a row); how the deadline reaches the
routing (a start time in state or a clock in the graph's deps); the prompt wording for the test
questions (any domain, rule 6 and 14); the exact time limit for PDF validation (a setting); where
each test lives; the order of tasks inside each group.

## Learning mode
Before coding: the phase goal in 5 sentences or fewer, new terms in the glossary (deadline,
cache scope, feedback signal, smoke check), a report in `docs/learning/phase-8.md` with 3
checkpoint questions.
