# Phase 8: Hardening

Plan: [../plans/phase-8.md](../plans/phase-8.md), design: [../plans/phase-8-design.md](../plans/phase-8-design.md). Decisions: D-073, D-074, D-075.

## Goal (5 sentences)
After Phase 9, other people will run this app on their own computer with their own free Gemini key, one user per install and no login. Phase 8 makes it safe and predictable for a stranger: a missing key or model, a bad or oversized file and a slow day each give a plain message, and no document stays stuck in "processing". Deleting a document removes its text from search, from stored chat answers and from the app's model cache. Every expensive step has a time limit, including each whole question (3 minutes). Feedback on answers and an on-demand quick check for uploaded documents complete the spec's remaining items (D-073).

## New terms
Deadline, cache scope, feedback signal, quick check (see the glossary).

## Evidence before (2026-12-01, `scripts/evidence_hash.py`, 0 requests)
The benchmark and the Phase 7 results must be unchanged when the phase ends; the same command is run again at the end and the three digests must be equal.

    benchmark_cache_rows  02718dce67bf4fdd6bf763e8745db546af2e0274a67c83ffbdd6b017d22a667d
    benchmark_storage     59c711d09b8af07959ed0126298b409251998f5c77ce6b2dcf3d39c6a29d9148
    phase7_results        259b73bd440e319ac9fa580a0728d6428d24ce73a77f5e9187618519bb98ac4f

## Group 8.1: hardening (offline build done 2026-12-01, 0 Gemini requests)

### (a) What was built
- **The app's own model cache** (`app/wiring.py`, `app/llm.py`): `appdata/llm_cache.sqlite`, so clearing it never touches the benchmark's saved answers in `storage/llm.sqlite`; `LLMClient.clear_cache()` refuses the shared usage file (`CacheScopeError`).
- **Delete removes everything** (`AppServices.delete_document`, `ChatStore.remove_answers_citing`): the file, chunks, vectors and summary, every chat answer that cites the document with its question, and the app's model cache; the conversation shows how many answers were removed (`conversations.removed_answers`, added by migration).
- **Only ready documents are searched** by the running app (`load_chunks(ready_only=True)` in `app/retrieval/live.py`); evaluation runners keep the old default.
- **No document stays "processing"**: a job error before parsing, or a crash on the last allowed attempt, now ends the job and the document as failed, with a plain message.
- **PDF validation has a time limit** (`app/ingestion/child.py`, `validate_with_timeout`): a PDF check runs in a child process, is killed after 30 s, and a crash rejects the file as malformed; parsing runs on the same runner.
- **A time limit per question** (`deadline_at` in the graph state, 180 s): when time is up the question keeps what is verified or says it took too long (answer kind `timeout`, shown as "Took too long").
- **The real upload limit** in the UI (50 MB), a one-line message when the local model was never fetched, and a first run on a fresh clone that starts with an empty app folder instead of a seeding error (`run_app.sh` uses `seed_app_storage.py --or-empty`).
- `scripts/evidence_hash.py` proves the benchmark and the Phase 7 results were not touched.

### (b) Why this design
Other people will run their own copy, so a stranger's first run must fail plainly or work, and deleting a file must remove its text everywhere (rule 21). The delete removes whole answers, not parts of them, because a half-answer that cites a deleted file would read as complete. The time limit reuses the fallback the call limit already used. The evaluation code was kept off every changed path: no deadline, no ready-only filter and no cache change reaches it.

### (c) How to run (offline, 0 requests)
    env -u GOOGLE_API_KEY -u GEMINI_API_KEY HF_HUB_OFFLINE=1 uv run pytest -q
    uv run ruff check --no-cache . && uv run ruff format --check .
    env -u GOOGLE_API_KEY -u GEMINI_API_KEY uv run python scripts/evidence_hash.py   # must equal "Evidence before"

### (d) Tests and lint (2026-12-01, end of group 8.1)
- `env -u GOOGLE_API_KEY -u GEMINI_API_KEY HF_HUB_OFFLINE=1 uv run pytest -q`: **1387 passed**, 2 live tests deselected (1304 at the start of the phase; 83 new tests).
- `uv run ruff check --no-cache .`: all checks passed; `uv run ruff format --check .`: 207 files already formatted; `uv run python scripts/check_spec.py`: OK.
- Mutation checks (a safeguard broken on purpose, a test must fail, then restored): the cache guard, answer removal (owner filter, exact citation match, deleting the question), the ready-only filter, the PDF-only child process, exception pickling, the deadline in the routers, the fallback and the chat service, the start-up check order, the last-attempt crash branch.
- **Evidence after group 8.1 (`scripts/evidence_hash.py`), equal to "Evidence before":** `benchmark_cache_rows`, `benchmark_storage` and `phase7_results` all unchanged. 0 Gemini requests were sent in group 8.1.

### (e) Design rules covered
Rule 21 (delete leaves nothing behind) is extended from the index to chats and the model cache: `tests/security/test_delete.py`, `tests/unit/test_chats.py`. Rule 20 (owner isolation): removal is scoped to the owner (`test_removal_is_scoped_to_the_owner`, mutation-checked). Rule 13 (caps): the time limit joins the call limit in the routers (`tests/unit/graph/test_routing.py`, `tests/integration/test_chat.py`). Rule 19: unchanged; PDF checks now run in a killable child process (`tests/security/test_uploads.py`).

### (f) Checked by hand (owner, 0 requests)
Start the app (`scripts/run_app.sh`) and check:
1. The upload box on the Documents tab says **50MB per file** (it said 200MB before).
2. Ask a question about a document in the Chat tab (needs a key), then delete that document on the Documents tab: the question and its answer disappear from the conversation, and a note says "1 answer removed: their source was deleted."
3. A conversation with other answers keeps them.
4. Optional: `uv run python scripts/fetch_models.py` is not needed here; to see the one-line message, run the app with an empty Hugging Face cache (not recommended on your real machine).

### Known limits
- **The 180 s limit is soft.** It is checked between steps, so on a slow day a question can run past 180 s by up to two model calls' retry budgets (each: 4 attempts x 60 s + about 35 s backoff). The UI waits 360 s for the next event (a test computes the worst gap, 335 s, from the settings). Bounding the retries by the deadline would mean passing the deadline into the model client; this is the owner's call.
- If the app's cache is ever configured as the shared usage file, the delete still completes, logs a warning and clears nothing (the model answers about the deleted document would stay in that cache).
- The first start after this change begins with an empty model cache (the app has its own file now).

## Group 8.2: feedback (offline build done 2026-12-01, 0 Gemini requests)

### (a) What was built
- **A thumbs up or down on every assistant answer**, stored on the answer's own message row next to its trace (`messages.feedback`, added to old databases by migration; the column only accepts `up` or `down`). One value per answer; it can be changed or cleared.
- **`ChatStore.set_feedback`**: an unknown message, a user message and another owner's message are all "not found" (rule 20); any other value is refused.
- **`PUT /messages/{id}/feedback`** with `{"value": "up" | "down" | null}` (a bad value is a 422). Message listings now include each message's `id` and `feedback`, and the streamed answer carries its `message_id`, so the UI can attach feedback to an answer the moment it appears.
- **The UI**: Streamlit's thumbs control under each answer, preset from the stored value, saved on change; a failed save shows a plain toast.
- No free-text comment (the smallest useful version, chosen in the design).

### (b) Why this design
The spec asks for "user feedback stored with the trace". The trace already lives on the answer's row, so the feedback is one more column on that row: nothing new to keep in sync, and deleting an answer (for example when its source document is deleted, group 8.1) deletes its feedback too.

### (c) How to run (offline, 0 requests)
    env -u GOOGLE_API_KEY -u GEMINI_API_KEY HF_HUB_OFFLINE=1 uv run pytest -q tests/unit/test_chats.py tests/unit/test_ui_app.py tests/integration/test_api.py tests/security/test_api.py -k feedback

### (d) Tests and lint
See the end of the phase (Phase 8 summary): the full suite and lint ran after every task; group 8.2's tests were mutation-checked (the owner filter, the assistant-only filter, the value check, the UI preset and the save callback).

### (e) Design rules covered
Rule 20 (owner isolation): `tests/security/test_api.py::test_feedback_on_another_owners_answer_is_not_found`, `tests/unit/test_chats.py` (mutation-checked: removing the owner filter, the assistant-only filter, the value check, the UI preset or the save callback each fails a test).

### (f) Checked by hand (owner, 0 requests)
Start the app (`scripts/run_app.sh`), open a conversation that has answers (a key is needed only to ask a new question; existing answers show their thumbs without one):
1. Click thumbs up under an answer, then thumbs down: the control follows your clicks.
2. Click the selected thumb again to clear it.
3. Set thumbs up, reload the page (or stop and restart the app): the same thumb is still selected.
4. Under your own question there is no thumbs control.

## Group 8.3: quick check (built and checked live 2026-12-01; 16 requests)

### Task 10 (offline, 0 requests): test questions from a summary
- `app/quickcheck.py`: `generate_test_questions(llm, summary, n)` makes **one** model request that returns up to `n` plain test questions about a document, written from its stored summary. The answer is trimmed, blanks and repeats are dropped (ignoring case and spacing), and it is cut to `n`. A blank summary is an error and `n` below 1 gives nothing; neither sends a request.
- `app/prompts.py`: `quickcheck-1`. The summary is model-written text taken from the user's file, so it goes into the prompt as data (rule 19): inside a `<document>` wrapper, with tag-like text in it defused so it cannot close the wrapper. No words from any particular document (rules 6 and 14); the schema field is named and described in the prompt (rule 7).
- Tests: `tests/unit/test_quickcheck.py` (8; fake model, mutation-checked for the escaping, the de-duplication, the cut and both no-request guards).

### Task 11 (offline, 0 requests): running the check
- `run_quick_check` (`app/quickcheck.py`): one request writes the questions, then each question runs through the normal pipeline on **this document alone** with its own time limit (180 s). Each row says whether it was **answered**, **partly answered**, **not found** or an **error**, with the answer and its sources. **Nothing is stored as a conversation.** The run stops at the first question that errors (the row shows a plain message with any key removed), so an outage is not asked about again.
- `GET /documents/{id}/quick-check-estimate` and `POST /documents/{id}/quick-check`. (Superseded by the Phase 8 follow-up, D-076: the quick check now runs with 0 retries, so the maximum is **61** in the app too.) The estimate was at most **244 requests** in the app (1 + 3 x the 20-call limit is 61 calls, and with the app's default 3 retries every attempt is a request, as in the Summarize estimate) and typically about **16**; the live script runs with 0 retries and prices it at **61**. The check order is: not your document (404), then no key (428), then no summary (409 "Make the summary first"); all three send nothing.
- UI: under each ready document, a **"Quick check (at most 244 requests, about 16)"** (with the default retries) button, disabled without a key; without a summary it says to make the summary first. Pressing the button is the confirmation, as with Summarize.
- Tests: `tests/unit/test_quickcheck.py`, `tests/integration/test_api.py`, `tests/security/test_api.py` (another owner's document), `tests/unit/test_ui_app.py`; eight safeguards mutation-checked (key, summary, stop-at-error, one document, deadline, redaction, disabled button, summary hint).
- **Known limit:** the check is one request that returns when every question is done (typically 1 to 2 minutes), so the UI shows a spinner with no per-question progress.

### Task 12: the live check (script built and dry-run; live run done 2026-12-01, 16 requests)
- `scripts/demo_quickcheck.py --document NAME (--dry-run | --max-requests N)`, run with `SELFRAG_STORAGE_DIR=appdata`. It refuses the benchmark's `storage/`, and a live run is refused unless: retries are 0, a cap is given, the cap is **at least 61** (one question can use up to its call limit, so a lower cap could not be kept) and fits what is left of today's budget, and a key is present (the key is never printed). `CappedGraph` also refuses to start another question once the run's cap is reached. The first question that fails stops the run (D-043) and Google's status and message are printed. Exit codes: 0 done, 1 stopped at a failure, 2 refused (nothing sent).
- Tests: 13 in `tests/unit/test_quickcheck.py` (the dry run, every refusal, a full run with a fake model, a stop at a failure, the cap, the storage guard); ten guards mutation-checked.
- **Dry run on the real data (2026-12-01, 0 requests, keys unset):** `halcyon7_user_manual.docx`, collection `benchmark`: questions 3; **at most 61 requests, typically about 16**; today 45 of 450 used, so **at most 106 of 450** after the run. "dry run: nothing was sent"; usage was 45 of 450 before and after, and the evidence digests are unchanged.
- **Live run (the owner's separate yes; the owner runs it in Terminal; at most 61 requests):**

      cd /Users/vinitbargujar/Downloads/VINIT/Self_Rag_Project
      HF_HUB_OFFLINE=1 SELFRAG_MAX_LLM_RETRIES=0 SELFRAG_STORAGE_DIR=appdata uv run --env-file .env python scripts/demo_quickcheck.py --document halcyon7_user_manual.docx --max-requests 61

  Do not use the app or the key elsewhere while it runs. Expect about 1 to 2 minutes. A good result: three rows (each `[answered]`, `[partly answered]` or `[not found]`), `requests sent: N` with N typically around 16 and never above 61, and exit code 0.
- **Live result (2026-12-01, 20:12 IST, run by the owner in Terminal on the `.env` key, retries 0, cap 61):** three questions about `halcyon7_user_manual.docx`, each **answered** with its source: the manual's edition (3.2), how often the sediment filter is replaced (every 90 days) and what error E-47 means (inlet pressure too low, with the fix). **16 requests sent, 0 failed** (the typical estimate; the maximum was 61): 1 to write the questions, then 5 per question (analyze, relevance, generate, support check, usefulness), all `ok` in `usage.py --attempts`. Today went from 45 to **61 of 450**. Exit code 0, no STOPPED line.
- **Checked afterwards (offline):** the 16 answers went into the app's own cache (`appdata/llm_cache.sqlite`, 16 rows); the benchmark's cache is still 538 rows and **all three `evidence_hash.py` digests equal "Evidence before"** (this proves the cache separation of Task 1 under a real run); no conversation or message was stored (the newest is from Phase 6).

### Code review of group 8.1 (fresh reviewer on the most capable model, 2026-12-01)
Range `0c173ba..f0d2219`. Verdict "with fixes": no Critical, 3 Important, 9 Minor. The reviewer confirmed the plan was followed, my five rulings were reasonable, the child processes are always cleaned up, and evaluation code is untouched.
- **Fixed, test first:** (1) a crash on the last allowed attempt left a document "processing" forever; (2) the UI's wait did not cover the real slowest step (its test compared 180 + 60 with 300, which modelled neither retries nor rate waits); (3) a fresh clone's first run failed with a stack trace in the seeding step.
- **Recorded, not fixed (owner's call):** the question limit is soft (see Known limits).
- **Minor, deferred:** a delete during a running question stores one new answer whose quotes name the deleted document (hidden when read); the delete is not atomic across stores; conversation titles, `standalone_question` wording and `appdata/server.log` file names can carry traces of a deleted document; the model check passes a half-finished download; a time-up after "fully supported" is shown as "Partly verified"; the ready-only filter runs after top-k; the two clocks must be the same source; a few weak tests (a tautological Traceback check, a test that needs the model on the machine); an unpicklable child error becomes a 500 instead of a rejected upload.

### Code review of groups 8.2 and 8.3 (fresh reviewer on the most capable model, 2026-12-01)
Range `1fa8515..0260612`. Verdict "with fixes": no Critical, 1 Important, 11 Minor. The reviewer confirmed that the refusals send nothing (another owner's document 404, no key 428, no summary 409), the summary is treated as data, feedback is owner-isolated, the live script's guards hold, and the live run's answers stayed out of the benchmark cache.
- **Important, fixed test first:** the app's quick-check button said "at most 61 requests", but the app retries failed calls (default 3 retries) and every attempt is a request, so the real worst case is **244** (the Summarize estimate already counted retries; mine did not). The estimate now multiplies by 1 + the retries; the live script, which requires 0 retries, still prices 61 and its dry run now also prints the app's larger maximum.
- **Re-graded from Minor and fixed:** a timed-out question was shown as an error but the run went on; the run now stops at it, like any other error (D-043).
- **Minor, deferred:** a failed feedback save leaves the thumb showing the unsaved value for the session; the 1500 s quick-check client timeout is shorter than the extreme worst case; two quick checks (or one and a question) can run at once; no message when the model writes no usable questions; error rows lack the friendly hint text; the API integration test cannot see an "answered" row; two tests read `get_settings()` so exported `SELFRAG_*` variables can change them; the script prints model text unchanged (a legacy Windows console could fail after the requests were spent); a document deleted during a running quick check leaves cache rows derived from it; `CappedGraph` can never trigger in a real run (the guarantee comes from the design).

## Phase 8 summary
- **Built (offline unless stated):** group 8.1 hardening (the app's own model cache with a guarded clear; delete removes the answers that cite a document and clears the cache; only ready documents are searched; no document stays "processing"; PDF checks have a time limit; a 180 s limit per question; the real 50 MB upload limit; a one-line message for missing models; a first run on a fresh clone that starts empty); group 8.2 feedback (a thumbs up or down stored with each answer); group 8.3 the quick check (test questions from a summary, run on one document, API and button, and a live command).
- **Requests:** 0 for everything except the owner's one live quick check: **16 requests** (maximum 61 with 0 retries), 3 of 3 questions answered with sources, no failures. Today ended at 61 of 450.
- **Tests:** 1300 on `main` at the start of the phase, **1445** now (+145), ruff clean, spec hash OK. **Evidence:** `scripts/evidence_hash.py` digests equal "Evidence before" at the end (the benchmark cache, the benchmark storage and the Phase 7 results were never touched).
- **Decisions:** D-073 (feedback, quick check, RAGAS gap), D-074 (LangSmith off; Phase 7 quality items later), D-075 (design, plan, review results, live check).
- **Reviews:** two fresh reviews on the most capable model, no Critical findings; 4 Important findings (3 fixed, 1 recorded as the soft question limit) and 1 Minor finding re-graded and fixed; 19 Minor findings deferred and listed above.
- **Open for the owner:** (1) the 180 s question limit is soft: should model retries be bounded by the question deadline (a design change to the model client)? (2) the quick check in the app can use up to 244 requests on a bad day: keep it, or run it with retries 0 (needs a per-call retry override)? (3) the deferred Minor findings; (4) unchanged from earlier phases: RAGAS stays a recorded gap, LangSmith stays off, the Phase 7 quality items (overview 0.60, T07, hand-check agreement) wait until after delivery. Docker and the README are Phase 9.

## Checkpoint questions (answers withheld)
1. The app keeps its model answers in its own cache file instead of the benchmark's. What would have gone wrong in group 8.1 if "delete a document" had cleared the shared file, and how did the live quick check prove the separation held?
2. The 180 s limit on a question is "soft". Explain why a question can run longer than 180 s on a slow day, what would make it a hard limit, and why the UI waits 360 s for the next event.
3. The quick-check button says "at most 244 requests" while the live script says "at most 61" for the same check. Why do the two numbers differ, and why does the script refuse a cap below 61?


### Checkpoint answers (written by Claude Code at the owner's request, 2026-12-01)
1. Before Task 1 the app and the benchmark shared one file, `storage/llm.sqlite`, which holds the
   benchmark's saved model answers (538 rows from earlier phases' live runs) and the daily
   request counter. Had "delete a document" cleared that shared cache, those saved answers would
   have been wiped: reproducing earlier results would cost real requests again and the cached
   numbers in dry runs would no longer hold. The app now writes to `appdata/llm_cache.sqlite`,
   and `clear_cache()` refuses the shared file (`CacheScopeError`). The live quick check proved
   the separation: its 16 answers went into the app's own cache (16 rows), the benchmark cache
   stayed at 538 rows, and the `evidence_hash.py` digest of the cache rows was identical before
   and after.
2. The deadline is checked only between steps (after relevance, the support check and the
   usefulness check), never inside a model call. One call can itself be retried (default 3
   retries, so 4 attempts of up to 60 s each, plus about 35 s of backoff) and can wait for the
   rate limit first; between two checks there are up to two calls, so a question can pass 180 s
   by up to two calls' retry budgets. A hard limit would need the question's deadline passed into
   the model client so retries, backoff and rate waits stop when time is up (a design change: the
   client has no per-question deadline and the graph is compiled once and shared). The UI waits
   360 s because a question streams one event per step, so its wait is a gap between two events,
   not a total; the slowest step is one retried call (4 x 60 s + about 35 s backoff + up to 60 s
   rate wait, about 335 s), and a test computes this from the settings.
3. They are the same maximum counted two ways. A quick check makes at most 1 + 3 x 20 = 61
   calls. In the app a failed call is retried up to 3 times and every attempt is a request
   (D-026), so each call can be sent 4 times: 61 x 4 = 244. The live script requires
   `SELFRAG_MAX_LLM_RETRIES=0` (stop at the first failure, never retry into an outage), so calls
   equal requests: 61 (typically about 16; the owner's run used exactly 16). The script refuses a
   cap below 61 because a question cannot be cut off mid-way by a smaller cap: it runs up to its
   own 20-call limit, so a lower cap would be a promise the run could not keep. The cap is a budget
   guard (at least 61 and within today's budget), and the capped graph refuses to start a new
   question once the cap is reached.
