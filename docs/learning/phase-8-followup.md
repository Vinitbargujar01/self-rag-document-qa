# Phase 8 follow-up: a firmer question limit and the deferred findings

Plan: [../plans/phase-8-followup.md](../plans/phase-8-followup.md). Decision: D-076. Builds on [phase-8.md](phase-8.md) (the Phase 8 report, with the two code reviews whose findings this follow-up resolves).

## Goal (5 sentences)
The 180 s limit on a question was soft: it was checked only between steps, so on a slow day one call's retries could push a question minutes past it. This follow-up carries a per-call policy (the question's deadline and a retry count) to the model client, so that once time is up no new retry, backoff or rate-limit wait starts; a question then ends in the fallback within about two minutes of its limit. The quick check also runs without retries, so its maximum is 61 requests everywhere (the app and the live script). Twelve of the 19 Minor findings the Phase 8 reviews deferred are fixed, each test first; seven stay recorded. Everything is offline: 0 Gemini requests and no live step.

## New terms
Call policy, deadline (see the glossary).

## Spike result (2026-12-01, a scratch file; the repo was untouched)
A context variable set by the caller before `graph.stream` or `graph.invoke` reaches every node. A context variable set inside a generator that the API iterates through a thread pool is visible on the first step, `UNSET` on the second, and resetting it fails ("created in a different Context"). The API streams answers exactly that way, so the policy is set and reset inside each graph node's own call, from the graph state, never in `ask_stream`.

## Group A: the call policy

### Task 1 (offline, 0 requests): the call policy in the model client
- `app/llm.py`: `CallPolicy` (the seconds left before the question's deadline, and a retry count that replaces the setting), the context manager `call_policy(...)` and `DeadlineReachedError`. `LLMClient.structured` reads the policy **after** the cache lookup (a cached answer costs nothing, so an expired deadline does not refuse it). Before each attempt it raises `DeadlineReachedError` once no time is left (nothing is sent, nothing is counted against the quota); before a backoff sleep it raises when the sleep would pass the deadline, so it never sleeps past it. A deadline stop is not a provider failure: it does not open the circuit breaker. With no policy the behaviour is exactly as before (the existing client tests pass unchanged).
- The policy is set and reset in one call on one thread, so it cannot leak to the next step, the next question or another thread (a background summary sees none).
- Tests: `tests/unit/test_call_policy.py` (10); six behaviours mutation-checked (the retry count, the attempt check, the backoff check, the cache order, the reset, the breaker).

### Task 2 (offline, 0 requests): the policy from the graph state, set per node
- `app/graph/state.py`: the optional state field `max_llm_retries` and `policy_from_state(state, clock)`, which builds the policy from the question's `deadline_at` (the seconds left, read from the clock) and its retry count. A state with neither (every evaluation runner) gets **no policy**, so those runs are exactly as before.
- `app/graph/build.py`: every node is registered through one helper that runs it under `call_policy(policy_from_state(...))`, set and reset inside the node's own call (the spike showed a policy set in the streaming generator is gone on the second step). A node whose model call is refused because time ran out returns an empty update; the routers already send a timed-out question to the fallback, so it ends with what was verified or the "took too long" message, never an error.
- `app/graph/nodes.py`: per-chunk grading hands each worker thread its own copy of the context, so each chunk's call still runs under the question's policy.
- One earlier test changed: the Task 6 "time up after verification keeps the verified answer" scenario now uses 50 s per call instead of 70 s. With 70 s the support check would start after the deadline, and it is now refused (the question ends in "took too long"); with 50 s the support check starts in time and finishes after it, so the verified statements are kept. New tests cover a deadline passing exactly during generate, no deadline meaning no change, retries 0 reaching all five calls, per-chunk threads, and no leak out of a question.

### Task 3 (offline, 0 requests): the quick check without retries; honest waits
- `app/quickcheck.py`: the question-writing call runs under `call_policy(CallPolicy(max_retries=0))` and each question's graph run starts from a state with `max_llm_retries=0`, so a failing call is sent **once** and the run stops at the first error (D-043: never retry into an outage). `quick_check_estimate` is therefore `1 + 3 x 20 = 61` requests (typically about 16) **in the app and in the live script, whatever the retry setting**; this supersedes the "244" of the groups 8.2 and 8.3 review fix (D-075), which counted the app's retries.
- `scripts/demo_quickcheck.py`: the "in the app ... up to 244" line is gone; the dry run prices 61 and says nothing about retries.
- `app/ui/client.py`: the two waits keep their values (360 s between two events, 1,500 s for a whole quick check) but are now justified by the new bounds, and two tests compute them from the settings: the slowest step is the limit (180 s) + one attempt already in flight (60 s) + a rate wait under way (60 s) = 300 s; a quick check is the writing call (120 s) + 3 x 300 s = 1,020 s.
- Tests: the estimate, the writing call sent once with 3 retries set, zero retries in every graph run's state, the dry run, and the two wait tests; five parts mutation-checked.

### Task 4 (offline, 0 requests): a stranger's first run
- `app/ingestion/embed.py`: the start check also needs `config.json` and a `.safetensors` weights file in the snapshot folder. An interrupted download used to pass the check and then fail on the first upload or question; now it gets the one-line "Local models are missing. Run: uv run python scripts/fetch_models.py".
- `app/ingestion/validate.py`: any failure of the PDF checker child other than a clean rejection (a crash, or an error that could not be sent back to the parent) becomes a `malformed` rejection, so an upload never ends in a 500.
- `scripts/demo_quickcheck.py`: output uses `errors="replace"`, so a console that cannot encode a character (a file name with an accent on an ASCII terminal) prints a `?` instead of crashing the report; a comment says the request cap is guaranteed by the design, and the `CappedGraph` check is only a second guard.
- Tests: half-finished download (both missing-file cases), unpicklable child error, ASCII console; four parts mutation-checked (one survivor found and closed: weights without `config.json`).

### Task 5 (offline, 0 requests): a delete that can be retried, and no new text for a deleted document
- `app/wiring.py`: `delete_document` now checks ownership first (an unknown id is a 404 and removes no answers), then removes the chat answers that cite the document (safe to repeat), then deletes the document, then clears the cache. Before, the document was deleted first, so a failure in the chat cleanup left answers citing a document that was already gone and a retry got a 404.
- `app/storage/chats.py`: `cites_missing_document(owner_id, citations)` and `note_removed(owner_id, conversation_id, count)`.
- `app/chat.py`: if the finished answer cites a document that no longer exists (deleted while the question ran, after the delete's chat cleanup), the exchange is **not stored**, the conversation counts one removed answer, and the reply is still returned without a message id.
- Tests: a failing cleanup leaves the document and a retry succeeds; an unknown id removes nothing; a document deleted mid-question is not stored; normal answers are stored as before. Five parts mutation-checked.

### Task 6 (offline, 0 requests): the UI and the quick check's concurrency
- `app/ui/streamlit_app.py`: `save_feedback(client, message_id, key, previous)` puts the thumbs control back to the stored value when the save fails (the "could not save" toast stays), so the page never shows a thumb that was not saved. A quick check that returns no rows now shows "No test questions could be written for this document." instead of nothing.
- `app/wiring.py` + `app/api/main.py`: `AppServices.quick_check_running` (a set with a lock). `POST /documents/{id}/quick-check` answers **409 "A quick check of this document is already running."** while one runs for that document and always releases the flag (also after an error); another document is not blocked. A double click or a second browser tab can no longer spend the 61 requests twice.
- Tests: failed save restores the control; no rows says so; second check refused with nothing sent; the flag is released after an error and after a normal run; another document is not blocked. Five parts mutation-checked.

### Task 7 (offline, 0 requests): tests that do not depend on the environment
- The quick-check tests (live-script and API) used values read from the settings, so an exported `SELFRAG_QUICK_CHECK_QUESTIONS` or `SELFRAG_MAX_LLM_CALLS_PER_QUESTION` changed what they expected: five of them failed with those two set. They now pin those values in one place (a `settings` fixture in the quick-check test file, the `api` fixture in the API test file, `settings_with` for the rest), and the two UI wait tests read the field defaults, not the environment. Run with the variables exported, all 124 tests in the three files still pass.
- A new API test replaces the graph with one that answers `verified` and asserts the three outcomes are exactly `["answered", "answered", "answered"]` (it fails if the graph says `not_found`). The `"Traceback" not in stderr` line in the start-up test is gone: it could not fail, and the exact one-line message is asserted already.

## Group B: twelve of the nineteen Minor findings
Tasks 4 to 7 above fixed twelve findings: the half-finished model download, the unusable checker error, the console that cannot encode (with the `CappedGraph` comment), the retry-safe delete order, no new text for a deleted document, the failed feedback save, the empty quick check, the concurrent quick check, and the environment-dependent tests (three findings).

## The real bound now
Before: a question could pass its 180 s limit by two calls' whole retry budgets (a call retried 4 times at 60 s each, twice), about 11 minutes. Now: no attempt starts and no wait begins after the deadline, so a question ends **at most one rate wait plus one attempt after it, about two minutes** (the quick check never retries at all). The fallback still shows what was verified, or says the question took too long. Evaluation runners have no deadline and no override, so their results are unchanged (the three evidence digests equal "Evidence before").

## The final review
One fresh review (most capable model, read-only) of the whole follow-up diff. Review Focus 1 to 5 all held. One Important finding, fixed test first: the new delete order let an answer stored **while the delete waited for the document's lock** (a running summary) survive the delete; the chat cleanup now runs a second time after the document is gone (`test_an_answer_stored_while_the_delete_waits_is_removed_too`, red then green, mutation-checked).

## Round 2: the open findings, fixed (owner: "first fix all the issues")
After the first closing commit the owner asked for the remaining findings to be fixed. Test first, each mutation-checked:
- **A 503 near the deadline** now reports Google's own status (a rate-limited error with the provider's text) instead of "took too long".
- **The circuit breaker** opens only after the setting's whole retry budget (4 attempts). A retry cut short by the deadline, or the quick check's single attempt, leaves it closed, so one 503 in a quick check no longer blocks chat for 5 minutes.
- **Rate wait:** the deadline is checked again after the rate-limit wait, so a queued call does not start after time is up.
- **A refused node keeps its count:** `call_policy` yields a tally of the calls finished inside it; a node stopped part-way returns `llm_calls` including them and a `time_up` trace entry.
- **Store-time race:** the check "does every cited document still exist" and the insert are one transaction (`add_exchange_if_sources_exist`).
- **Cache rows from a delete during a running question:** `clear_cache` bumps an epoch; a call that started before it does not write its answer to the cache afterwards.
- **Ready-only filter after top-k:** the ready documents are passed into the vector and keyword searches, so a processing document no longer takes places in the top k.
- **Titles and rewritten questions** that name a deleted file now say "a deleted file" (only in that collection; the user's own words are not changed).
- **"Partly verified" after a time-up:** when every statement was fully supported and only the usefulness check was missing, the answer says so in one added sentence (the kind stays "partial": no spec change).
- **One clock:** `build_app_services(clock=...)` hands the same clock to the graph and the chat service.
- **Error rows** in the quick check carry a plain `hint` (Google busy, daily limit, key refused, other) shown above the raw text; the 409 "already running" text no longer ends with "..".
- **Tests:** the vacuous leak test in the chat integration file is removed (LangGraph runs each node in a copy of the context, so a leak cannot be seen from there; the unit test covers the reset).

## Still open, on purpose
- **`appdata/server.log`** can keep a deleted file's name in a log line. The log is a local file of the owner's own machine, never served; scrubbing logs after the fact is not attempted.
- **A quick check and a chat question at the same time** are not stopped: each is bounded by its own limits and the daily budget guard. Two quick checks of one document are stopped (409).
- **`CappedGraph`** never triggers in a real run: the cap must cover a whole question's call limit, so a started question cannot pass it. It is a second guard, covered by a unit test; this is by design, not a defect.

## Results
Offline, 0 Gemini requests for the whole follow-up. Full suite 1491 passed, 2 deselected (1455 at the start). Lint, format and spec check clean; evidence digests equal "Evidence before".

## Checkpoint questions
1. Why is the call policy set inside each graph node's own call, not once when the question starts?
2. A question's time is up while a model call is waiting to retry. What does the user see, and why is that not an error?
3. Why does the document delete remove the chat answers before it deletes the document, and why does it do it a second time afterwards?

## Checkpoint answers (given to the owner at the owner's request, 2026-12-02)
1. An experiment showed that a context variable set inside the streaming generator does not survive between `next()` calls: the server runs each step in a worker thread with its own context, so on the second step the policy would be gone and the deadline would silently stop working. Setting and resetting it inside one node call keeps it on one thread for exactly that call, so it cannot leak into another step, question or background thread. The per-chunk grading threads are the exception that needs help: each gets a copy of the context.
2. It depends. If time is up *before* a call starts, no new attempt, rate wait or backoff begins; the node returns an empty update and the routers send the question to the fallback, which shows the verified statements (with a note when only the usefulness check is missing) or "This question took longer than the time limit"; that is the designed ending for the limit, not an error. If Google actually *failed* and the retry cannot fit before the deadline, the user sees Google's own status (for example "503 UNAVAILABLE"), because that is a real provider failure.
3. Ownership is checked first so an unknown id removes nothing. The chat cleanup runs before the document delete because it is safe to repeat: if it fails, the document is still there and the same delete can be run again (the old order deleted the document first, so a failed cleanup left answers citing a missing file and a retry got a 404). It runs a second time afterwards because the delete can wait on the document's lock (a running summary); a question that finishes in that wait still sees the document and stores an answer citing it, and the second cleanup removes that answer (the final review found this gap; a test pins it).
