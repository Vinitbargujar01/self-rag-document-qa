# Phase 8 follow-up Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans (the owner's standing
> choice) with superpowers:test-driven-development and superpowers:verification-before-completion on
> every task. Steps use checkbox (`- [ ]`) syntax.

**Goal:** Make the 180 s question limit close to hard, run the quick check without retries, and fix
12 of the 19 Minor findings the two Phase 8 reviews deferred. 0 Gemini requests; no live step.

**Architecture:** A per-call policy (a deadline and a retry count) lives in a `ContextVar` in
`app/llm.py`. It is set and reset **inside each graph node's own call**, from the graph state, and
the model client reads it to stop starting retries, backoff and rate waits once time is up. The 12
Minor fixes are small and independent, grouped by area. Branch `phase-8-followup`, from `main`
(`02cecf9`).

**Tech Stack:** Python 3.11, LangGraph, FastAPI, Streamlit, SQLite, pytest. No new libraries.

**Spec:** SPEC.md, CLAUDE.md, [phase-8-design.md](phase-8-design.md), the Phase 8 report
[../learning/phase-8.md](../learning/phase-8.md) (sections "Code review of group 8.1" and "groups
8.2 and 8.3" list every finding). The owner delegated all decisions ("do these for me").

## Spike result (2026-12-01, a scratch file; the repo was untouched)
A `ContextVar` **set by the caller before** `graph.stream` or `graph.invoke` reaches every node (same
thread). A `ContextVar` **set inside a generator** that the API iterates through a thread pool is
visible on the first step and `UNSET` on the second, and resetting it fails ("created in a different
Context"). The API streams answers exactly that way, so the policy must not be set in `ask_stream`.
It is set and reset inside each node's own call instead (one thread, one call), with the data
(`deadline_at`, the retry count) carried in the graph state.

## Global Constraints
- Offline tests only: `env -u GOOGLE_API_KEY -u GEMINI_API_KEY HF_HUB_OFFLINE=1 uv run pytest -q`.
- Gate order every task: clear `__pycache__`, `ruff format`, `ruff check` as its own step (stop on any
  error), then the full suite, `ruff format --check`, `scripts/check_spec.py`, `scripts/evidence_hash.py`
  equal to "Evidence before" in `docs/learning/phase-8.md`.
- Mutation routine: after restoring a mutated file, sleep 1 s and clear `__pycache__` (a same-length
  edit restored in the same second leaves a stale `.pyc`).
- No domain words outside config and the benchmark; no new libraries or services; never touch `storage/`,
  its cache rows or `eval/results/phase7/`.
- Commits: stage, show `git status --short` and the staged list, wait for the owner's yes.
- Evaluation runners (no `deadline_at`, no retry override in the state) must behave exactly as before.

## Review Focus
1. **The deadline passes in the middle of a node** (for example during generate): the question ends in
   the fallback (verified statements, or the TOO_SLOW message), never in an error. Test in Task 2.
2. **The policy must not leak:** not to the next node, the next question, or a background summary on
   another thread. Test in Task 1 (the variable is unset after a node and a thread sees none).
3. **A cached answer after the deadline is still returned** (it costs nothing). Test in Task 1.
4. **Per-chunk grading threads inherit the policy** (the thread pool does not copy the context by
   itself). Test in Task 2.
5. **Evaluation unchanged:** no deadline and no override means the old retry count and no deadline
   checks; the existing Phase 4 to 7 tests pass unchanged. Test in Task 2.

---

## Group A: a per-question call policy (0 requests)

### Task 0: Branch, docs, decision
**Files:** Modify `docs/decisions.md`, `docs/PROGRESS.md`, `docs/learning/glossary.md`; create `docs/learning/phase-8-followup.md`.

- [ ] **Step 1:** D-076 (this plan approved; both decisions and why): bound retries by the question
  deadline; run the quick check with 0 retries; the spike result; which 12 of the 19 Minor findings are
  fixed and which 7 stay recorded (see Group B). PROGRESS line; a report skeleton; glossary terms
  (call policy, deadline).
- [ ] **Step 2:** Full gate; stage; show; commit after the owner's OK.

### Task 1: The call policy in the model client
**Files:** Modify `app/llm.py`; Test `tests/unit/test_call_policy.py` (new), `tests/unit/test_llm.py`.

**Interfaces:**
- `@dataclass(frozen=True) class CallPolicy: remaining_s: Callable[[], float | None] | None = None; max_retries: int | None = None`
- `call_policy(policy: CallPolicy | None) -> ContextManager[None]`: sets the policy for the current
  context and always resets it (same thread, same call).
- `class DeadlineReachedError(RuntimeError)`.
- `LLMClient.structured` reads the policy after the cache lookup: the retry limit is
  `policy.max_retries` when set, else `settings.max_llm_retries`; before each attempt (before the
  budget check and the rate-limit wait) it raises `DeadlineReachedError` when `remaining_s() <= 0`;
  before a backoff sleep it raises when `remaining_s() <= wait`, otherwise it sleeps `wait`. No policy
  means exactly today's behaviour.

- [ ] **Step 1 (RED):** `test_no_policy_means_todays_retries` (a 503 backend, 3 retries: 4 attempts);
  `test_max_retries_zero_sends_one_attempt`; `test_a_deadline_before_the_first_attempt_sends_nothing`
  (raises `DeadlineReachedError`, `requests_sent == 0`); `test_a_deadline_during_backoff_stops_retrying`
  (fake clock; the second attempt is not sent); `test_a_cached_answer_is_returned_after_the_deadline`
  (Review Focus 3); `test_the_policy_is_unset_after_the_with_block_even_on_error` and
  `test_another_thread_sees_no_policy` (Review Focus 2).
- [ ] **Step 2:** Implement; GREEN; mutation-check the three branches (limit, attempt check, backoff
  check); full gate; stage; show; commit after OK.

### Task 2: The policy from the graph state, set per node
**Files:** Modify `app/graph/state.py`, `app/graph/build.py`, `app/graph/nodes.py` (the grading pool);
Test `tests/unit/graph/test_state.py`, `tests/unit/graph/test_policy.py` (new),
`tests/integration/test_chat.py`.

**Interfaces:**
- State field `max_llm_retries: int` (global; absent = no override). `initial_state(..., max_llm_retries: int | None = None)` sets it only when given.
- `policy_from_state(state: GraphState, clock: Clock) -> CallPolicy | None` in `state.py`: `remaining_s`
  is `deadline_at - clock()` when the state has a deadline; `max_retries` is the state's
  `max_llm_retries` when present; `None` when the state has neither (evaluation runners).
- In `build.py`, every node is registered through one helper that runs it as
  `with call_policy(policy_from_state(state, deps.clock)): return fn(state)` and turns a
  `DeadlineReachedError` into an empty update `{}` (the routers already send a timed-out question to
  the fallback because `_room` checks the deadline).
- The per-chunk grading pool submits through `contextvars.copy_context().run`.

- [ ] **Step 1 (RED):** `test_policy_from_state_is_none_without_a_deadline_or_override`;
  `test_deadline_passing_during_generate_ends_in_the_fallback_not_an_error` (Review Focus 1: a fake model
  that advances the fake clock past the deadline during generate; the reply is `partial` with the verified
  statements, or `timeout`, never an exception); `test_a_question_without_a_deadline_is_unchanged`
  (Review Focus 5); `test_per_chunk_grading_threads_see_the_policy` (Review Focus 4);
  `test_the_policy_does_not_leak_between_questions`; the state test adds `max_llm_retries` to the field set.
- [ ] **Step 2:** Implement; GREEN; run all graph, chat and Phase 4 to 7 tests unchanged; mutation-check;
  full gate; stage; show; commit after OK.

### Task 3: The quick check without retries; honest timeouts
**Files:** Modify `app/quickcheck.py`, `scripts/demo_quickcheck.py`, `app/ui/client.py`; Test
`tests/unit/test_quickcheck.py`, `tests/unit/test_ui_app.py`.

**Interfaces:** `generate_test_questions` runs under `call_policy(CallPolicy(max_retries=0))`;
`run_quick_check` passes `max_llm_retries=0` to `initial_state`; `quick_check_estimate(...)["max_requests"]`
is `1 + n * max_llm_calls_per_question` (61) whatever the retry setting; the script drops its "in the app"
line; `QUESTION_TIMEOUT` and `QUICK_CHECK_TIMEOUT` are re-derived from the bounds.

- [ ] **Step 1 (RED):** `test_the_question_writing_call_is_not_retried` (a 503 backend: raises after one
  request); `test_each_graph_run_carries_zero_retries` (the state passed to the graph);
  `test_estimate_is_61_whatever_the_retry_setting` (replaces the 244 test); the script test for the extra
  line is removed and `test_the_dry_run_prices_...` becomes "prices 61 and does not mention retries";
  `test_ui_waits_longer_than_the_slowest_gap_between_two_events` is recomputed (the worst gap is the
  question limit + one attempt + one rate wait = 300 s, covered by 360 s);
  `test_quick_check_timeout_covers_writing_plus_three_bounded_questions` (about 1,020 s, covered by 1,500 s).
- [ ] **Step 2:** Implement; GREEN; full gate; stage; show; commit after OK.

---

## Group B: 12 of the 19 Minor findings (0 requests)
The 7 that stay recorded: the ready-only filter after top-k; conversation titles and trace wording after a
delete; the two clocks must be one source; cache rows from a delete during a running question; error rows
without friendly hints; the "partly verified" label after a time-up; `CappedGraph` never triggering (its
comment is fixed in Task 4, the behaviour stays).

### Task 4: A stranger's first run
**Files:** Modify `app/ingestion/embed.py`, `app/ingestion/validate.py`, `scripts/demo_quickcheck.py`;
Test `tests/unit/test_embed.py`, `tests/security/test_uploads.py`, `tests/unit/test_quickcheck.py`.

- [ ] **Step 1 (RED):** `test_a_half_finished_model_download_is_reported_as_missing` (a snapshot folder with
  `config.json` but no `model.safetensors` raises `ModelsMissingError`); `test_a_child_error_that_cannot_be_unpickled_rejects_the_upload`
  (a validator that raises a class that cannot be pickled: `UploadRejectedError` with code `malformed`,
  not a 500); `test_the_script_prints_text_a_console_cannot_encode` (an ASCII stdout with strict errors:
  `main` returns 0 and never raises).
- [ ] **Step 2:** Implement (`ensure_local_models` also requires `config.json` and one weights file in the
  snapshot; `validate_with_timeout` turns any child failure other than `UploadRejectedError` into a
  `malformed` rejection; the script calls `sys.stdout.reconfigure(errors="replace")` when it can; a
  comment says the cap guarantee comes from the design); GREEN; full gate; stage; show; commit after OK.

### Task 5: A delete that can be retried, and no new text for a deleted document
**Files:** Modify `app/wiring.py`, `app/chat.py`, `app/storage/chats.py`; Test `tests/security/test_delete.py`,
`tests/integration/test_chat.py`, `tests/unit/test_chats.py`.

**Interfaces:** `AppServices.delete_document` order: ownership check (`ingestion.collection_of`, 404), then
`chats.store.remove_answers_citing`, then the ingestion delete, then the cache clear. New
`ChatStore.cites_missing_document(owner_id: str, citations: list[dict]) -> bool` and
`ChatStore.note_removed(owner_id: str, conversation_id: str, count: int = 1) -> None`.
`ChatService.ask_stream`: when the answer cites a document that no longer exists, the exchange is not
stored, the conversation's `removed_answers` goes up by one, and the reply is still returned (no message id).

- [ ] **Step 1 (RED):** `test_a_failure_in_the_chat_cleanup_leaves_the_document_and_a_retry_succeeds`;
  `test_a_delete_of_an_unknown_document_removes_no_answers`; `test_an_answer_citing_a_document_deleted_during_the_question_is_not_stored`
  (Review Focus 1 of group 8.1: a fake graph deletes the document before storing; no message stored,
  `removed_answers == 1`, reply returned); `test_an_answer_citing_existing_documents_is_stored_as_before`.
- [ ] **Step 2:** Implement; GREEN; mutation-check; full gate; stage; show; commit after OK.

### Task 6: The UI and the quick check's concurrency
**Files:** Modify `app/ui/streamlit_app.py`, `app/api/main.py`, `app/wiring.py`; Test `tests/unit/test_ui_app.py`,
`tests/integration/test_api.py`.

**Interfaces:** `save_feedback(client, message_id, key, previous)` restores `st.session_state[key]` to
`previous` when the save fails (the toast stays). `AppServices.quick_check_running: set[str]` with a lock;
`POST /documents/{id}/quick-check` answers 409 "A quick check of this document is already running." while
one runs and always releases the flag. When a quick check returns no rows the UI shows an info line.

- [ ] **Step 1 (RED):** `test_a_failed_feedback_save_puts_the_control_back` (AppTest with a failing client);
  `test_a_quick_check_with_no_rows_says_so`; `test_a_second_quick_check_of_the_same_document_is_refused_while_one_runs`;
  `test_the_flag_is_released_after_an_error`; `test_a_quick_check_of_another_document_is_not_blocked`.
- [ ] **Step 2:** Implement; GREEN; mutation-check; full gate; stage; show; commit after OK.

### Task 7: Tests that do not depend on the environment
**Files:** Modify `tests/unit/test_quickcheck.py`, `tests/integration/test_api.py`, `tests/unit/test_ui_app.py`.

- [ ] **Step 1:** The live-script tests build their settings from one explicit helper (no value read from
  exported `SELFRAG_*` variables); the API integration test replaces `services.graph` with a graph that
  answers `verified` and asserts the outcomes are exactly `["answered", "answered", "answered"]`; the
  "Traceback not in stderr" tautology is dropped. Check by running the quick-check tests with
  `SELFRAG_QUICK_CHECK_QUESTIONS=2 SELFRAG_MAX_LLM_CALLS_PER_QUESTION=7` exported: they still pass.
- [ ] **Step 2:** Full gate; stage; show; commit after OK.

### Task 8: Close the follow-up
- [ ] **Step 1:** Report `docs/learning/phase-8-followup.md` (what was built and why, the real bound now:
  past the deadline by at most one rate wait plus one attempt, about two minutes, instead of two calls'
  retry budgets), the 7 findings still recorded, D-076 results, PROGRESS.
- [ ] **Step 2:** One fresh review of the whole follow-up diff (most capable model), fixes test first;
  evidence digests equal "Evidence before".
- [ ] **Step 3:** Stage; show; commit after OK; the owner's approval; merge `--no-ff` on a separate yes.

## Requests
0 for the whole follow-up (every test uses a fake model). There is no live step.
