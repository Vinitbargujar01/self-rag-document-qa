# Phase 8 (Hardening) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans (the owner's
> standing choice, as in Phases 4 to 7) to implement this plan task by task, with
> superpowers:test-driven-development on every task. Steps use checkbox (`- [ ]`) syntax.

**Goal:** Make the app safe and predictable for a stranger running their own copy, and add
feedback and an on-demand quick check (D-073).

**Architecture:** Three groups on branch `phase-8-hardening`, each ending with the owner's
approval: 8.1 hardening (0 requests), 8.2 feedback (0 requests), 8.3 quick check (one live
check, at most 61 requests, its own yes; cut rule). Changes stay in the app's code paths
(`app/`, `scripts/run_app.sh`, the UI); evaluation code and evidence are not touched.

**Tech Stack:** Python 3.11, FastAPI, Streamlit 1.67 (`st.feedback`), SQLite, LangGraph,
pytest. No new libraries.

**Spec:** [phase-8-design.md](phase-8-design.md) (read it first), SPEC.md, CLAUDE.md.

## Global Constraints
- Offline tests only: `env -u GOOGLE_API_KEY -u GEMINI_API_KEY HF_HUB_OFFLINE=1 uv run pytest -q`.
- Lint: `uv run ruff check --no-cache . && uv run ruff format --check .`; spec: `uv run python scripts/check_spec.py`.
- Never touch `storage/` (benchmark), its `llm_cache` rows, or `eval/results/phase7/`.
- Commits: stage, show `git status --short` and the staged list, wait for the owner's OK.
- Settings and limits live in `app/config.py`; prompts in `app/prompts.py` (any domain, rules 6 and 14).
- Live requests: only Task 12, after its dry run and the owner's yes; retries 0, D-043 stop rules.
- Upload limit 50 MB (`max_file_bytes`); question time limit 180 s; quick check 3 questions.

## Review Focus
1. **Delete during a running question:** a question that already retrieved the deleted
   document finishes; its new answer cites a document that no longer exists. Expected: the
   answer is stored, then shown with the citation marked deleted (existing read-time rule).
   Test in Task 2.
2. **A deleted document cited together with a kept one in one answer:** the whole answer and
   its question go (option A), the other answers stay. Test in Task 2.
3. **Time limit reached during the last allowed call:** the check runs between steps, so a
   question can overrun by one call (up to 60 s) plus rate waits; the UI's wait (300 s) must
   cover 180 + 60 s. Test in Task 6.
4. **Upload of exactly 50 MB and of 50 MB + 1 byte:** the first is accepted by size, the second
   refused with 413, and the UI states the same limit. Test in Task 7.
5. **Quick check on a document with no summary, or with no key:** a plain message, 0 requests.
   Test in Task 11.

---

## Group 8.1: hardening (0 requests)

### Task 0: Docs, evidence hash, decision
**Files:** Create `docs/learning/phase-8.md`, `scripts/evidence_hash.py`, `tests/unit/test_evidence_hash.py`; Modify `docs/learning/glossary.md`, `docs/decisions.md`, `docs/PROGRESS.md`.

**Interfaces:** Produces `evidence_hash(root: Path) -> dict[str, str]` with keys
`"benchmark_cache_rows"` (SHA-256 over `llm_cache` rows of `storage/llm.sqlite`, ordered by key),
`"benchmark_storage"` (one digest of `eval.baseline_run.storage_fingerprint(storage)`: every file under `storage/` except `llm.sqlite*`), `"phase7_results"` (hash over
`eval/results/phase7/**` file names and bytes, sorted). CLI prints them as JSON.

- [ ] **Step 1:** Test `test_evidence_hash_ignores_the_usage_counter`: in a temp copy, adding a
  `usage` row leaves `benchmark_cache_rows` equal; adding an `llm_cache` row changes it. RED.
- [ ] **Step 2:** Implement `scripts/evidence_hash.py`; GREEN.
- [ ] **Step 3:** Run `env -u GOOGLE_API_KEY -u GEMINI_API_KEY uv run python scripts/evidence_hash.py`
  and paste its output into `docs/learning/phase-8.md` under "Evidence before" (0 requests).
- [ ] **Step 4:** Docs: phase goal in 5 sentences and new terms in `phase-8.md`; glossary
  entries (deadline, cache scope, feedback signal, quick check); D-075 (Phase 8 design approved,
  links both plan files); PROGRESS line.
- [ ] **Step 5:** Full suite, lint, spec; stage; show list; commit after OK.

### Task 1: The app's own cache file, and a safe clear
**Files:** Modify `app/config.py`, `app/llm.py`, `app/wiring.py`; Test `tests/unit/test_app_cache.py`.

**Interfaces:**
- Settings: `question_time_limit_seconds: float = 180.0`, `validate_timeout_seconds: float = 30.0`, `quick_check_questions: int = 3`.
- `app_settings(settings: Settings) -> Settings` in `app/wiring.py`: a copy with `llm_cache_path = settings.storage_dir / "llm_cache.sqlite"` when it is None; `build_app_services` uses it.
- `UsageStore.clear_cache() -> int` (deletes `llm_cache` rows, returns how many).
- `LLMClient.clear_cache() -> int`; raises `CacheScopeError` (new, in `app/llm.py`) when the cache store's path equals `settings.usage_db_path`.

- [ ] **Step 1:** Tests: `test_app_uses_its_own_cache_file` (services built on a temp
  `storage_dir` → cache path is `<tmp>/llm_cache.sqlite`, counter path unchanged);
  `test_clear_cache_refuses_the_shared_usage_file` (raises `CacheScopeError`, row count unchanged);
  `test_clear_cache_keeps_the_counter` (usage rows stay, cache rows → 0). RED.
- [ ] **Step 2:** Implement; GREEN. Run `tests/integration/test_wiring.py` too.
- [ ] **Step 3:** Stage; show; commit after OK.

### Task 2: Delete removes the document's answers and clears the app cache
**Files:** Modify `app/storage/db.py` (migration), `app/storage/chats.py`, `app/wiring.py`,
`app/api/main.py` (delete endpoint), `app/ui/streamlit_app.py`, `app/ui/client.py`; Test
`tests/security/test_delete.py`, `tests/unit/test_chats.py`, `tests/unit/test_ui_app.py`.

**Interfaces:**
- Column `conversations.removed_answers INTEGER NOT NULL DEFAULT 0`, added by `_migrate`
  (same pattern as `DOCUMENT_COLUMNS`); returned by `list_conversations` and `conversation`.
- `ChatStore.remove_answers_citing(owner_id: str, document_id: str) -> int`: in one
  transaction, deletes each assistant message whose `citations_json` names `document_id`, and
  the user message just before it (`seq - 1`), and adds the count to `removed_answers`.
- `AppServices.delete_document(owner_id: str, document_id: str) -> dict` →
  `{"deleted": id, "answers_removed": int, "cache_rows_cleared": int}`: ingestion delete, then
  chats, then `llm.clear_cache()`. `DELETE /documents/{id}` returns this dict.
- UI: a conversation with `removed_answers > 0` shows "N answer(s) removed: their source was deleted."

- [ ] **Step 1:** Tests (RED): `test_delete_removes_answers_citing_the_document_and_their_questions`;
  `test_answer_citing_deleted_and_kept_documents_is_removed` (Review Focus 2);
  `test_answers_citing_other_documents_stay`; `test_removed_count_is_recorded`;
  `test_history_and_listing_work_with_gaps_in_seq`; `test_delete_clears_the_app_cache_only`;
  `test_answer_finished_after_delete_shows_citation_deleted` (Review Focus 1);
  `test_conversation_shows_removed_answers_note` (AppTest); `test_migration_adds_column_to_old_db`.
- [ ] **Step 2:** Implement; GREEN. Re-run `tests/security/` and `tests/integration/test_api.py`.
- [ ] **Step 3:** Stage; show; commit after OK.

### Task 3: Only ready documents are searchable in the app
**Files:** Modify `app/retrieval/naive.py`, `app/retrieval/live.py`; Test `tests/unit/test_live_retrieval.py` (new).

**Interfaces:** `load_chunks(con, owner_id, collection_id, *, ready_only: bool = False)`: with
True, joins `documents` and keeps `status = 'ready'`. Live retrievers pass True; snapshot
callers keep the default, so evaluation code is unchanged.

- [ ] **Step 1:** Tests (RED): `test_processing_and_failed_documents_are_not_searchable`
  (both live retrievers, fake embedder); `test_snapshot_loader_default_is_unchanged`.
- [ ] **Step 2:** Implement; GREEN; stage; show; commit after OK.

### Task 4: No document stays "processing"
**Files:** Modify `app/ingestion/service.py` (`_run_job`); Test `tests/integration/test_ingest.py`.

**Interfaces:** `_run_job` puts everything after the attempt count, including reading
`parse_report`, inside the try; any exception ends with job and document `failed` and a plain
`error` text (no traceback).

- [ ] **Step 1:** Test (RED): `test_error_before_parsing_marks_the_document_failed` (stored
  `parse_report` is not valid JSON → status `failed`, error text present, no "Traceback").
- [ ] **Step 2:** Implement; GREEN; stage; show; commit after OK.

### Task 5: File validation runs with a time limit
**Files:** Create `app/ingestion/child.py`; Modify `app/ingestion/parse.py`,
`app/ingestion/validate.py`, `app/ingestion/service.py`; Test `tests/security/test_uploads.py`,
`tests/helpers.py` (a module-level slow validator, picklable for spawn).

**Interfaces:**
- `run_in_child(target: Callable, args: tuple, timeout: float, on_timeout: Callable[[], Exception])`
  in `child.py`: the spawn-and-kill logic moved out of `parse_with_timeout`, which now calls it
  (behaviour unchanged). Exceptions raised in the child come back as the same type and message.
- `validate_with_timeout(filename: str, data: bytes, settings: Settings, target=validate_upload) -> Validated`;
  timeout `settings.validate_timeout_seconds`; on timeout `UploadRejectedError("checking the file took longer than 30 s")`.
  `IngestionService.upload` calls it.

- [ ] **Step 1:** Tests (RED): `test_a_file_that_hangs_validation_is_rejected` (slow target,
  timeout 1 s); `test_validation_errors_come_back_unchanged` (bad magic bytes, same message as
  today); the existing parse-timeout tests stay green.
- [ ] **Step 2:** Implement; GREEN; stage; show; commit after OK.

### Task 6: A time limit per question
**Files:** Modify `app/graph/state.py`, `app/graph/routing.py`, `app/graph/build.py`,
`app/graph/nodes.py` (fallback), `app/chat.py`; Test `tests/unit/graph/test_routing.py`,
`tests/unit/graph/test_fallback.py`, `tests/integration/test_chat.py`, `tests/unit/test_ui_app.py`.

**Interfaces:**
- State field `deadline_at: float` (global, never reset; absent = no limit, so evaluation
  runners are unchanged). `initial_state(..., deadline_at: float | None = None)`.
- `GraphDeps.clock: Callable[[], float] = time.monotonic`; routers get `now` through the same
  `partial` as `max_llm_calls`; `_room(state, calls, max_llm_calls, now)` is False when
  `now() >= state["deadline_at"]`.
- `ChatService(..., clock: Callable[[], float] = time.monotonic)` sets
  `deadline_at = clock() + settings.question_time_limit_seconds`.
- Fallback: when time is up and nothing is verified, the answer is
  `TOO_SLOW = "This question took longer than the time limit ({seconds} s), and nothing was verified in time. Try again, or ask about fewer documents."`;
  with verified statements it shows them as now; the trace reason says "time limit reached".

- [ ] **Step 1:** Tests (RED): `test_time_up_routes_every_router_to_fallback`;
  `test_no_deadline_means_no_time_limit`; `test_time_up_with_nothing_verified_says_too_slow`;
  `test_time_up_keeps_verified_statements`; `test_chat_sets_deadline_from_settings` (fake clock);
  `test_ui_waits_longer_than_limit_plus_one_call` (`QUESTION_TIMEOUT >= 180 + llm_timeout_seconds`, Review Focus 3).
- [ ] **Step 2:** Implement; GREEN; run all graph and Phase 7 tests; stage; show; commit after OK.

### Task 7: Real upload limit in the UI, and a clear missing-model message
**Files:** Modify `.streamlit/config.toml`, `app/ingestion/embed.py`, `app/api/main.py`
(`create_from_env`); Test `tests/unit/test_ui_theme.py`, `tests/unit/test_embed.py` (or the
existing embed test file), `tests/integration/test_api.py`.

**Interfaces:**
- `[server] maxUploadSize = 50` (MB).
- `ensure_local_models(model_name: str) -> None` in `embed.py`: loads the model with the hub
  offline; on failure raises `ModelsMissingError("Local models are missing. Run: uv run python scripts/fetch_models.py")`.
  `create_from_env` calls it first and exits with that one line, no traceback.

- [ ] **Step 1:** Tests (RED): `test_streamlit_upload_limit_matches_the_server`
  (`maxUploadSize * 1024 * 1024 == max_file_bytes`); `test_upload_at_limit_and_one_byte_over`
  (Review Focus 4); `test_missing_local_model_names_the_fetch_command` (model name that is not
  cached, HF offline); the existing no-key test in `tests/integration/test_api.py` stays green
  (a question without a key gets a plain refusal, not a stack trace).
- [ ] **Step 2:** Implement; GREEN; stage; show; commit after OK.

### Task 8: Close group 8.1
- [ ] **Step 1:** Full suite, lint, spec; `scripts/evidence_hash.py` equals "Evidence before".
- [ ] **Step 2:** One fresh code review of the group diff (superpowers:requesting-code-review);
  fix important findings test first.
- [ ] **Step 3:** Report section 8.1 in `phase-8.md` (built, why, how to run, test and lint
  output, rules covered: 19 to 21, 13); owner's manual check list (0 requests): upload box says
  50 MB; delete a document cited in a chat and see the note.
- [ ] **Step 4:** Stage; show; commit after OK; **stop for the owner's approval of 8.1.**

## Group 8.2: feedback (0 requests)

### Task 9: Thumbs up or down, stored with the answer
**Files:** Modify `app/storage/db.py`, `app/storage/chats.py`, `app/api/main.py`,
`app/ui/client.py`, `app/ui/streamlit_app.py`; Test `tests/unit/test_chats.py`,
`tests/security/test_api.py`, `tests/integration/test_api.py`, `tests/unit/test_ui_app.py`.

**Interfaces:**
- Column `messages.feedback TEXT CHECK (feedback IN ('up', 'down'))`, by `_migrate`.
- `ChatStore.set_feedback(owner_id: str, message_id: str, value: Literal["up", "down"] | None) -> None`;
  `NotFoundError` (`app/ingestion/service.py`) for an unknown message, another owner's, or a user message.
- `PUT /messages/{message_id}/feedback` with body `{"value": "up" | "down" | null}` →
  `{"id": message_id, "feedback": value}`; message listings include `feedback`.
- `ApiClient.set_feedback(message_id: str, value: str | None) -> dict`; UI: `st.feedback("thumbs")`
  under each assistant answer, preset from the stored value, saved on change.

- [ ] **Step 1:** Tests (RED): `test_feedback_set_change_and_clear`;
  `test_feedback_refused_for_user_messages_and_other_owners`; `test_feedback_round_trip_via_api`;
  `test_answer_shows_feedback_control_with_stored_value` (AppTest); `test_migration_adds_feedback_column`.
- [ ] **Step 2:** Implement; GREEN; full suite, lint, spec; report section 8.2 with the owner's
  manual check (0 requests: thumbs up, change to down, clear, reload and see the value kept);
  stage; show; commit after OK; **stop for the owner's approval of 8.2.**

## Group 8.3: quick check (one live check, at most 61 requests; cut rule)

### Task 10: Test questions from a summary
**Files:** Create `app/quickcheck.py`; Modify `app/prompts.py`; Test `tests/unit/test_quickcheck.py`.

**Interfaces:**
- `QUICKCHECK_VERSION = "quickcheck-1"`, `QUICKCHECK_SYSTEM` (includes `DATA_NOT_INSTRUCTIONS`),
  `QUICKCHECK_USER` with fields exactly `{summary, n}`.
- `class TestQuestions(BaseModel): questions: list[str]` (description matches the prompt, rule 7).
- `generate_test_questions(llm: LLMClient, summary: str, n: int) -> list[str]`: one
  `llm.structured("generator", TestQuestions, ..., QUICKCHECK_VERSION, label="quick check")`;
  strips, drops empty and duplicate questions, keeps at most `n`.

- [ ] **Step 1:** Tests (RED): `test_quickcheck_prompt_fields`; `test_quickcheck_prompt_treats_summary_as_data`;
  `test_quickcheck_prompt_has_no_domain_words` (existing rule 14 helper);
  `test_questions_are_cleaned_and_cut_to_n` (fake LLM returns 5 with a duplicate and a blank).
- [ ] **Step 2:** Implement; GREEN; stage; show; commit after OK.

### Task 11: Run the check, API and UI
**Files:** Modify `app/quickcheck.py`, `app/api/main.py`, `app/ui/client.py`,
`app/ui/streamlit_app.py`; Test `tests/unit/test_quickcheck.py`, `tests/integration/test_api.py`,
`tests/unit/test_ui_app.py`.

**Interfaces:**
- `quick_check_estimate(settings: Settings) -> dict` → `{"questions": n, "max_requests": 1 + n * max_llm_calls_per_question, "typical_requests": 1 + n * 5}` (61 and 16 with the defaults).
- `QuickCheckRow = TypedDict("QuickCheckRow", {"question": str, "outcome": Literal["answered", "partly answered", "not found", "error"], "answer": str, "citations": list[dict]})`.
- `run_quick_check(*, llm, graph, summary: str, owner_id: str, collection_id: str, document_id: str, n: int, deadline_s: float, clock=time.monotonic) -> list[QuickCheckRow]`:
  questions from Task 10, each run through `graph` with `doc_ids=[document_id]` and its own
  deadline; `answer_kind` verified → "answered", partial → "partly answered", not_found → "not found";
  nothing is written to the chat tables.
- `GET /documents/{id}/quick-check-estimate`; `POST /documents/{id}/quick-check` (needs a key,
  holds it like `/ask`; 409 if the document has no summary: "Make the summary first").
- UI: "Quick check" under each ready document → shows the estimate and a Confirm button →
  a table of question, outcome and answer. Disabled without a key.

- [ ] **Step 1:** Tests (RED): `test_estimate_defaults_are_61_and_16`; `test_outcomes_map_from_answer_kind`;
  `test_quick_check_writes_no_conversation`; `test_no_summary_gives_plain_message_and_no_request`
  and `test_no_key_is_refused_with_no_request` (Review Focus 5); `test_other_owner_document_is_404`;
  `test_quick_check_button_shows_estimate_before_running` (AppTest).
- [ ] **Step 2:** Implement; GREEN; stage; show; commit after OK.

### Task 12: Live check (owner runs it; its own yes)
**Files:** Create `scripts/demo_quickcheck.py`; Test `tests/unit/test_quickcheck.py`.

**Interfaces:** `scripts/demo_quickcheck.py --document NAME (--dry-run | --max-requests N)`,
with `SELFRAG_STORAGE_DIR=appdata`: prints the estimate and today's usage; a live run stops at
the cap and on the first failure (D-043) and prints Google's status and message.

- [ ] **Step 1:** Test (RED): `test_demo_dry_run_sends_nothing` (fake LLM, `requests_sent == 0`).
- [ ] **Step 2:** Implement; GREEN; dry run by Claude (0 requests); stage; show; commit after OK.
- [ ] **Step 3:** Owner's yes; owner runs, in Terminal:
  `HF_HUB_OFFLINE=1 SELFRAG_MAX_LLM_RETRIES=0 SELFRAG_STORAGE_DIR=appdata uv run --env-file .env python scripts/demo_quickcheck.py --document halcyon7_user_manual.docx --max-requests 61`.
- [ ] **Step 4:** Record results in `phase-8.md`; `evidence_hash.py` equals "Evidence before".

### Task 13: Close Phase 8
- [ ] **Step 1:** Full suite, lint, spec, evidence hash; one fresh review of the 8.2 + 8.3 diff.
- [ ] **Step 2:** Report `phase-8.md` sections (a) to (g), 3 checkpoint questions (answers
  withheld); design-rule tracker rows; PROGRESS; D-075 results line.
- [ ] **Step 3:** Stage; show; commit after OK; owner's approval; merge `--no-ff` on a yes.

## Cut rule (D-073)
If Phase 8 runs long, Tasks 10 to 12 move to a recorded gap (a D-entry and a README line);
Tasks 0 to 9 do not depend on them.
