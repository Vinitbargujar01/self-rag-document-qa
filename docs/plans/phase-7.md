# Phase 7 (Evaluation): Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:executing-plans (inline, as in Phases 4 to 6), superpowers:test-driven-development for every code step, superpowers:requesting-code-review once on the offline build (Task 9), superpowers:verification-before-completion before every "done". Steps use `- [ ]`. No code, branch, commit or Gemini request until the owner approves this plan.

**Goal:** measure the system on the 83 benchmark questions against the D-040 targets, compare naive RAG, Self-RAG (vector) and Self-RAG full (hybrid + expansion + budget), and ablate expansion, revision and rewriting.

**Architecture:**
- **Runner:** `eval/phase7.py` with the CLI `scripts/run_phase7.py`. Each "arm" is a set of graph options over the read-only benchmark storage.
- **Reused code:**
  - the run loop with its cap, dry run, D-043 stop rules and resume (`eval/baseline_run.py`);
  - the follow-up call planning (`eval/memory_demo.py`);
  - judge-1 (`run_judge`), the scoring (`score_baseline`) and the retrieval metrics (`run_retrieval`).
- **Cache:** a separate cache file, so no development answer is reused.
- **Naive RAG:** the stored Phase 2 files.

**Tech stack:** Python 3.11, uv, LangGraph, pytest, ruff. No new library.

**Spec:** SPEC.md:94-98 and :117. Decisions: D-022, D-037, D-038, D-040, D-042, D-043, D-046, D-047, D-048, D-050, D-060, D-063, D-064, D-068.

## Context
Phases 0 to 6 and the pre-Phase-7 review are merged into `main` (`8e9af3d`, 1235 tests).
Phase 7 is the measurement the D-040 targets were set for.

**Owner decisions (2026-11-29, in chat):**
1. **Scope: the 3 main arms plus small ablations.**
   - Self-RAG (vector) and Self-RAG full run on all 83 questions.
   - Three ablations run on a 30-question subset: the 18 held back (D-048) plus the 12 demo questions.
   - Naive RAG is the stored baseline (0 requests).
2. **Judge:** the existing flash-lite judge-1, labelled "self-judged" (D-022). It is the same judge
   that scored naive RAG. The owner reads 20 judged answers; D-040 requires agreement of at least
   0.85. RAGAS is not added; this is a recorded gap from SPEC.md:97.
3. **One key** (`.env`), at the 450-per-day cap.

**Out of scope (recorded in D-069):**
- generated test questions and user feedback for uploaded documents (SPEC.md:99; a later phase);
- the stricter IsSUP rule (D-063 stays off);
- a reranker (rejected in D-046, so "full" means hybrid + expansion + budget, against SPEC.md:98's wording);
- tuning any threshold. Phase 7 reports; changes are proposed afterwards.

## Arms (same graph and prompts as `main`)
| Arm | Retrieval | Context (expansion + budget) | Revisions / rewrites | Questions |
|---|---|---|---|---|
| `naive` | vector top-5 (D-037) | — | — | 83, stored |
| `selfrag_vector` | vector, k 5 | off | 2 / 2 | 83 |
| `selfrag_full` | hybrid, keyword pool 4 (D-047) | on (D-046) | 2 / 2 | 83 |
| `abl_no_context` | hybrid | **off** (no expansion, no budget) | 2 / 2 | 30 |
| `abl_no_revision` | hybrid | on | **0** / 2 | 30 |
| `abl_no_rewrite` | hybrid | on | 2 / **0** | 30 |

- **Ablations** are compared with `selfrag_full` on the same 30 questions.
- **The 18 held-back questions** get their own "unseen" score in every arm.
- **Follow-ups (F01 to F07)** get their golden 2-turn `history` as the chat history, as in the
  Phase 5 demo. The app's `history_window` gives the same result on 2 short turns.
- **Graph settings** for every arm come from `group3_deps` (IsREL v2, the prompts in settings,
  overview over the stored summaries, comparison split, the 20-call limit,
  `condense_on_error="raise"` per D-043).

## Gemini requests
**Basis:** 5.6 LLM calls per question on average (4.8 demo and Phase 5 demo; maximum 8).
Identical prompts are reused across arms from the Phase 7 cache only. For example, every arm
shares the analyze call, and `abl_no_revision` and `abl_no_rewrite` repeat `selfrag_full` until
they diverge.

| Run | Estimate | Cap |
|---|---|---|
| `selfrag_full` answers | ~470 | 400 on day 1, then the rest (~70 to 90) |
| `selfrag_full` judge | 83 | 90 (next day: a 400 answer run plus 90 does not fit 450) |
| `selfrag_vector` answers | ≤ ~390 | 400 |
| `selfrag_vector` judge | ≤ 83 | 90 |
| ablation answers | ~150 / ≤60 / ≤60 | 200 / 120 / 120 |
| ablation judge | ≤ 90 | 100 |
| **Phase 7 total** | **~1,400 over about 4 Pacific days** | **hard stop at 2,000** |

**How a run is approved (D-042):**
- A run reserves each question's worst case: its known first call plus 19 more, up to the
  20-call limit. On a fresh cache the `selfrag_full` dry run shows about 1,660 reserved, while
  the real cost is about 470.
- The cap is checked per question against requests actually sent, so a 400 cap leaves at
  most about 19 unused.
- Every live run's dry run runs immediately before it. Its printed numbers (done, cached,
  minimum known, reservation, cap) are what the owner approves.
- Every run uses `SELFRAG_MAX_LLM_RETRIES=0` and follows the D-043 stop rules.
- Don't use the app on the same key on a live-run day.

## Global Constraints
- **Offline commands:** `env -u GOOGLE_API_KEY -u GEMINI_API_KEY HF_HUB_OFFLINE=1`, 0 requests.
  **Live commands:** `uv run --env-file .env`, run by the owner in Terminal.
- **Storage is read-only:**
  - `storage_fingerprint` must be unchanged after every run (D-037);
  - storage is opened only through `open_readonly`. `read_connection` and `chunk_lookup` are not
    used on `storage/`: `mode=ro` can still write `app.sqlite-shm` in WAL mode;
  - never open `eval/corpus/*`.
- **Phase 7 cache:** `eval/results/phase7/llm_cache.sqlite` (git-ignored under `eval/results/*`).
  The daily counter stays in `storage/llm.sqlite`.
- **Judge:** judge-1 (`JUDGE_VERSION`), as in `baseline_judged.jsonl`. **Pass rule:**
  `question_passes` (D-038).
- No new library. SPEC.md is unchanged.
- **Commits:** before every commit, stage, show `git status --short` and the staged list, then
  wait. Merge only with `--no-ff`, after the owner approves. Skills never commit, merge, branch
  or spend requests.

## Limits of this measurement (stated in the report, not hidden)
1. **Self-judged:** the judge and the generator are the same model family, so pass rates may be
   generous. The owner's 20-answer hand check is the check on that.
2. **Small samples:** 83 questions; only the 18 held back are unseen (3 per type); the
   ablations use 30. Hence the noise rule in Task 5.
3. **The development set is also the test set** for 65 of the 83 questions (D-040 note). The
   held-back score is the fair one.
4. **Estimates can move:** Google 503 outages can add days. The caps, the 450 per day and the
   2,000 stop still hold. Following D-043, a 503 skips its question and a later run retries it.
5. **Expansion has its first live use here.** If it hurts, `abl_no_context` shows it, and any
   change is proposed after Phase 7, not made during it.

## Execution
Inline, with superpowers:executing-plans (the owner's standing choice, as in Phases 4 to 6),
with test-driven development and verification on every task. One fresh reviewer on opus at
Task 9. The run stops for the owner's yes at every commit, at the 7.1 approval and at every live
run.

## Review Focus (each line has a test in the task named)
1. **Resume across days:** a run stopped by its cap or a 503 resumes without re-sending a done
   question. The dry run and the live run read the same cache (Tasks 1 and 3).
2. **Follow-up retrieval:** hit@5 and MRR use the arm's standalone question (Task 4).
3. **Citations of graph answers:** each citation is checked as quote-in-chunk and
   chunk-in-context. The context is the union over every pass (D-060), and overview `sum:`
   sources count (Task 3).
4. **Latency:** the D-040 p95 is processing time without the rate limiter's wait, on rows
   with 0 cached calls. The wait is reported separately (Tasks 3 and 5).
5. **Failed or skipped rows** are reported as missing, never as a refusal or an incorrect
   answer (Task 5).

---

## Group 7.1: offline build (0 requests; its own approval)

### Task 0: Branch, docs, decision
**Files:**
- Create: `docs/plans/phase-7.md` (this plan)
- Create: `docs/learning/phase-7.md` (goal, terms, empty results)
- Modify: `docs/learning/glossary.md`: arm, ablation, held-back score, self-judged, processing latency, reservation
- Modify: `docs/decisions.md`: D-069, recording the owner decisions, the arms, the cache, the out-of-scope items and the read-only context loader (the same `make_context_builder` as D-068's `app_context_builder`)

- [ ] `git checkout -b phase-7-evaluation main`.
- [ ] Run the full suite, ruff and `check_spec.py`. Expected: `1235 passed, 2 deselected`, clean, OK.
- [ ] Ledger: `.superpowers/sdd/phase-7/progress.md`. Its first line names `docs/plans/phase-7.md`.

### Task 1: A separate cache, read by dry runs too
**Files:**
- Modify: `app/config.py`, `app/llm.py`, `eval/baseline_run.py:188-192`, `eval/generate_demo.py:55-61`
- Test: `tests/unit/test_llm.py`, `tests/unit/test_baseline_run.py`

**Interfaces (produces):**
- **Setting:** `llm_cache_path: Path | None = None`. None means the usage database, as today.
- **`LLMClient(..., cache_store: UsageStore | None = None)`:** the cache reads and writes go to
  `cache_store or usage`. Counting, limits and `llm_attempts` stay on `usage`.
- **`LLMClient.cache_get(key) -> tuple[str, int, int] | None`:** used by `_is_cached` and
  `generate_demo`.

- [ ] **Tests:**
  - `test_a_separate_cache_starts_empty_and_keeps_the_counter`: the cache is in file B and the
    counter in file A goes up by 1. A client on an empty file C sends again.
  - `test_no_cache_path_keeps_todays_behaviour`.
  - `test_dry_run_reads_the_separate_cache`: `_is_cached` is True only for a key in the
    separate file.
- [ ] RED, then implement, then GREEN. Then the full suite.

### Task 2: Arms and their graph dependencies
**Files:** Create `eval/phase7.py`. Test: `tests/unit/test_phase7.py`.

**Interfaces (produces):**
- `Arm` (frozen dataclass): `name: str`, `retrieval_mode: Literal["vector", "hybrid"]`,
  `context: bool`, `max_revisions: int`, `max_rewrites: int`, `subset: bool`.
- `ARMS: dict[str, Arm]`, with the values of the Arms table, without `naive`.
- `SUBSET_IDS: tuple[str, ...]`: the held-back and demo IDs from `eval/holdout.json`, in
  golden order (30).
- `arm_questions(arm: Arm, golden: list[GoldenQuestion]) -> list[GoldenQuestion]`.
- `arm_config(deps: GraphDeps) -> dict`: `{"retriever": type name, "context": deps.context is not None, "max_revisions": ..., "max_rewrites": ...}`.
- `arm_deps(arm, settings, *, llm, vector, keyword, records, list_documents, overview, count_tokens) -> GraphDeps`:
  - it builds `group3_deps(...)` with
    `build_retriever(settings.model_copy(update={"retrieval_mode": arm.retrieval_mode}), vector, keyword)`;
  - it then applies `dataclasses.replace(..., max_revisions=..., max_rewrites=..., context=...)`;
  - when `arm.context` is on, the context is `make_context_builder(...)` over `records`, with
    the settings' expansion window and budget; otherwise it is None.

- [ ] **Tests:**
  - `test_five_arms_match_the_table`;
  - `test_subset_is_30_holdout_plus_demo`;
  - `test_vector_arm_has_vector_retrieval_and_no_context`;
  - `test_full_arm_context_adds_neighbors` (fake records);
  - `test_each_ablation_changes_one_setting`: `arm_config` of each ablation differs from
    `selfrag_full` in exactly one key.
- [ ] RED, then implement, then GREEN.

### Task 3: The answer stage of an arm
**Files:**
- Modify: `eval/phase7.py`, `eval/baseline_run.py` (`_run` and `FailureLedger` get `failures_path: Path | None = None`; None keeps today's path)
- Test: `tests/unit/test_phase7.py`, `tests/unit/test_baseline_run.py`

**Interfaces:**
- **Consumes:**
  - `_Job`, `_run`, `CallSpec`, `_check_live` and `RunReport` (`eval/baseline_run.py`);
  - `_pending` (`eval/analyze_demo.py:63`);
  - `_history`, the condense and analyze `CallSpec` pattern, `CALL_NODES`, `plan_counts` and
    `dry_run_verdict` (`eval/memory_demo.py:48`, `:193-246`, `:308-340`).
- **Produces:**
  `run_arm_answers(questions, *, arm: Arm, graph, llm, lookup: ChunkLookup, owner_id, collection_id, results_dir: Path, max_requests, max_llm_calls, dry_run=False, summary_snapshot=None) -> RunReport`.
  - **Writes** `results_dir/<arm>/answers.jsonl`. Failures go to the shared
    `results_dir/failures.jsonl`.
  - **First call:** each question's first known call is condense when it has history, otherwise
    analyze. The job reserves `max_llm_calls - 1` more.
  - **Graph run:** `graph.stream(state, {"recursion_limit": 50}, stream_mode="values")`. It keeps
    the final state and the union of every pass's `relevant_docs` chunk ids.
  - **Row fields:**
    - `id`, `type`, `question`, `standalone_question`, `history_turns`;
    - `answer`, `answer_kind`, `confidence`, `not_found` (`answer_kind == "not_found"`),
      `should_refuse`;
    - `llm_calls`, `cached` (`CALL_NODES`), `path`, `trace`, and `cost` (the sum of the
      trace's `cost`);
    - `citations`: one `{chunk_id, quote, in_context, quote_found}` per source of the verified
      statements. `in_context` means the chunk is in the pass union. `quote_found` is
      `quote_in_text(quote, lookup(...)[chunk_id].text)`, and False when the chunk is not
      found;
    - `latency_ms` (wall time), `waited_s` (the trace sum), and `processing_ms`, which is
      `latency_ms - 1000*waited_s`.

- [ ] **Tests (fake LLM, fake retriever):**
  - `test_rows_carry_scoring_fields`;
  - `test_followups_start_with_condense_and_store_the_standalone_question`;
  - `test_citations_are_checked_against_chunk_text`: an invented quote gives `quote_found` False;
  - `test_in_context_uses_the_union_of_passes`: the best pass is the first, then a rewrite;
  - `test_summary_citations_resolve` (a `sum:` source);
  - `test_processing_time_excludes_waits`;
  - `test_resume_skips_done_ids_and_the_cap_is_never_passed`;
  - `test_failures_go_to_one_shared_ledger`;
  - `test_dry_run_sends_nothing`.
- [ ] RED, then implement, then GREEN.

### Task 4: Judge and retrieval stages
**Files:**
- Modify: `eval/phase7.py`, `eval/baseline_run.py` (`run_judge` and `run_retrieval` get file-name parameters; the defaults are today's constants)
- Test: `tests/unit/test_phase7.py`

**Interfaces (produces):**
- `run_arm_judge(questions, *, arm, llm, results_dir, max_requests, dry_run=False, summary_snapshot=None) -> RunReport`.
  It reads `<arm>/answers.jsonl` and writes `<arm>/judged.jsonl` with judge-1.
- `run_arm_retrieval(questions, answers, *, arm, retriever, owner_id, collection_id, facts_by_id, results_dir) -> list[dict]`.
  - It is the first search only, with the arm's base retriever.
  - For a follow-up it passes `q.model_copy(update={"question": row["standalone_question"]})`.
  - It writes `<arm>/retrieval.jsonl`. 0 requests.

- [ ] **Tests:**
  - `test_judge_uses_the_arm_folder_and_judge_1`;
  - `test_baseline_file_names_unchanged`;
  - `test_followup_retrieval_uses_the_standalone_question`.
- [ ] RED, then implement, then GREEN.

### Task 5: Scoring and the report
**Files:**
- Modify: `eval/phase7.py`
- Create: `scripts/phase7_report.py`
- Test: `tests/unit/test_phase7.py`

**Interfaces (produces):**
- `score_arm(answers, judged, retrieval) -> dict` returns `score_baseline(...)` plus:
  - `llm_calls` median and maximum, and `cost` per question (mean and total);
  - `processing_latency` p50 and p95 over rows with `cached == 0`, with `waited_s` total and its
    p95 reported separately;
  - `confidence_accuracy`: the pass rate for each confidence label;
  - D-040's reported item "`not_found` flag vs answer text": in the graph arms the not-found
    text is generated from the flag (`NOT_FOUND` in `fallback`, `app/graph/nodes.py`), so they
    cannot disagree. The report states this and lists the stored naive mismatches (U06, T07).
    No new check is written: no 4.7 check exists in the code (verified);
  - `overview_modes`: for each overview question, the retrieve reason (document, collection or
    search). This is the D-064/D-065 "overview thresholds re-checked" item;
  - `held_back`: the same scores on the 18 held-back questions;
  - `missing`: IDs with no answer or no judgment, left out of every rate.
- `targets_table(scores: dict) -> list[dict]`: one row per D-040 target, with metric, baseline,
  target, value and met. The targets are hit@5, MRR, follow-up hit@5, overall pass, pass per
  type, should-refuse refused, false refusals, citation validity, latency p95, LLM calls median
  and judge agreement. Judge agreement is filled in by Task 6.
- `compare(scores_by_arm: dict[str, dict]) -> str`: a markdown table of naive, selfrag_vector
  and selfrag_full, plus the ablation deltas against selfrag_full on the 30 questions.
  - Every rate is shown with its count (for example "71/83").
  - **Noise rule:** a difference of 2 questions or fewer between two arms on the same questions
    is marked "within noise" and is never called an improvement. With 30 or 18 questions, one
    question is 3 to 6 points.
- `scripts/phase7_report.py` also prints the paraphrase-probe report for the vector and hybrid
  retrievers. It calls the existing `scripts/run_retrieval_eval.py --probes` path (Phase 3 open
  item, D-047), with 0 requests.

- [ ] **Tests:**
  - `test_score_arm_on_a_tiny_fixture` (hand-computed);
  - `test_missing_rows_are_not_refusals`;
  - `test_latency_uses_processing_time_of_uncached_rows`;
  - `test_targets_table_has_every_d040_target`;
  - `test_small_deltas_are_marked_within_noise` (a difference of 2 → "within noise"; 3 → shown as a change);
  - `test_naive_rescore_equals_the_stored_baseline_scores`: `pytest.skip` when the git-ignored
    results are absent. The builder check reproduced it exactly.
- [ ] RED, then implement, then GREEN.

### Task 6: The owner's hand check
**Files:**
- Modify: `eval/phase7.py`
- Create: `scripts/phase7_handcheck.py`
- Test: `tests/unit/test_phase7.py`

**Interfaces (produces):**
- `handcheck_sample(answers, seed=20261129, n=20) -> list[str]`: stratified by type, from
  `selfrag_full`, repeatable.
- `write_blind(path, ids, answers, golden)`: the question, the reference answer, the system's
  answer and a blank `verdict:` line. The judge's verdict is hidden.
- `agreement(filled: dict[str, str], judged: list[dict]) -> float`.

- [ ] **Tests:**
  - `test_sample_is_stratified_and_repeatable`;
  - `test_blind_file_hides_the_judge`;
  - `test_agreement_counts_matching_verdicts`.
- [ ] RED, then implement, then GREEN.

### Task 7: CLI
**Files:** Create `scripts/run_phase7.py`. Test: `tests/unit/test_run_phase7_cli.py`.

- [ ] **Usage:** `--arm NAME --stage answers|judge|retrieval (--dry-run | --max-requests N)`.
- [ ] **Setup:**
  - it opens `storage/app.sqlite` with `open_readonly` only;
  - `records = load_chunks(con, ...)`;
  - `lookup = lookup_from_records(records + summary records from sqlite_summaries(con))`;
  - the vector retriever is `open_retriever` (a Chroma copy) and the keyword retriever is
    `KeywordRetriever`, as in `scripts/demo_group3.py`;
  - `count_tokens = get_tokenizer(settings.embedding_model).count` (`app/ingestion/chunk.py`, as in
    `scripts/run_retrieval_eval.py:99`);
  - the settings get `llm_cache_path=eval/results/phase7/llm_cache.sqlite`.
- [ ] **Live runs are refused** unless `SELFRAG_MAX_LLM_RETRIES=0` and the cap is at most today's
  remaining budget. `storage_fingerprint` is checked before and after.
- [ ] **The dry run prints:** done, cached, minimum known, reservation and the cap verdict
  (`plan_counts`, `dry_run_verdict`).
- [ ] **Tests:**
  - `test_live_needs_retries_0`;
  - `test_cap_over_remaining_budget_refused`;
  - `test_dry_run_prints_the_plan`;
  - `test_unknown_arm_or_stage_refused`.

### Task 8: Offline dry runs (0 requests)
- [ ] Run `--dry-run` for every arm and stage, with the key variables unset.
- [ ] Ledger the printed plans. Only the first live run's plan (`selfrag_full` answers) is
  final; every later run gets a new dry run right before it.
- [ ] Run `scripts/usage.py`. Expected: unchanged.

### Task 9: Review and commit 7.1
- [ ] One fresh reviewer: superpowers:requesting-code-review, opus, read-only, on the branch
  diff, with this Review Focus.
- [ ] Critical and Important findings are fixed test first. Minor findings are ledgered.
- [ ] Full suite, ruff and `check_spec.py`. Then the staged list, the owner's yes, the commit,
  and the **owner's approval of 7.1**.

## Group 7.2: live runs (each one is its own yes; the owner runs them in Terminal)
| # | Run | Cap |
|---|---|---|
| 10a | `selfrag_full` answers | 400 |
| 10b | `selfrag_full` answers, the rest, then `selfrag_full` judge | per dry run, then 90 |
| 11 | `selfrag_vector` answers, then `selfrag_vector` judge (separate days if needed) | 400, then 90 |
| 12 | 3 ablation answer runs, then the ablation judge | 200 / 120 / 120, then 100 |

- [ ] **Each run:**
  - its dry run, immediately before it, prints what the owner approves (D-042);
  - it stops at the first failure and reports Google's status and message;
  - the retrieval stages follow offline (0 requests).
- [ ] **Owner's hand check:** fill in `eval/results/phase7/handcheck_blind.md` (20 answers), then
  run `scripts/phase7_handcheck.py --score`. Target: agreement of at least 0.85.

## Group 7.3: report and approval
- [ ] `scripts/phase7_report.py` writes `eval/results/phase7/scores.json` and prints:
  - the comparison table;
  - the D-040 targets table;
  - the held-back scores;
  - the ablation deltas;
  - confidence calibration;
  - the overview modes;
  - the paraphrase probes.
- [ ] `docs/learning/phase-7.md`, sections (a) to (g), with 3 checkpoint questions (answers
  withheld). It covers targets missed (with question IDs) and the recorded gaps: self-judged,
  no RAGAS, and the 83 questions used for development except the held-back 18.
- [ ] D-069 results, PROGRESS, glossary.
- [ ] Full suite, ruff and `check_spec.py`, then the owner's approval, then the `--no-ff` merge.

## Verification
- **Offline:** `HF_HUB_OFFLINE=1 uv run pytest -q`, ruff and `check_spec.py`; every dry run
  prints its plan; `scripts/usage.py` is unchanged after 7.1.
- **Live:**
  - each run's report shows requests within its cap, failures explained, and an unchanged
    storage fingerprint;
  - `scripts/usage.py` matches the sum of the reports;
  - the Phase 7 total stays at or under 2,000.
- **Result:** `scripts/phase7_report.py` produces the comparison and targets tables, and the
  hand-check agreement comes from the owner's labels.
