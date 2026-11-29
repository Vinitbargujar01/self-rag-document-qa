# Pre-Phase-7 Review: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:executing-plans (inline, as in Phases 4 to 6), with superpowers:test-driven-development for every code step, superpowers:requesting-code-review for the fresh whole-pipeline reviewer (Task 3) and superpowers:verification-before-completion before every "done". Steps use `- [ ]`.

**Goal:** before Phase 7 spends about 580 requests, prove that answers cannot leak into the evaluation, find and fix real pipeline defects, and finish the small app items. **0 Gemini requests.**

**Architecture:**
- Guard tests lock in what a read-only audit can show today: no golden data in `app/`, held-back questions untouched, "verified" only after IsSUP and IsUSE.
- One fresh reviewer on the most capable model reads the whole pipeline. Critical and Important findings are fixed test first.
- The small UI and script items follow. The spec is unchanged.

**Tech stack:** Python 3.11, uv, pytest, ruff, LangGraph, Streamlit AppTest, bash. No new library.

**Spec:** `docs/SPEC.md` (rules 3, 14, 19, 20, 21; the benchmark and its held-back set). Decisions D-040, D-048, D-064, D-066.

## Already checked, read-only, during planning (2026-11-29)
- **Held-back set:** 18 questions in `eval/holdout.json`, chosen by D-048. Their text (first 60
  characters) and their IDs appear in none of `app/prompts.py`, `tests/graders/*.jsonl` (12
  files), `eval/overview_probes.jsonl` or `eval/paraphrase_probes.jsonl`. Task 1 turns this
  into a permanent test.
- **Demo scripts:**
  - `eval/memory_demo.py:47` uses F01 to F04 and excludes F05 to F07;
  - `eval/followup_demo.py:45` and `eval/issup_fix_demo.py:23` use T04 and T07, which are
    demo questions, not held back;
  - `eval/analyze_demo.py:47` reads the demo list from `holdout.json`.
- **Cache key:** model, messages, temperature, schema and prompt version (`app/llm.py:338-348`).
  It replays only an identical prompt, retrieved chunks included. It is on by default
  (`app/config.py:163`).
- **"Verified" is set in one place:** `app/graph/nodes.py:963`, only when IsUSE says
  "useful". `is_use` makes no call and returns "not_useful" when nothing is verified
  (`:945`). `fallback` (`:1068-1094`) only gives "partial" or "not_found". `chat.py:57` stores
  only the kinds that may be shown.
- **Rule 14:** `tests/unit/test_no_domain_words.py` already scans `app/`.
- **The small items are at:**
  - report: `app/ui/streamlit_app.py:238` (`st.json`);
  - uploader: `:208`;
  - sidebar count: `:132`;
  - key listing without a timeout: `app/keys.py:167-176`;
  - plurals: `nodes.py:259, 306, 646, 777, 908, 1080`;
  - double stop: `scripts/run_app.sh:51-56` (`trap stop INT TERM EXIT` runs twice on Ctrl-C).
- **UNVERIFIED:** that `google.genai` accepts `http_options=types.HttpOptions(timeout=<ms>)`
  on `genai.Client`. Checked in the installed package in Task 4 before use.

## Global Constraints
- **0 Gemini requests.** Every command runs with `env -u GOOGLE_API_KEY -u GEMINI_API_KEY HF_HUB_OFFLINE=1`.
- Never read, print or commit `.env`. Never open or edit `eval/corpus/*`.
- No new libraries. SPEC.md is unchanged; if a fix would need a spec change, stop and ask.
- No benchmark names or codes in `app/` (rule 14).
- Before every commit: stage, show `git status --short` and the staged list, then wait for
  the owner's yes. Never stage `appdata/`, `/storage`, `.env` or `.claude/skills/ui-ux-pro-max`.
- Skills never commit, merge, branch or spend requests on their own. Merge only with
  `--no-ff`, after the owner approves.

## Review Focus (for the Task 3 reviewer, and each gets a test if it is uncovered)
1. **The 20-call limit is reached mid-revision.** The fallback must show only statements
   verified in an earlier pass, labelled "partial", never "verified".
2. **Condensing fails** (the call errors with `condense_on_error="continue"`). The question
   runs on the user's own words and still needs IsSUP and IsUSE before "verified".
3. **A document is deleted while a conversation cites it.** Old messages show "document
   deleted". A new answer never cites the deleted chunks: no hit from the vector or the
   keyword index.
4. **An upload or a delete happens during a question.** There is no crash and no citation of a
   half-indexed or removed chunk (`app/retrieval/live.py`).
5. **The rewrite loop.** Every route out of `rewrite_question` ends: the caps on rewrites and
   revisions hold for every intent, overview and comparison included.

---

### Task 0: Branch, plan copy and ledger
**Files:**
- Create: `docs/plans/pre-phase-7-review.md` (a copy of this plan)
- Create: `.superpowers/sdd/pre-phase-7-review/progress.md` (ledger, git-ignored)

- [ ] `git checkout -b pre-phase-7-review main`
- [ ] Run the full suite. Expected: `1210 passed, 2 deselected`. Run ruff and `check_spec.py`. Expected: clean, OK.
- [ ] Write the ledger's first line: `# SDD ledger — plan: docs/plans/pre-phase-7-review.md`.

### Task 1: Evaluation-isolation guard tests (leak audit A1 to A3)
**Files:**
- Create: `tests/security/test_eval_isolation.py`

**Interfaces:** produces `held_back_ids() -> set[str]` and `scan_texts(paths, needles) -> dict[str, set[str]]`, both test-local helpers.

- [ ] **Write the tests.**
  - `test_app_never_imports_eval()`: an AST scan of `app/**/*.py` finds no `import eval…` or `from eval…`.
  - `test_only_config_names_the_golden_and_holdout_files()`: outside `app/config.py`, no file under `app/` contains `golden_path`, `golden.jsonl` or `holdout`.
  - `test_held_back_questions_appear_in_no_prompt_or_grader_case()`: the 60-character question prefixes and the IDs (as whole words) of the 18 IDs from `eval/holdout.json` are absent from `app/prompts.py`, `tests/graders/*.jsonl`, `eval/overview_probes.jsonl` and `eval/paraphrase_probes.jsonl`.
  - `test_demo_question_lists_skip_the_held_back_set()`: `memory_demo.FOLLOWUP_IDS`, `followup_demo.DEMO_IDS`, `issup_fix_demo.DEMO_IDS` and the IDs from `analyze_demo.demo_questions(load_golden(...))` do not overlap the held-back IDs.
  - `test_the_scans_catch_planted_leaks(tmp_path)`: a planted `from eval import x` and a planted held-back question are both reported.
- [ ] **Run them.** Expected: all pass, because planning found the code clean. The planted-leak test is the proof that the scans can fail. Temporarily break one scan (for example, an empty needle list) and watch it fail, then restore it. Ledger the RED→GREEN.
- [ ] Run the full suite. Expected: 1215 passed.

### Task 2: Trust tests ("verified" label and cache, A4 and A6)
**Files:**
- Modify: `tests/integration/test_wiring.py` or a new `tests/integration/test_answer_trust.py`, whichever already holds the graph-with-fake-LLM fixture (`tests/api_helpers.py` and the group3 fixtures).
- Modify: `tests/unit/test_llm.py`

- [ ] **Write the tests.** Each one is added only if a search with `grep -rn` of `tests/` shows the case is not already covered; the ledger names any existing test that covers it.
  - `test_no_support_never_ends_verified`: the fake IsSUP says `no_support` for every pass. The final `answer_kind` is "not_found" or "partial", and the trace contains `fallback`.
  - `test_not_useful_never_ends_verified`: IsSUP says fully supported, IsUSE says `not_useful`. The answer is not "verified".
  - `test_call_limit_mid_revision_shows_only_verified_statements` (Review Focus 1): the limit is set to the number of calls up to the second revision. The answer is "partial", and its statements equal the first pass's verified statements.
  - `test_condense_error_still_needs_issup` (Review Focus 2): condense raises and the run continues. `answer_kind` is "verified" only if the fake IsSUP and IsUSE both passed.
  - `test_cache_key_differs_when_retrieved_chunks_differ`: same question, two different chunk lists. The two `cache_key(...)` results differ.
- [ ] **Run them.** A test that fails shows a real defect: it goes to the Task 3 fix pass with its finding. A test that passes the first time gets its RED proved by temporarily changing the asserted value, which is then restored.
- [ ] Run the full suite. **Commit point 1** (Tasks 1 and 2): stage, show the list, wait for the owner's yes. Message: `Pre-Phase-7 review: evaluation-isolation and answer-trust guard tests`.

### Task 3: Fresh whole-pipeline review, then the fix pass
- [ ] **Package:** `../subagent-driven-development/scripts/review-package` over the whole of `app/` (base: the commit before Phase 1 code, `git log --reverse --format=%h -- app | head -1`, or a full-tree read if the script needs a diff).
- [ ] **Dispatch:** one reviewer with superpowers:requesting-code-review's `code-reviewer.md`, **model opus**, read-only. Its input:
  - SPEC.md;
  - this plan's Review Focus;
  - its route: ingestion → retrieval → graph → memory → API → UI;
  - what to look for: wrong or never-ending routes; swallowed exceptions; unverified shown as verified; a citation pointing at the wrong chunk; the call limit skipped on some path; upload, delete and ask races; state leaking between questions or conversations; leftovers after a delete; any golden or held-back data reachable from `app/`.

  It sends no requests and edits nothing.
- [ ] **Sort the findings.** I re-grade each one by its effect on the person using the app.
  - Critical and Important: **one fix pass.** Each fix starts with a test that reproduces the finding (RED), then the smallest fix (GREEN), then the full suite. Ledger line: `Final: fixed <finding> — <test> RED→GREEN, suite N/N`.
  - Minor: ledgered as `minor (deferred)` and listed for the owner.
  - A finding I decline: `Ruling:` with its cost if wrong.
- [ ] **A finding that needs a spec change or a live run:** stop and ask, stating the maximum number of requests.
- [ ] **Commit point 2** (the fixes): staged list, owner's yes. Message: `Pre-Phase-7 review: fixes from the whole-pipeline review`.

### Task 4: Small app items
**Files:**
- Modify: `app/ui/streamlit_app.py`, `app/graph/nodes.py`, `app/keys.py`, `scripts/run_app.sh`
- Test: `tests/unit/test_ui_app.py`, `tests/unit/graph/` (the file covering trace text), `tests/unit/test_key_check.py`

- [ ] **C1, readable report.**
  - Test `test_a_report_is_shown_as_plain_lines`: the expander shows `Status: ready`, `Parts: 2`, `Summary: not made yet`, and no `st.json` element.
  - Fix: replace `st.json` at `:238` with `plain()` lines.
- [ ] **C2, the uploader clears.**
  - Test `test_the_upload_box_is_empty_after_an_upload`: after an upload, the uploader's widget key has changed (a session counter `upload_round`).
  - Fix: key the uploader `f"upload_{n}"` and increment `n` after a successful upload.
- [ ] **C3, plurals.**
  - Add `count(n: int, word: str) -> str` in `app/graph/nodes.py`: `count(1, "chunk") == "1 chunk"`, `count(2, "chunk") == "2 chunks"`, `count(0, "chunk") == "0 chunks"`.
  - Use it at `:259, :306, :646, :777, :908, :1080`.
  - First run `grep -rn '" chunks\|statements"' eval scripts tests`, so that no parser of trace text breaks. Ledger what it finds.
- [ ] **C4, the sidebar count is current.**
  - Test `test_the_key_panel_count_updates_after_an_answer`: the fake usage returns 0, then 5. After a question, the sidebar shows `5 of 450`.
  - Fix: one `st.rerun()` after an answer has been stored. History is reloaded from the server, so nothing is lost.
- [ ] **C5, key-check timeout.**
  - First check the installed `google.genai` for `HttpOptions(timeout=…)`, which is UNVERIFIED.
  - Test `test_a_listing_that_times_out_is_a_clear_refusal`: the injected lister raises a timeout, and `check_key` returns not ok with "timed out" in the message.
  - Fix: a 15-second timeout in `google_lister`.
- [ ] **C6, a single stop message.**
  - Fix: `stop()` first runs `trap - INT TERM EXIT`.
  - Check: start `SELFRAG_NO_BROWSER=1 scripts/run_app.sh` in the background, send it SIGTERM, and count the "Stopping the app" lines in its output. Expected: 1.
- [ ] Run the full suite, ruff and `check_spec.py`.
- [ ] **Owner's manual check, with no key and 0 requests:**
  - the report shows as plain lines;
  - the upload box clears after an upload;
  - Ctrl-C prints one stop message.
- [ ] **Commit point 3:** staged list, owner's yes. Message: `Pre-Phase-7 review: small app items`.

### Task 5: Close
**Files:**
- Create: `docs/learning/pre-phase-7-review.md`
- Modify: `docs/decisions.md` (D-068), `docs/PROGRESS.md`

- [ ] **Report:** what was checked, what was found (with grades), what was fixed (with test names), what is deferred, and the rulings. Plus the Phase 7 inputs this review settles:
  - the held-back set is intact;
  - the cache question: Phase 7 runs with a fresh cache file or with `SELFRAG_LLM_CACHE_ENABLED=0`, which the Phase 7 plan decides with the owner.
- [ ] Fresh full suite, ruff and `check_spec.py`, with the output shown. `git status --short` is clean apart from the staged docs.
- [ ] **Commit point 4,** then the owner's approval, then `git merge --no-ff pre-phase-7-review`. Then rerun the tests on `main` and delete `.superpowers/sdd/pre-phase-7-review/`.

## Gemini requests
**0** in every task. If a finding can only be confirmed live, I describe it, state its maximum and ask first.

## Execution
Inline, with superpowers:executing-plans, as in Phases 4 to 6. There is one fresh reviewer, on the opus model, in Task 3. There are 4 commit points, and each waits for your yes.
