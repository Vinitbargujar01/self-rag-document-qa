# Plan: Phase 4 group 3 — 4.7 rewrite loop + fallback, 4.8 overview + comparison paths

Branch `phase-4-graph` (BASE `bdd516f`). Spec: docs/SPEC.md (binding). Planned in plan mode
with superpowers:brainstorming + writing-plans (owner request 2026-11-28). On approval this
file is saved as `docs/plans/phase-4-group-3.md` and recorded as decision row **D-060**.

## Context
Groups {4.1-4.3} and {4.4-4.6} are approved (D-057, D-059). Today the graph ends in "stop"
whenever an answer is not fully supported and useful, so the user can get nothing back, and
overview / comparison questions use the plain lookup search (rule 18 unmet). This last
group closes Phase 4: every path ends in a verified answer or an honest fallback, and each
intent has its own retrieval. After its live run and the owner's approval, Phase 4 is done.

**Goal (learning mode, 5 sentences).** 4.7 adds `rewrite_question`, which writes a new search
query when a pass finds nothing relevant, nothing supported or nothing useful, at most twice
per question. 4.7 also adds `fallback`, which shows only verified statements and what the
documents don't cover, or a not-found message saying what was searched. 4.8 gives overview
questions their own path through the stored document summaries, and comparison questions
one search per target. Both paths feed the same grader, generation and verification nodes
as lookup. One grouped live run checks the new prompts on labelled cases before the
12-question demo.

## Owner decisions (2026-11-28, this session)
1. **Confidence after the revision cap:** a partially supported answer that reaches fallback
   through the revision cap with >= 1 verified statement = **medium** (keeps D-050). Fallback
   from the rewrite cap, no support, not useful or the call limit = **low**.
2. **T07:** IsREL prompts v2 (`isrel-batch-2`, `isrel-chunk-2`) add one general rule: a
   passage on the question's topic that contradicts an assumption in the question is
   relevant. IsREL cases re-run live with 3 new premise cases.
3. **Report summary:** retried with 1 request first in the group's live run.
4. **Overview:** document chosen in code (local BGE), no request.
5. **Comparison:** a new splitter call; `analyze-2` (4.1) untouched.

## Findings that shaped the design (checked in code / data)
- Search already found T07's two disproving chunks; IsREL dropped all 5
  (`eval/results/phase4_2_demo.jsonl`). A rewrite alone cannot fix T07, because IsREL always
  judges the user's question (D-052).
- **Held-back questions (D-048):** O01, O02, O05 and C01, C06, C07 are held back for Phase 7.
  They are **not used** for tuning or cases. `tests/unit/test_holdout.py` guards graders,
  prompts and demo scripts. The guard is extended to the new probe file.
- IsREL cases run **one batched call per question group**: 6 groups today, so the re-run
  costs about 7 requests, not 28.
- The report has 6 chunks of about 650 tokens. That is under one 6000-token summary batch,
  so it is **1 call, no reduce**. `retry_summaries.py` retries only `pending` documents, and
  the report is the only one.
- The stores already filter by document (`vectors.query(document_ids=)`,
  `keyword_search(document_ids=)`). Only the `Retriever.search` wrappers lack `doc_ids`.
- `IngestionService.summary(owner_id, document_id)` already returns `(text, locators)`.
  Locators are `{"page"}`, `{"lines": [a, b]}` or `{"section"}`
  (`app/ingestion/summarize.py:46`).
- Six `Retriever` implementations exist: naive, keyword, hybrid, rerank, plus test fakes in
  test_baseline, test_retrieval_eval, test_fusion, test_rerank (×2) and graph/test_graph.
  All of them gain the new keyword argument.

## Design ("my call" = Claude Code's proposal; the owner can correct any of them)

### 4.7 routing (SPEC.md:40)
- `can_rewrite`: `rewrite_tries < max_rewrites` (2, one shared cap) **and**
  `llm_calls + 4 <= max_llm_calls_per_question` (20). The 4 is room for rewrite + IsREL +
  generate + IsSUP (my call).
- `route_after_is_relevant`: >= 1 relevant -> generate. 0 relevant -> rewrite if
  `can_rewrite`, else fallback (rule 2).
- `route_after_is_sup`:
  - fully -> is_use (if there's room for 1 call, else fallback).
  - partial -> revise while `revise_tries < 2` and there's room for 2 calls.
  - partial at the cap -> fallback.
  - no_support -> rewrite if `can_rewrite`, else fallback.
- `route_after_is_use`: useful -> END. not_useful -> rewrite if `can_rewrite`, else fallback.
- `route_after_analyze`: chat -> chat_answer; comparison -> split_comparison; else retrieve.

### rewrite_question (role `rewrite`, prompt `rewrite-1`)
- Schema: `RewriteDecision{retrieval_query: str, reason: str}`.
- **Input:** the user's question, `queries_tried` (every query this question has used) and
  the trigger, nothing else (rule 9). The trigger is computed in code in this order:
  `relevant_docs` empty -> `zero_relevant`; `issup == no_support` -> `no_support`; else
  `not_useful`.
- **Prompt rules (general, rule 6):**
  - Keep names, numbers, dates and codes exactly (spec).
  - Describe the same need in other words, and add closely related terms the documents may
    use.
  - Do not answer.
  - Never repeat an earlier query.
- **Code check:** protected tokens are tokens with a digit, all-caps tokens of 2+ letters,
  and capitalized words that don't start the sentence. Any missing from the new query are
  appended to it, and the trace names them (my call: repair, never crash).
- **Update:** `retrieval_query`, `rewrite_tries + 1`, `queries_tried` + new query,
  `llm_calls + 1`, and every `reset_pass()` field. Then -> retrieve.
- A rewrite pass always runs one **lookup** search, whatever the intent: the summary match or
  the split already failed once, and no second split call keeps the 4-call room valid. The
  trace says so.

### Best verified pass (my call)
`is_sup` keeps the best pass in global fields: `verified_statements`, `verified_outcome`
(that pass's issup) and `verified_not_covered`. A new pass replaces them only if it
verifies at least as many statements, so a worse later pass never erases a better one.
`answer` stays per pass (rule 3).

### fallback (no LLM call)
- **Verified statements exist:** show them with citations, plus the best pass's
  "not covered" lines (rules 3, 11). `answer_kind = "partial"`.
- **Nothing verified:** a fixed not-found message naming every query tried (D-007), with no
  "not covered" line (the F02 case). `answer_kind = "not_found"`.
- **Confidence (decision 1):** medium if `verified_outcome == "partially_supported"` and
  `revise_tries >= max_revisions`. Otherwise low.
- `is_use` (useful) sets `answer_kind = "verified"`.

### Fixes and tests for rules 4 and T04
- **T04 fix in code:** `render_answer` drops a "not covered" item whose normalized text
  (`app/textnorm.py`, trailing "?" ignored) equals the question's. No prompt change.
- **Rule 4 test:** the compiled graph has no web node, and `web_search_enabled` is False.

### 4.8 doc_ids filter (D-051 deadline)
`Retriever.search(owner_id, collection_id, query, k, doc_ids=None)` is passed through to the
stores. `retrieve` passes `state["doc_ids"]` on every path. Owner and collection filters are
unchanged (rule 20).

### 4.8 overview path (in `retrieve`, helpers in `app/retrieval/overview.py`)
- **Candidates:** ready documents in the collection (and in `doc_ids`, if set) whose summary
  is `done`, read with `IngestionService.summary`.
- **Scores:** for each document, the BGE cosine similarity of the question with its file name
  (stem, `_` -> space) and with each summary sentence. A document's score is the maximum
  (my call).
- **Modes:**
  - **document:** best score >= `overview_min_score` and ahead of the second by
    `overview_margin`. Uses that document's sentences.
  - **collection:** best score < `overview_min_score` (the question names no document, as in
    "what do these documents cover"). Uses up to `overview_sentences_per_doc` (5) sentences
    per document.
  - **search:** ambiguous (above the minimum but no margin), no candidates, or no done
    summary. Runs the lookup search, and the trace says why (AQ28).
- **Part-of-document questions** (AQ28, "summarize the training plan"): the document mode
  shows that document's summary. If IsREL keeps none of its sentences, the normal
  zero-relevant rewrite runs a lookup search. That recovery happens without any special case.
- **Records:** each summary sentence becomes a `ChunkRecord`:
  - `chunk_id = "sum:{document_id}:{idx}"`;
  - page, lines or section from its first locator;
  - `text = embed_text` = the sentence.
- **Checks unchanged:** IsREL, generation and the IsSUP code check work as they do today. A
  quote must be in the sentence, and the citation shows the stored page.
- **Tuning:** 0 requests, local BGE, using a new `eval/overview_probes.jsonl` of about 12
  **hand-written probes** (document-level, collection-level, part-of-document; no golden
  text). The thresholds are fixed before the live run. Demo O03/O04 are only measured, not
  tuned on.

### 4.8 comparison path
- **Node `split_comparison`:**
  - Role `splitter` (new, flash-lite), prompt `split-1`.
  - Schema `ComparisonSplit{targets: [Target{name, sub_question}]}`.
  - Sees only the question.
  - Keeps the first `max_comparison_targets` (4) and merges duplicate names (normalized).
  - Sets `comparison_targets: list[str]` and `sub_questions: list[str]`.
- **Retrieval:** `retrieve` runs one search per sub-question (`comparison_k` = 3 each,
  `doc_ids` filter). It merges by chunk id in target order, and the trace lists the chunks
  per target.
- **Fewer than 2 targets:** one lookup search, and the trace says why.
- **Scope:** targets may be parts of one document (C02, C03), so no target is mapped to a
  document. IsREL and generation still see the user's question. Generation already cites
  both sides of a conflict (D-056).
- **AQ24** ("which of the three quotes is cheapest", D-051): it stays labelled comparison. It
  costs 1 split call, and 3 targets fit the cap.

## Grader cases (rule 22; flags per D-057)
- **IsREL:** the existing 25 cases on v2, plus 3 premise cases (IR26-IR28). These are
  invented questions with a false assumption, paired with real chunks that contradict it,
  in a new group. T07 itself is not copied. About 7 requests.
- **Splitter:** 20 cases in `tests/graders/split_comparison.jsonl`, none held back:
  - 2 and 3 targets;
  - same-document parts;
  - "does X agree with Y" phrasing;
  - a 5-target question (the cap).
  They're scored in code: target count and names, normalized.
- **Rewrite:** 10 cases in `tests/graders/rewrite_question.jsonl`, one per trigger kind with
  names and codes. They're scored in code:
  - protected tokens are kept before repair;
  - the query differs from every earlier query;
  - the query is not an answer (no sentence copied from the case's chunks).

## Live run (one run, after the owner's OK on the dry run; retries 0; D-043 stop rules)
1. `retry_summaries.py`: **1** request. On failure, report Google's code and message, don't
   retry, and go on.
2. Stage runner, in this order:
   - IsREL cases (≈7);
   - splitter cases (20);
   - rewrite cases (10);
   - **gate**;
   - 12-question demo (cap 100).
3. **Gate (fixed in code before any result):**
   - IsREL old 25 >= 23 correct;
   - IsREL false positives (label not relevant, v2 relevant) <= 1;
   - premise >= 2/3;
   - splitter >= 16/20;
   - rewrite >= 8/10.

   If it fails, the demo does not run, `isrel-batch-1` stays the default, and the results
   are reported. If it passes, v2 becomes the default.
4. **Demo estimate:** analyze is cached (`analyze-2` unchanged); IsREL v2 is new.
   - 8 answered questions × about 4 calls = 32;
   - 2 splits;
   - U04, U06 and F02 rewrite twice, about 5 to 9 each;
   - T07 about 4.

   Expected about 60, cap 100. Hitting the cap stops the run cleanly and lists the questions
   it skipped.
5. **Maximum: 1 + 7 + 20 + 10 + 100 = 138 flash-lite, 0 Gemma.** The dry run prints exact
   cached and to-send numbers first.

## Known limits (final review 2026-11-28; reported in the group report)
1. **Gate thresholds and the demo cap are Claude Code's proposals:** 23/25, FP <= 1, 2/3,
   16/20, 8/10, cap 100. The owner's approval of this plan fixes them before any result.
2. **Summary citations are weaker:** an overview quote is checked against the stored summary
   sentence, not the page text. SPEC.md:52 allows this.
3. **IsREL v2 may admit more loosely related chunks:** the sample is 28 cases, and the
   strict IsSUP check is the safety net.
4. **Name protection is rough:** it keys on capitalization and may keep a word it didn't
   need to keep. It is never unsafe.
5. **The demo estimate is a guess:** about 60 requests. The cap stops the run cleanly.
6. **The revision loop may still go untested live:** it only runs live if a demo answer comes
   back partially supported. Mocked tests cover it.
7. **Comparison context is unbudgeted:** up to 12 chunks.
8. **No history for F02/F03 until Phase 5.**

## Final review checks (done)
- **Spec coverage:** every 4.7 and 4.8 requirement in SPEC.md:30-43, rules 1-4, 9, 11, 13,
  15, 17, 18, 20 and 22, and the D-051 deadlines (doc_ids, AQ24, AQ28) map to a task.
- **Held back:** none of O01, O02, O05, C01, C06 or C07 is used, and the guard test is
  extended.
- **Names match across tasks:** `queries_tried`, `verified_outcome`,
  `verified_not_covered`, `sub_questions`, `answer_kind`, `can_rewrite`, `route_after_*`
  labels, `split_comparison`, `pick_summaries` and `summary_record`.
- **Arithmetic:** 1 + 7 + 20 + 10 + 100 = 138; the runner cap of 137 excludes the summary's 1.
- **Owner rules:** no commits, Gemini requests or skills beyond TDD and verification during
  building, and two separate OKs (commit, live run).

## Non-goals
Web search (dropped, D-055); chat history / follow-up condensing (Phase 5, so F02/F03 still
lack history); model comparisons and the judge test (Phase 7); UI and streaming (Phase 6);
the neighbor expansion / budget change for comparison context.

## Rules covered
- 1, 9: separate query; the rewriter never sees an answer.
- 2: zero relevant -> rewrite.
- 3: fallback shows only verified statements.
- 4: no web node, setting off.
- 6, 7, 8, 19: new prompts in the prompt tests.
- 11, 17: citations, including summary sentences.
- 13: caps and the call limit.
- 15: IsREL v2 stays loose.
- 18: own paths.
- 20: doc_ids, owner isolation.
- 22: cases for IsREL v2, the splitter and the rewriter.

---

# Implementation Plan (superpowers:writing-plans)

> Executed by Claude Code in this session with superpowers:test-driven-development +
> verification-before-completion (owner rule; executing-plans only if the owner allows it).
> Steps use `- [ ]`.

**Goal:** finish the Self-RAG graph (4.7 + 4.8), verified offline, then one grouped live run.
**Architecture:**
- New nodes `rewrite_question`, `fallback` and `split_comparison`.
- `retrieve` dispatches by intent to small helpers.
- Three routing functions.
- IsREL prompts v2.

**Tech stack:** existing only; no new libraries.

## Global Constraints
- **During building:** no commits, branches, worktrees, merges or Gemini requests. Never open
  `eval/corpus`, and never touch the report summary.
- **Commits:** one group commit (as for group 2), because nodes.py and build.py are shared
  by both stages. Commit only after showing `git status --short` and the full staged list,
  and on the owner's OK.
- **Commands:**
  - TEST: `env -u GOOGLE_API_KEY -u GEMINI_API_KEY HF_HUB_OFFLINE=1 uv run pytest -q <files>`.
  - SUITE: TEST with no files.
  - LINT: `uv run ruff check --no-cache . && uv run ruff format --check .`.
  - SPEC: `uv run python scripts/check_spec.py`.
- **LLM nodes:**
  - flash-lite via their role, temperature from settings;
  - `llm_calls + 1` per call;
  - one trace entry via `_entry` / `_entry_calls` (`app/graph/nodes.py`);
  - small function, state in, partial update out.
- **Prompts:** only in `app/prompts.py`, each with a `*_VERSION`. Every new prompt joins the
  parametrized rule 6/7/8/19 tests in `tests/unit/test_prompts.py`.
- **Settings (`app/config.py`):**
  - existing: `max_rewrites=2`, `max_revisions=2`, `max_llm_calls_per_question=20`;
  - new: `max_comparison_targets=4`, `comparison_k=3`, `overview_sentences_per_doc=5`,
    `overview_min_score`, `overview_margin` (values from Task 9's tuning),
    `splitter_model="gemini-3.5-flash-lite"`.

## Review Focus (each has its test in the owning task)
1. 0 relevant on both rewrite passes ends in the not-found message, never empty or a crash
   (Task 11 `test_zero_relevant_twice_ends_not_found`).
2. A worse later pass never erases an earlier verified answer or its "not covered" lines
   (Task 3 `test_worse_pass_keeps_best_verified`).
3. Overview on a document whose summary is pending -> search, with the reason in the trace
   (Task 9 `test_pending_summary_falls_back_to_search`).
4. A split that returns 1 target, 6 targets or duplicate names (Task 10
   `test_split_bounds_and_dedup`).
5. Another owner's summaries or chunks never reach overview or comparison (Task 9
   `test_overview_owner_isolation`, Task 8 `test_doc_ids_filter_and_owner`).

---

### Task 1: Decisions, glossary, settings, splitter role
**Files:**
- `docs/decisions.md` (D-060 after D-059).
- `docs/learning/glossary.md`.
- `app/config.py` (new settings, `splitter_model`, `ROLE_MODEL_FIELDS`).
- `app/llm.py` (`Role` + `"splitter"`, `model_for`).
- Test: `tests/unit/test_config.py`.

- [ ] Failing `test_group3_settings`: the new settings exist with the values above, the
  overview thresholds are placeholders to be replaced in Task 9, and `model_for("splitter")`
  is not in `blocked_models`.
- [ ] TEST -> FAIL; implement; TEST -> PASS.
- [ ] D-060: the owner decisions, the findings and the design calls, held-out handling, the
  gate and the maximum. Glossary: rewrite loop, fallback, not-found message, summary match,
  query splitting, sub-question.

### Task 2: State fields and the T04 de-dup
**Files:** `app/graph/state.py`, `app/graph/nodes.py:render_answer` and its callers. Tests:
`tests/unit/graph/test_state.py`, `test_answer_format.py`.
**Produces:**
- Global fields `queries_tried: list[str]`, `verified_outcome: str | None`,
  `verified_not_covered: list[str]`, `sub_questions: list[str]` and
  `answer_kind: str | None`.
- `initial_state` sets `queries_tried=[question]`.
- `render_answer(statements, not_covered, question: str | None = None)`.

- [ ] Tests:
  - `test_new_fields_are_global`: none is in `PER_PASS_FIELDS`, and `reset_pass()` leaves
    them untouched.
  - `test_not_covered_restating_question_dropped`:
    `render_answer(s, ["How long is the warranty?"], question="how long is the warranty")`
    has no "do not cover" line, and a different item is kept.
- [ ] FAIL -> implement (generate, is_sup and fallback pass `question`) -> PASS.

### Task 3: is_sup keeps the best pass
**Files:** `app/graph/nodes.py:is_sup`. Test: `tests/unit/graph/test_issup.py`.

- [ ] Tests:
  - `test_worse_pass_keeps_best_verified`: with 2 verified from pass 1, a pass 2 that
    verifies 1 leaves `verified_statements`, `verified_outcome` and `verified_not_covered`
    unchanged.
  - `test_equal_or_better_pass_replaces`.
  - `answer` is still the current pass's verified rendering.
- [ ] FAIL -> implement -> PASS.

### Task 4: 4.7 routing
**Files:** `app/graph/routing.py`. Test: `tests/unit/graph/test_routing.py`.
**Produces:**
- `can_rewrite(state, *, max_rewrites: int, max_llm_calls: int) -> bool`.
- `route_after_is_relevant(state, *, max_rewrites, max_llm_calls) -> Literal["generate", "rewrite", "fallback"]`.
- `route_after_is_sup(state, *, max_revisions, max_rewrites, max_llm_calls) -> Literal["is_use", "revise_answer", "rewrite", "fallback"]`.
- `route_after_is_use(state, *, max_rewrites, max_llm_calls) -> Literal["end", "rewrite", "fallback"]`.
- `route_after_analyze -> Literal["chat", "split", "retrieve"]`.

- [ ] One parametrized table test, covering:
  - relevant 0 / >= 1 × rewrite_tries 0 / 2 × llm_calls 0 / 17;
  - issup fully / partial / no_support × revise_tries 0 / 2;
  - isuse useful / not_useful;
  - intent comparison -> "split".

  Every row at `llm_calls = 20` -> "fallback" (or "end" after useful). The existing
  route tests are updated: "stop" no longer exists.
- [ ] FAIL -> implement -> PASS.

### Task 5: rewrite_question + `rewrite-1`
**Files:** `app/prompts.py` (`REWRITE_VERSION`, `REWRITE_SYSTEM`), `app/graph/nodes.py`.
Test: `tests/unit/graph/test_rewrite.py`.
**Produces:**
- `RewriteDecision`.
- `rewrite_trigger(state) -> Literal["zero_relevant", "no_support", "not_useful"]`.
- `rewrite_messages(question: str, queries_tried: Sequence[str], trigger: str) -> Messages`.
- `protected_tokens(text: str) -> list[str]`.
- `rewrite_question(state, *, llm) -> dict`.

- [ ] Tests:
  - `test_rewriter_never_sees_answer`: a state with an answer, statements, use_reason,
    unsupported_claims and not_covered set, each a unique marker string. No marker appears
    in the messages; the question, every query tried and the trigger do.
  - `test_trigger_order`.
  - `test_protected_tokens` (`"Since Maria Lindqvist became CEO, how has PX-114 changed?"`
    -> includes `Maria`, `Lindqvist`, `CEO`, `PX-114`; excludes `Since`).
  - `test_missing_tokens_appended_and_traced`.
  - `test_rewrite_update`: reset_pass keys, tries + 1, queries_tried appended,
    llm_calls + 1.
  - The prompt is added to the prompt-rule tests.
- [ ] FAIL -> implement -> PASS.

### Task 6: fallback + rule 4
**Files:** `app/prompts.py` (`NOT_FOUND_TEMPLATE`, fixed copy, general), `app/graph/nodes.py`
(`fallback(state, *, max_revisions: int) -> dict`; `is_use` sets `answer_kind`). Test:
`tests/unit/graph/test_fallback.py`.

- [ ] Tests:
  - With verified statements: answer = their rendering + the best pass's not_covered,
    `answer_kind="partial"`.
  - Medium only for `verified_outcome == "partially_supported"` and
    `revise_tries >= max_revisions`; low for a fully but not-useful pass, the rewrite cap and
    the call limit.
  - Nothing verified: the not-found text contains every `queries_tried` entry and no
    "do not cover", with `answer_kind="not_found"` and confidence "low".
  - `llm_calls` unchanged.
  - `test_no_web_node`.
- [ ] FAIL -> implement -> PASS.

### Task 7: IsREL v2 + premise cases
**Files:**
- `app/prompts.py` (both IsREL prompts, versions -> 2).
- `tests/graders/is_relevant.jsonl` (+IR26-IR28, a new group, from real report chunks;
  flagged if unsure).
- `eval/isrel_demo.py` (cap: 25 + 3 cases in groups).
- Tests: `tests/unit/graph/test_grading.py`, `tests/unit/test_isrel_demo.py`.

- [ ] Tests:
  - `test_isrel_v2_premise_rule`: both prompts contain the premise sentence.
  - The group count and request maximum are computed from the case file (7).
  - Every case chunk id exists (the existing `check_chunks`).
  - The holdout guard is still green.
- [ ] FAIL -> implement -> PASS.

### Task 8: doc_ids filter
**Files:**
- `app/baseline.py` (`Retriever` protocol).
- `app/retrieval/naive.py`, `keyword.py`, `hybrid.py`, `rerank.py` (keyword `doc_ids=None`,
  passed down).
- `app/graph/nodes.py:retrieve`.
- The six test fakes listed in Findings.
- Tests: `tests/security/test_isolation.py`, `tests/unit/test_fusion.py`.

- [ ] Test `test_doc_ids_filter_and_owner`: an index with fake embeddings, 2 owners × 2
  documents. The filter returns only the chosen document of the right owner, and `None`
  returns the whole collection of that owner.
- [ ] FAIL -> implement -> PASS. SUITE stays green (the fakes are updated).

### Task 9: Overview path + tuning
**Files:**
- New `app/retrieval/overview.py`:
  - `SummaryDoc{document_id, file_name, sentences: list[tuple[int, str, list[dict]]]}`;
  - `OverviewPick{mode: Literal["document", "collection", "search"], records: list[ChunkRecord], reason: str}`;
  - `summary_record(doc: SummaryDoc, idx: int) -> ChunkRecord`;
  - `pick_summaries(question, docs, embedder, *, min_score, margin, per_doc) -> OverviewPick`.
- `app/graph/build.py` (`GraphDeps.load_summaries: Callable[[str, str, list[str] | None], list[SummaryDoc]]`
  and `embedder`).
- `retrieve` branch.
- New `eval/overview_probes.jsonl` + `eval/overview_tune.py`.
- `tests/unit/test_holdout.py` (guard + probes file).
- Tests: `tests/unit/test_overview.py`, `tests/security/test_isolation.py`.

- [ ] Tests, with FakeEmbedder:
  - document mode returns that document's sentences;
  - collection mode returns <= 5 per document;
  - ambiguous -> search;
  - `test_pending_summary_falls_back_to_search`;
  - `test_overview_owner_isolation`;
  - `summary_record` locators -> `format_locator` gives `[file, p.N]`, lines or section;
  - the IsSUP `code_check` accepts a quote from a summary record;
  - the probes file has no held-back text.
- [ ] FAIL -> implement -> PASS.
- [ ] Tuning, 0 requests: `env -u GOOGLE_API_KEY -u GEMINI_API_KEY HF_HUB_OFFLINE=1 uv run
  python -m eval.overview_tune` prints scores per probe. Set `overview_min_score` and
  `overview_margin` so that every probe lands in its labelled mode, and record the values
  and the printout in the group report.

### Task 10: Comparison path
**Files:**
- `app/prompts.py` (`SPLIT_VERSION="split-1"`, `SPLIT_SYSTEM`).
- `app/graph/nodes.py` (`Target`, `ComparisonSplit`,
  `split_comparison(state, *, llm, max_targets: int) -> dict`, `retrieve` comparison
  branch).
- `tests/graders/split_comparison.jsonl` (20) + loader/scorer in the new runner (Task 12).
- Test: `tests/unit/graph/test_split.py`.

- [ ] Tests:
  - `test_split_bounds_and_dedup`: 1 target -> empty `sub_questions` and one lookup search
    with the reason; 6 -> the first 4; duplicates merged.
  - The split messages contain only the question.
  - The merge keeps the chunks of both targets, with no duplicates, in target order.
  - A rewrite pass on a comparison runs one lookup search.
  - `doc_ids` reaches every sub-search.
  - The 20 cases load, and none is held back.
- [ ] FAIL -> implement -> PASS.

### Task 11: Graph wiring + full-path tests
**Files:** `app/graph/build.py` (new nodes and edges; `fallback -> END`; the old `last_node`
values still build their stage graphs; docstring updated). Test:
`tests/unit/graph/test_graph.py`.

- [ ] Scripted-fake-LLM tests:
  - The lookup happy path is unchanged (5 calls, high or medium).
  - 0 relevant -> rewrite -> relevant -> verified.
  - `test_zero_relevant_twice_ends_not_found`.
  - no_support -> rewrite.
  - not_useful twice -> fallback low.
  - partial × 3 -> fallback medium.
  - The overview and comparison paths end to end.
  - For every scripted path, `llm_calls <= 20` and the recursion limit is never reached.
- [ ] FAIL -> wire -> PASS. SUITE + LINT + SPEC green.

### Task 12: Stage runner, rewrite cases, dry run — then STOP
**Files:**
- New `eval/group3_demo.py` + `scripts/demo_group3.py`, following `eval/check_demo.py` /
  `scripts/demo_check.py`:
  - `STAGE_MAX_FLASH = 137` (the summary's 1 is separate);
  - `--max-flash`, dry run first, `SELFRAG_MAX_LLM_RETRIES=0`, the D-043 stop rules;
  - order and gate as in the design, the demo skipped on a failed gate.
- `tests/graders/rewrite_question.jsonl` (10).
- Test: `tests/unit/test_group3_demo.py` (gate arithmetic, cap check, order, skip on fail).

- [ ] FAIL -> implement -> PASS. SUITE + LINT + SPEC green; the corpus manifest test
  passes.
- [ ] Offline dry run: prints cached / to-send per part (expected ≤ 137).
- [ ] **STOP and report:**
  - the flagged cases (D-057);
  - the tuning values;
  - the dry-run numbers;
  - the two live commands with their maxima (summary 1; runner `--max-flash N`);
  - the staged file list.

  Wait for the commit OK, then a separate OK for the live run.

### After the live run (owner-gated)
- **Report:** group 3 + the Phase 4 report (a)-(g) in `docs/learning/phase-4.md`, with 3
  checkpoint questions (answers withheld).
- **Docs:** PROGRESS and memory.
- **Close:** show the staged list; Phase 4 approval; merge `--no-ff` only on the owner's word.

## Verification (end to end)
SUITE, LINT and SPEC green; every Review Focus test present; dry run ≤ 137; after the live
run, the gate result, demo answers in `eval/results/phase4_8_demo.jsonl` and `usage.py
--attempts` agree on the request count.
