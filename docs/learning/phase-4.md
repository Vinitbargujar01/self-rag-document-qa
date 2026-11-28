# Phase 4 report, group 1 (stages 4.1 to 4.3): analyze, grading, generation

Group report under D-049 (approval groups {4.1 to 4.3}, {4.4 to 4.6}, {4.7 to 4.8}; D-055).
Branch `phase-4-graph`. Commits: `a618b5c` step 0, `d14d01b` 4.1, `b3bb8ba` and `bef99b1` 4.2,
`1579d5a` 4.2 closed (D-054), `d4ede0e` 4.3 offline. Later groups add sections to this file.

## What was built
- **4.1 (D-051):** the graph state (`app/graph/state.py`: optional fields, per-pass vs global,
  `initial_state()`, `reset_pass()`), `analyze_query` (`{intent, reason}`, prompt `analyze-2`),
  chat questions answered from the database, `retrieve` with `retrieval_query`, the compiled
  graph and `route_after_analyze` (`app/graph/build.py`, `routing.py`).
- **4.2 (D-052, D-053, D-054):** `is_relevant` (IsREL), batched (one call, tags C1 to Cn) and
  per-chunk (a thread pool of 2); loose, topic-level prompts; tag escaping in `document_block`.
  Batched flash-lite is the default; the per-chunk Gemma experiment and the judge test could
  not finish (Gemma 503s), so the approved rule kept batched and the judge test moved to
  Phase 7.
- **4.3 (D-056):** `generate_from_context`: an answer from the relevant chunks only, as
  statements, each with its sources (tag + exact quote); code maps tags to chunk ids and
  renders the answer and its `[file, p.N]` locators; no call when nothing is relevant; new
  per-pass field `not_covered`. Prompt `generate-1`.
- Demo scripts: `scripts/demo_analyze.py` (4.1), `demo_isrel.py` (4.2), `demo_generate.py`
  (4.3), each building its own stage's graph.

## Why this design
- One small node per step, state in and partial update out (SPEC.md:63), so each step is
  tested alone with a mocked LLM.
- The user's question and the search query are separate (rule 1): grading and generation
  always use the question, so a rewritten query can never change what is being answered.
- Relevance is loose (rule 15): a chunk wrongly kept costs little, because 4.4 checks every
  claim strictly; a chunk wrongly dropped loses evidence for good.
- Code, not the model, builds citations: the model only names tags and copies quotes, which
  code can check exactly (rule 17, D-011) in 4.4.
- Live runs were kept small and cached: the 4.3 run re-used every 4.1 and 4.2 answer, so it
  sent only the 9 new generate calls.

## How to run
- Offline, 0 requests: `HF_HUB_OFFLINE=1 uv run pytest -q`;
  `env -u GOOGLE_API_KEY -u GEMINI_API_KEY HF_HUB_OFFLINE=1 uv run python scripts/demo_generate.py --dry-run`
- Live (done; not to be re-run): `HF_HUB_OFFLINE=1 SELFRAG_MAX_LLM_RETRIES=0
  SELFRAG_CIRCUIT_COOLDOWN_SECONDS=60 uv run --env-file .env python scripts/demo_generate.py --max-flash 9`

## Results
| stage | live run (PT) | requests | result |
|---|---|---|---|
| 4.1 | 2026-11-27 06:28 | 40 flash-lite, 0 failed | intent cases 28/28; demo intents 12/12; LLM calls median 1 |
| 4.2 | 2026-11-27 09:11 and 11:03 | 18 flash-lite ok; 7 Gemma (2 ok, 5 × 503) | batched IsREL 24/25, recall 7/8, 0 false positives; demo LLM calls median 2 |
| 4.3 | 2026-11-27 11:46 | 9 flash-lite, 0 failed | below |

**4.3 demo (12 questions, `eval/results/phase4_3_demo.jsonl`):** LLM calls per question median
3, max 3 (D-040: median ≤ 6, cap 20). Generated 9; no call on U04, U06, T07 (0 relevant chunks).
Sources 28, valid 28 (tag shown and quote found in its chunk): **source validity 1.00**; 0
unknown tags; 0 statements without a valid source. Fact chunk cited on 8 of the 9 questions
whose fact chunk was kept (not F02). Unanswerable U04 and U06: 0 statements.

Answers read against the golden expected answers (by Claude Code, not judged by a model):
| id | type | answer vs expected |
|---|---|---|
| A22 | answerable | right figure (1,840 t CO2e); leaves out "down 6 percent" |
| P11 | answerable | right (passed); leaves out "2 minor findings" |
| U04, U06 | unanswerable | no statements (the not-found message is 4.7's fallback) |
| T04 | trap | premise rejected and cited (90 days, not 30); the not-covered line repeats the question |
| T07 | trap | no call: IsREL kept 0 chunks (open item for 4.7) |
| O03 | overview | vague: names the sections, misses the key facts (the overview path is 4.8) |
| O04 | overview | 11 dated events, all cited |
| C02, C03 | comparison | right, both sources cited |
| F02 | follow-up | "not covered": no history until Phase 5 (expected, D-055) |
| F03 | follow-up | right (312), found without history |

Gemini use: flash-lite 67 of 450 on 2026-11-27 PT; Gemma 7.

## Test and lint output (2026-11-28 local, offline)
- `HF_HUB_OFFLINE=1 uv run pytest -q`: 764 passed, 2 deselected (live).
- `uv run ruff check --no-cache .`: All checks passed. `ruff format --check .`: 127 files
  already formatted. `scripts/check_spec.py`: OK.

## Design rules covered
- Rule 1 (question vs query): test_state, test_graph, test_generate. Rule 6 (no test words):
  test_prompts copy detector on analyze, IsREL, judge-2, generate. Rule 7 (schemas match
  prompts): test_prompts. Rule 8 (generation prompt, templates): test_prompts. Rule 11
  (citations): test_answer_format (full check with 4.4). Rule 12 (parallel grading):
  test_grading. Rule 14 (no domain words, optional state): test_no_domain_words, test_state.
  Rule 15 (loose relevance): test_grading, IsREL cases. Rule 19 (document text is data):
  escaping tests in test_grading and test_generate (injection test in 4.4). Rule 22 (grader
  accuracy): analyze 28/28, IsREL 24/25.

## Findings and limits
- T07: IsREL dropped both chunks that disprove the premise; 4.7 must decide how
  zero-relevant routing treats a trap.
- The trap answer T04 repeats the question in "not covered"; harmless, but a prompt fix may
  come with 4.4 or 4.7 if it recurs.
- Overview answers are weak until the stored-summary path (4.8).
- 12 demo questions are a small sample: these numbers show the node works, not its quality;
  quality is measured in Phase 7.

## Check by hand (owner)
1. Read the 12 answers in `eval/results/phase4_3_demo.jsonl` (`answer` field) or the table above.
2. Decide on the new state field `not_covered` (D-056 (5)).
3. Read D-054, D-055, D-056 in `docs/decisions.md`.

## Checkpoint questions (answers withheld until the owner replies)
1. After a rewrite, `retrieval_query` differs from `question`. Which of the two does
   `generate_from_context` answer, and what could go wrong if it used the other one?
2. In batched IsREL, a chunk the model leaves out of its answer counts as relevant. Why is
   that the safer choice here?
3. Why does the model return tags and quotes instead of writing `[file, p.N]` citations
   itself? What does that make possible in stage 4.4?

**Checkpoint outcome (2026-11-28):** the owner asked Claude Code to answer the three questions
instead of answering them; the answers were given in chat (Q1: the user's `question`, so a
rewritten query never changes what is answered; Q2: a wrongly kept chunk is removed later by
the strict IsSUP check, a wrongly dropped one is lost for good, as in T07; Q3: code builds the
locators and can check every tag and quote exactly before any LLM call, rule 17). Recorded as
**not answered by the owner**.

## Owner approval
Group {4.1 to 4.3} approved by the owner in chat on 2026-11-28 (D-049). Grader-case review for
later groups: Claude Code flags the borderline cases and the owner reviews only those (D-057).

---

# Group 2 report (stages 4.4 to 4.6): checking the answer

Plan `docs/plans/phase-4-group-2.md` (D-058), executed with superpowers:executing-plans and
TDD (owner exception); one fresh code review (superpowers:requesting-code-review, once).
Commit `8e7ee2a`. Branch `phase-4-graph`.

## What was built
- **4.4 is_sup:** a code check (every quote must be in the chunk it cites; failures never
  reach the model), then one strict, claim-level flash-lite call on the passing statements;
  code decides the verdict and the answer is rendered from verified statements only.
- **4.5 revise_answer:** fixes or removes only the unsupported claims, shows each kept
  statement's quotes, then back to is_sup; at most 2 revisions, within the 20-call limit.
- **4.6 is_use:** judges only the verified answer; confidence (high with ≥ 2 cited chunks,
  medium with 1) only on the fully supported, useful path.
- Injection test (rule 19), 25 IsSUP and 25 IsUSE grader cases, runner and CLI
  (`scripts/demo_check.py`) with a gate before the demo.

## Why this design
- Code checks what code can check (quotes), so the model only judges meaning.
- The verdict is computed from statements, and the model's own verdict counts only when it is
  stricter: the fresh review found a self-contradicting model output that would have shown an
  unsupported statement; that path now verifies nothing.
- The gate spends demo requests only after both graders pass on labelled cases.

## How to run
- Offline: `HF_HUB_OFFLINE=1 uv run pytest -q`; dry run
  `env -u GOOGLE_API_KEY -u GEMINI_API_KEY HF_HUB_OFFLINE=1 uv run python scripts/demo_check.py --dry-run`
- Live (done 2026-11-27 12:49 to 12:53 PT; do not re-run): `--max-flash 98`.

## Results (live, 60 flash-lite requests, 0 failures; day total 127 of 450)
| part | result |
|---|---|
| IsSUP cases | **24 / 25**; too strict 0, too lenient 1 (SUP16: "recycles 78 percent every year" accepted; the passage says 2025 only); unflagged 19 / 20 |
| IsUSE cases | **25 / 25** |
| gate (≥ 20 / 25 on both) | passed |
| demo (12) | fully supported 8, no support 4 (U04, U06, T07, F02: no statements); revised 0; useful 8 of 8; confidence high 2, medium 6; LLM calls median 5, max 5 (D-040: median ≤ 6, cap 20) |

## Test and lint output (offline, before the run)
- `pytest -q`: 880 passed, 2 deselected. ruff check: all passed; ruff format: 136 files
  formatted. check_spec: OK.

## Design rules covered
3 (verified-only answer; fallback in 4.7), 5 (revise), 13 (2 revisions, call limit), 15 (strict
support), 16 (issup model configurable), 17 (code check), 19 (injection test, all four
prompts), 22 (IsSUP 24/25, IsUSE 25/25).

## Findings and limits
- **The revision loop was not exercised live:** no demo answer was partially supported. It is
  covered by mocked tests only.
- IsSUP missed one overgeneralization (SUP16); 25 cases is a small sample.
- Same model writes and checks (D-054); a different checker can be tried in Phase 7.
- F02 has no statements but its "not covered" line is still rendered; how such answers are
  shown is 4.7's fallback.
- 7 minor review findings deferred (ledger, listed in the chat report).

## Check by hand (owner)
1. The demo answers: `answer` in `eval/results/phase4_6_demo.jsonl`.
2. SUP16: is the miss acceptable for now?

## Checkpoint questions (answers withheld until the owner replies)
1. Why does the code check run before the LLM support check, and what does it save?
2. The model said `fully_supported` but listed an unsupported claim without a statement tag.
   Why does the code then verify nothing instead of trusting "fully_supported"?
3. Why does IsUSE see only the verified answer, and never the passages?

**Checkpoint outcome (2026-11-28):** the owner asked Claude Code to answer the three questions;
the answers were given in chat (Q1: code can check a quote exactly and for free, so invented or
miscopied citations are removed before the model and a request is saved when nothing passes;
Q2: of two contradictory signals the cautious one is trusted, because showing an unsupported
statement as verified breaks rule 3 while withholding a correct one only costs a retry; Q3:
IsUSE judges relevance to the question, not truth, and sees exactly what the user would see).
Recorded as **not answered by the owner**.

## Owner approval
Group {4.4 to 4.6} approved by the owner in chat on 2026-11-28 (D-049, D-059).

# Group 3 report (stages 4.7, 4.8): rewrite loop, fallback, overview and comparison

Plan: [docs/plans/phase-4-group-3.md](../plans/phase-4-group-3.md); decision D-060. Built with
superpowers:executing-plans + TDD (owner exception); commits `c5c4e33`, `4da9f31`.

## What was built
- **rewrite_question** (prompt `rewrite-1`): a new search query when a pass finds nothing
  relevant, nothing supported or nothing useful; one shared cap of 2. It sees only the
  question, the queries already tried and the trigger (rule 9). Names, numbers and codes the
  model drops are put back in code.
- **fallback** (no LLM call): the best pass's verified statements with citations, or a
  not-found message that lists every query tried (D-007). Confidence: medium for a partial
  answer at the revision cap, low otherwise (owner decision 1).
- **Routing** (SPEC.md:40): zero relevant, no support or not useful -> rewrite while allowed;
  any cap or the call limit -> fallback. A rewrite needs room for a whole pass (4 calls) and
  generation needs room for its IsSUP check (final review fix).
- **IsREL v2** (`isrel-batch-2`): adds "a passage on the question's topic that contradicts
  an assumption in the question is relevant" (T07). Setting `isrel_prompt = 2`.
- **Overview path:** stored summaries; the document is picked in code with BGE (thresholds
  0.57 / 0.06, tuned offline on 12 hand-written probes, 12/12). Summary sentences are cited
  with their stored pages and pass the same checks.
- **Comparison path:** `split_comparison` (prompt `split-1`) gives one sub-question per
  target (2 to 4); each is searched on its own and merged.
- `doc_ids` reaches every search (D-051 deadline). T04 fix: a "not covered" item that only
  repeats the question is dropped.

## Why this design
Every path now ends in either a verified answer or an honest "not found", never in silence
(rule 3). The rewriter never sees an answer, so it cannot be steered by unverified text
(rule 9). Choosing the summary in code costs no request; the splitter costs one, because
splitting "compare X and Y" by string rules breaks on real wording.

## How to run
- Offline: `env -u GOOGLE_API_KEY -u GEMINI_API_KEY HF_HUB_OFFLINE=1 uv run pytest -q`.
- Tuning (0 requests): `... uv run python -m eval.overview_tune`.
- Dry run: `... uv run python scripts/demo_group3.py --dry-run`; live: see the script's
  docstring (retries 0, D-043).

## Results (live, 2026-11-28 PT; 1 + 37 + 40 = 78 flash-lite requests, 1 failure; matches `usage.py --attempts`)
| part | result | gate |
|---|---|---|
| report summary retry | done, 1 request | - |
| IsREL v2, 25 old cases | 24/25 (IR07, the same miss as v1); false positives 0 | >= 23, <= 1 ✅ |
| IsREL premise cases | 3/3 | >= 2 ✅ |
| splitter cases | 20/20 | >= 16 ✅ |
| rewrite cases | 7/10 measured; 8/10 after the RW04 scorer fix (owner decision) | >= 8 ✅ |
| demo (11 of 12 ran) | verified 8 (A22, P11, T04, O03, O04, C02, C03, F03); not found 3 (U04, U06, T07); confidence high 3, medium 5, low 3; LLM calls median 5, max 8; revised 0 | D-040 median <= 6 ✅ |

F02 failed with HTTP 503 "high demand" and was skipped (D-043); not retried. Its expected
outcome is "not covered" anyway (no chat history until Phase 5).

## Test and lint output (offline)
978 passed, 2 deselected; ruff check: all checks passed; 146 files already formatted;
`check_spec.py`: OK.

## Design rules covered
Rule 1 (the first search is the question: test_zero_relevant_then_relevant_is_verified),
2 (zero relevant -> rewrite: test_routing), 3 (fallback shows verified statements only:
test_fallback), 4 (no web node, setting off: test_no_web_node), 6/7/8/19 (new prompts in
test_prompts), 9 (test_rewriter_never_sees_answer), 11/17 (summary citations:
test_overview), 13 (test_the_call_limit_is_never_passed), 15 (IsREL v2 still loose),
18 (own overview and comparison paths), 20 (test_doc_ids_filter_and_owner,
test_overview_owner_isolation), 22 (IsREL v2, splitter and rewrite cases scored).

## Findings and limits
- **T07 is only half fixed.** IsREL v2 now keeps the two chunks that disprove the premise
  (2 of 5, was 0), but the generator wrote "the passages do not mention Maria Lindqvist"
  with no source and did not state the real CEO and headcount. The code check rightly
  rejected the uncited statement, so the answer ended as not found: safe, but not the
  expected premise correction. T04 shows the generator can correct a premise when a passage
  states the right value directly. A generation-prompt fix is an open item (Phase 7 or a
  later stage; it needs a new live check).
- The rewriter keeps "Maria Lindqvist" because the spec says names are kept exactly, so a
  rewrite cannot drop a false premise; IsREL and generation must handle it.
- Rewrite misses: RW06 wrote "E-21" as "E21"; RW10 dropped "Scope 2". In the graph the code
  puts both back.
- The revision loop is still not exercised live (no demo answer was partially supported).
- Overview thresholds sit in a narrow band (0.56 to 0.58) on 12 probes; re-check in Phase 7.
- Overview citations are checked against the summary sentence, not the page text.
- 4 minor review findings deferred (ledger: split call room, loose name matching for
  one-letter targets, narrow thresholds, not-found wording).

## Check by hand (owner)
1. The demo answers: `answer` in `eval/results/phase4_8_demo.jsonl` (C02 cites the capacity
   220,000 as of June and the upgrade to 240,000 in December from two documents).
2. T07: is a safe "not found" acceptable until the generation fix?

## Checkpoint questions (answers withheld until the owner replies)
1. Why does the rewriter get the question, the earlier queries and a trigger label, but
   never the answer it is trying to improve?
2. A question first verifies 2 statements, then after a rewrite only 1. Which does fallback
   show, and why?
3. Why did T07 end as "not found" even though the grader kept the chunks that disprove its
   premise?

**Checkpoint outcome (2026-11-28):** the owner said "do what is best"; Claude Code answered in
chat (Q1: an unverified answer could steer the new query toward its own mistakes, and the
trigger already says what went wrong, so the rewriter starts again from the user's need, rule
9; Q2: the earlier 2 verified statements, because the best pass is kept and a worse later pass
never erases it; Q3: the generator wrote an uncited "not mentioned" statement instead of the
correction, and the code check removes any statement without a valid source, so nothing was
verified). Recorded as **not answered by the owner**.

# Phase 4 summary (stages 4.1 to 4.8; 4.9 dropped, D-054/D-055)
The Self-RAG graph is complete: analyze -> (chat | [split] -> retrieve -> IsREL -> generate
-> IsSUP -> revise / IsUSE -> rewrite / fallback). Every shown statement is verified in code
and by a strict check; every path ends in a verified answer or a not-found message; every
intent has its own retrieval. Requests in Phase 4 groups: group 1: 67 flash-lite (40 + 18 + 9) and 7 Gemma; group 2: 60;
group 3: 78 (corrected from 79 in the Phase 4 follow-up: the cases sent 37, not 38). Open for later phases: T07 premise correction in generation, the revision loop
live, overview thresholds, `build_retriever` to `app/retrieval/` before Phase 6, chat
history (Phase 5).

## Owner approval
Phase 4 (groups 4.1 to 4.8) approved by the owner in chat on 2026-11-28 ("do what is best",
after the report and the T07 question), D-061. T07's safe "not found" is accepted as an open
item; F02 was skipped by a 503 and not retried. Merged into `main` with `--no-ff`.

# Phase 4 follow-up (D-062, 2026-11-28)
| check | result |
|---|---|
| generate-2 premise cases | 5/6 (GP06 missed) |
| generate-2 regular cases | 2/2 |
| revision loop, live | 3/3: each revised once, wrong value fixed, supported fact kept |
| fresh rewrite cases | 9/10 (RF08: "PX-114" written "PX114", repaired in code) |
| T04 through the graph (generate-2) | not verified: IsSUP rejected the correction 3 times |
| T07 through the graph (generate-2) | partial, medium: headcount 268 -> 312 cited; the CEO correction rejected |

38 requests, 0 failures. **generate-2 not adopted** (D-062 rule: T04 must stay verified);
`generate_prompt` is back to 1. The finding: the generator can now write the correction, but
the strict IsSUP check rejects a statement that names the false value, because that value is
not in the passage. The fix belongs in IsSUP and needs its own labelled cases and live check.
The revision loop is now proven live (open item closed).

# IsSUP premise fix (D-063, 2026-11-28)
| check | result |
|---|---|
| premise cases (issup-2) | 9/10; trap SUPP09 accepted (an invented "employs 120 people" inside a correction) |
| old IsSUP cases (issup-2) | 24/25; lenient only SUP16, as before |
| T04 (generate-2 + issup-2) | verified: "every 90 days rather than every 30 days" |
| T07 (generate-2 + issup-2) | verified, high: names the real CEO and the headcount change |

39 requests, 0 failures. **Not adopted** (D-063 rule: no trap may pass). The pair fixes the
premise questions, but issup-2 lets a fact packed into a correction skip its check, which
would show an unverified claim (rule 3). Both settings stay at 1; the next attempt needs a
stricter rule and fresh traps.
