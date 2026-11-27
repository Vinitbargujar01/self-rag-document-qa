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
