# Phase 2 report: Baseline (naive RAG)

**Status (2026-11-27):** all 83 questions answered, judged and scored offline
(`eval/results/baseline_scores.json`); owner hand-check of 15 verdicts done; metric targets
**approved 2026-11-27** (D-040); code review done (below). 498 tests pass. Remaining: the
owner's checkpoint answers, then commit and merge. Not merged.

**Goal:** a naive pipeline (embed the question, take the top-5 chunks, one generate call
with citations) that runs the 83 golden questions and records a measured reference. Later
phases must beat it. It deliberately has no relevance grading, no verification, no
rewriting and no fallback. Retrieval is measured offline (0 requests); generation and
judging cost 1 request per question each.

## (a) What was built
- `app/retrieval/naive.py`: vector-only top-5 over a read-only SQLite and a temp copy of
  Chroma (D-037). `app/baseline.py`: one generator call with structured citations, every
  citation checked in code. Prompts in `app/prompts.py` (`baseline-gen-1`, `judge-1`).
- `eval/judge.py`, `eval/metrics.py`; `eval/baseline_run.py` with the stages retrieval,
  generate, judge and score; the thin CLI `scripts/run_baseline.py`.
- Runner safety: request cap, retries 0, failure ledger, summary guard, storage fingerprint
  (D-039); a rate-limit margin of 3 per minute (D-041); a 503 skips its question and the run
  goes on (D-043).

## (b) Why this design
D-037 (baseline and read-only index), D-038 (scoring and pass rule), D-039 (runner safety),
D-041 (stay below Google's per-minute limit), D-042 (fewer stop points), D-043 (skip a 503).
The baseline must be naive on purpose: every Self-RAG node added in Phase 4 has to show what
it fixes against these numbers.

## (c) How to run
```
# 0 requests
HF_HUB_OFFLINE=1 uv run python scripts/run_baseline.py --stage retrieval
HF_HUB_OFFLINE=1 uv run python scripts/run_baseline.py --stage generate --dry-run
HF_HUB_OFFLINE=1 uv run python scripts/run_baseline.py --stage judge --dry-run
uv run python scripts/run_baseline.py --stage score   # writes eval/results/baseline_scores.json
# live (at most N requests; state N and get approval first)
HF_HUB_OFFLINE=1 SELFRAG_MAX_LLM_RETRIES=0 SELFRAG_CIRCUIT_COOLDOWN_SECONDS=60 \
  uv run --env-file .env python scripts/run_baseline.py --stage generate --max-requests N
uv run python scripts/usage.py --attempts
```
Offline commands run with `env -u GOOGLE_API_KEY -u GEMINI_API_KEY`.

## Request plan (D-025 budget: 220)
| Stage | Requests | Arithmetic |
|---|---|---|
| Retrieval metrics | 0 | local BGE |
| Staged generate (A01, U01, T01, TB01, F01) | 5 | 5 × 1 |
| Staged judge | 5 | 5 × 1 |
| Full generate | 78 | 83 − 5 already answered |
| Full judge | 78 | 83 − 5 already judged |
| **Total** | **166** | 5 + 5 + 78 + 78; headroom 220 − 166 = 54 |

Actual requests (2026-11-26 PT, `usage.py --attempts`): **173** in Phase 2 (90 generate,
83 judge), of which 7 failed: 6 with 503 and 1 with 429, all in generate; the same 7 are in
`baseline_failures.jsonl`. **8 live generate runs**, the first being the 5-question staged
run; before D-043, runs 1 to 6 answered 5, 1, 15, 4, 0 and 3 (28); after D-043, runs 7 and 8
answered 53 and 2 (55). Judge: 2 runs (5 staged, then 78), all OK. 173 is 7 over the plan of
166 (the 7 failed attempts) and 47 under the budget.

## Results by question type (self-judged, D-038; `--stage score`)

| type | n | hit@5 | MRR | pass | refusal acc. | citation validity (citations) |
|---|---|---|---|---|---|---|
| answerable | 49 | 0.96 | 0.89 | 46/49 | 0.96 | 1.00 (58) |
| unanswerable | 8 | n/a | n/a | 7/8 | 0.88 | 1.00 (1) |
| trap | 7 | 1.00 | 1.00 | 6/7 | 0.86 | 1.00 (7) |
| follow_up | 7 | 0.57 | 0.31 | 4/7 | 0.57 | 1.00 (4) |
| overview | 5 | 0.60 | 0.50 | 2/5 | 1.00 | 1.00 (21) |
| comparison | 7 | 1.00 | 0.81 | 4/7 | 0.57 | 1.00 (8) |
| **overall** | **83** | **0.91** | **0.81** | **69/83** | **0.88** | **1.00 (99)** |

Latency p50 2,705 ms / p95 9,268 ms (83 used, 0 unknown left out). 1 LLM call per answer.
Refusals: 8 of 9 should-refuse questions refused (missed: U06); 9 of 74 should-answer
questions wrongly said not found (F01, A13, T07, C01, C06, C07, F03, F07, P10).
Failed: F01, A13, A17, U06, T02, O03, O04, O05, C01, C06, C07, F03, F07, P10.
Unanswerable judge conflicts: none.

Expected failures, on purpose: overview (top-5 can't cover a document), unanswerable and
trap (nothing verifies or rejects premises), follow-ups (retrieval sees only the bare
question), comparison (top-5 often covers one document), conflicts (one value chosen).

### Owner hand-check (15 verdicts, 2026-11-27)
Small sample: 15 of 83 questions, all 7 traps picked on purpose, so traps are
over-represented and the rate is a rough check, not an estimate for the whole set.

| measure | agreement |
|---|---|
| verdict (correct / partial / incorrect) | 13 of 15 (0.87) |
| pass/fail under D-038 | 12 of 15 (0.80) |
| `premise_rejected` on traps | 6 of 7 (0.86) |

Disagreements (owner / judge / D-038 outcome owner vs judge):
- **T02:** correct, premise rejected / correct, `premise_rejected` empty / pass vs fail. The
  owner counts the refusal as rejecting the premise; the judge left the field empty.
- **T05:** partial / correct / fail vs pass.
- **O04:** correct / partial / pass vs fail.
On these 15 the owner passes 9 and the judge 8.

**U06:** owner and judge both say correct, but the unanswerable rule uses only the
`not_found` flag, which is false, so it fails under D-038 either way.

### `not_found` flag vs answer text (read-only check; no row changed)
- **U06** (unanswerable): flag false, but the text says the wattage is not stated (and adds
  the 230 V supply, with one citation).
- **T07** (trap): flag true, but the text corrects the premise and answers (CEO since 2021,
  headcount 312, two citations).
- Borderline, part answer and part "not stated": **P02** and **O03** (flag false);
  **C07** (flag true, with one citation).
The flag is the model's own claim, so refusal accuracy carries this noise.

## Metric targets (D-040) - approved 2026-11-27
Owner-approved 2026-11-27, as proposed with the changes to the flag, latency and calls rows.
For the Phase 7 comparison on the same 83 questions.

| metric | baseline | target | phase that should move it |
|---|---|---|---|
| hit@5, questions with facts | 0.91 | ≥ 0.95 | 3 (hybrid, rerank) |
| MRR | 0.81 | ≥ 0.85 | 3 |
| follow-up hit@5 | 0.57 | ≥ 0.85 | 5 (condensing) |
| pass, overall | 69/83 (0.83) | ≥ 75/83 (0.90) | 4 |
| pass, every type | lowest 0.40 (overview) | ≥ 0.70 for each type | 4.8, 5 |
| should-refuse refused | 8/9 | 9/9 | 4.4, 4.7 |
| false refusals | 9/74 | ≤ 3/74 | 3, 4.7 |
| citation validity, shown answers | 1.00 | 1.00 (unverified claims never shown, rule 3) | 4.4 |
| latency p95, processing time | 9.3 s (1 call; **includes** the limiter wait, see below) | ≤ 30 s, excluding time waiting for the rate limiter; the limiter wait is reported separately | 4, 8 |
| LLM calls per question | 1 | median ≤ 6, cap 20 (config) | 4 |
| judge agreement with owner | 0.87 verdict / 0.80 pass (n = 15) | ≥ 0.85 verdict on the Phase 7 hand-check | 7 |

Reported, not a target: `not_found` flag vs answer text, 2 clear mismatches in the baseline
(U06, T07); an offline check for it is defined in Phase 4.7.

Latency: the stored baseline `latency_ms` **includes the limiter wait**. `app/llm.py:449`
starts the clock before the limiter call at `:477`, `:531` sets `duration_ms`, and
`app/baseline.py:120` stores it; the wait itself is kept only in memory (`info.waits`,
`app/llm.py:411`). The attempt log's `duration_ms` is measured from the send
(`app/llm.py:481`, `:493`) and excludes it. Phase 7 must measure latency the same way for
the baseline and the new pipeline.

Calls: a full 83-question run needs about 500 requests for the answers (estimate) plus
about 83 for judging, more than the 450-a-day budget, so full runs are split over at least
2 Pacific days.

Notes:
1. The same 83 questions are used to develop and to compare, so results are optimistic;
   whether to hold some questions back is decided when Phase 7 is planned.
2. RAGAS targets are set in Phase 7.
3. Pass-rate targets are checked with one judge for both sides. If Phase 7 adds a judge
   different from the generator (D-022; needs a written proposal and a SPEC change), it
   first re-scores the 83 stored baseline answers (about 83 requests, estimate), and the
   comparison uses that re-score, not the self-judged 69/83.

## (d) Test and lint output (2026-11-27, offline)
```
$ env -u GOOGLE_API_KEY -u GEMINI_API_KEY HF_HUB_OFFLINE=1 uv run pytest -q
498 passed, 2 deselected in 80.11s (0:01:20)
$ uv run ruff check .
All checks passed!   # only with the cache: on 2026-11-27 `ruff check --no-cache .` found
                     # 3 import-order errors (I001), fixed on branch fix-lint-imports
$ uv run ruff format --check .
80 files already formatted
$ uv run python scripts/check_spec.py
OK: SPEC.md matches the approved version (b7ded423d5e7...)
```

## (e) Design rules covered
Rule 1 (question and search query separate; follow-ups retrieve on the question),
rule 11 (citations on answers), rule 17 (every citation checked in code):
`tests/unit/test_baseline.py`. Rule 8 (context only, cites, says when not enough; template
test), rule 14 (no domain words), rule 6 (judge prompt has no test words):
`tests/unit/test_baseline_prompts.py`. Rule 19 (document text is data): both files.
Rule 20 (no other owner's chunks): `tests/security/test_isolation.py` and
`tests/unit/test_baseline.py`. Runner safety (D-039, D-043): `tests/unit/test_baseline_run.py`;
scoring (D-038): `tests/unit/test_baseline_score.py`.

## Code review (main..HEAD, offline, 2026-11-27)
4 commits, 25 files, +2,874 / −3. No change needed before merge; findings for later phases:
1. **Traps whose premise is a thing that doesn't exist** (T02, error code E-99): the judge
   prompt asks for `premise_rejected` only "when the reference says the question rests on a
   false assumption", and the judge is not told the question type, so a refusal can leave it
   empty. Options for the owner: tell the judge the type, or treat a correct refusal as
   rejecting the premise. A scoring change needs a decision; not changed here.
2. **`not_found` is the model's own flag** and disagrees with its text twice (U06, T07). The
   unanswerable pass rule and refusal accuracy depend on it (D-038).
3. **Passages are wrapped in `<document>` tags without escaping**: a document containing
   `</document>` could close its tag early. The prompt treats text as data (rule 19 tests
   pass); worth an escaping test in Phase 4 or 8.
4. **The daily failure limit is checked only when a run starts**, so one run can end with up
   to 5 failures over it (D-039 says "refuses to start"; behavior matches the decision).
5. After a 503 the runner always waits the cooldown, even if the next question is cached or
   the cap is reached (up to 60 s lost; harmless).

## (f) Check by hand
- Done: 15 judge verdicts (above).
- The 3 disagreements (T02, T05, O04) and the flag cases (U06, T07): agree with the
  description above or correct it.
- Done: metric targets (D-040), approved 2026-11-27 with changes.
- The report document's `summary_*` fields are unchanged: the runner printed
  `summary fields unchanged: True` and `original storage unchanged: True` after every run
  from 09:47 PT on 2026-11-26 (the 4 earlier runs' output was not kept here; UNVERIFIED).
  Nothing under `eval/results` is staged.

## (g) Checkpoint questions (answers withheld until the owner replies)
1. T02 refused correctly, yet it counts as a fail. Which part of the scoring causes this, and
   why is it a measurement problem rather than a model problem?
2. Comparison questions have hit@5 = 1.00 but pass only 4 of 7, mostly by saying "not
   found". How can retrieval look perfect and the answer still refuse, and which later
   phase or node targets it?
3. Why is a self-judged pass rate of 83% not enough on its own to set targets, and what does
   the 15-question hand-check add?
