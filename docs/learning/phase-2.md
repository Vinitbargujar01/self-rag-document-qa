# Phase 2 report: Baseline (naive RAG)

**Status (2026-11-26 PT):** all 83 questions answered and judged; scored offline
(`--stage score`, `eval/results/baseline_scores.json`); 498 tests pass. Waiting for: the
owner's hand-check of 15 verdicts (`eval/results/baseline_handcheck.md`), metric targets
(D-040), the report sections (c) to (g).

**Goal:** a naive pipeline (embed the question, take the top-5 chunks, one generate call
with citations) that runs the 83 golden questions and records a measured reference. Later
phases must beat it. It deliberately has no relevance grading, no verification, no
rewriting and no fallback. Retrieval is measured offline (0 requests); generation and
judging cost 1 request per question each.

## (a) What was built
Offline code written (no live results yet): `app/retrieval/naive.py`, `app/baseline.py`,
`eval/metrics.py`, `eval/judge.py`, `eval/baseline_run.py`, and the thin CLI
`scripts/run_baseline.py`; prompts in `app/prompts.py`; two settings in `app/config.py`.

## (b) Why this design
See D-037 (baseline and read-only index access), D-038 (scoring), D-039 (runner safety).

## (c) How to run
_To be filled when the runner exists._ Every live command: `SELFRAG_MAX_LLM_RETRIES=0`,
`--max-requests N`, then `uv run python scripts/usage.py --attempts`.

## Request plan (D-025 budget: 220)
| Stage | Requests | Arithmetic |
|---|---|---|
| Retrieval metrics | 0 | local BGE |
| Staged generate (A01, U01, T01, TB01, F01) | 5 | 5 × 1 |
| Staged judge | 5 | 5 × 1 |
| Full generate | 78 | 83 − 5 already answered |
| Full judge | 78 | 83 − 5 already judged |
| **Total** | **166** | 5 + 5 + 78 + 78; headroom 220 − 166 = 54 |

Actual requests (2026-11-26 PT, `usage.py`; 181 that day minus 8 from Phase 1): about
**173**, of which 7 failed: 6 with 503 and 1 with 429 (`baseline_failures.jsonl`).
Generate took 7 live runs; after D-043 (skip a 503 and continue) one run answered 53.
Judge: one run, 78 of 78 OK.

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

Latency p50 2,705 ms / p95 9,268 ms (83 used, 0 unknown left out).
Failed: F01, A13, A17, U06, T02, O03, O04, O05, C01, C06, C07, F03, F07, P10.
False refusals (should answer, said not found): F01, A13, T07, C01, C06, C07, F03, F07, P10.
Missed refusal: U06. Unanswerable judge conflicts: none.
**T02:** a correct refusal, judge `correct`, but `premise_rejected` is null, so the trap rule
counts it as a fail; for the owner's hand-check.
Judge agreement on 15 hand-checked verdicts: _pending_ (small sample).

Expected failures, on purpose: overview (top-5 can't cover a document), unanswerable and
trap (nothing verifies or rejects premises), follow-ups (retrieval sees only the bare
question), comparison (top-5 often covers one document), conflicts (one value chosen).

## Proposed metric targets (D-040, after owner approval)
_Proposed after the baseline numbers exist._

## (d) Test and lint output
_Pending._

## (e) Design rules covered
_Pending: tests for rules 1, 8, 11, 14, 17, 19, 20 pass offline; the report waits for the live runs._

## (f) Check by hand
- The 5 staged answers and their citations (open the corpus only in a viewer that can't save).
- 15 judge verdicts: all 7 traps plus 8 across the other types.
- The report document's `summary_*` fields are unchanged; nothing under `eval/results` is staged.

## (g) Checkpoint questions (answers withheld until the owner replies)
1. What would make the 5 staged answers miss in the full run, and what would that cost?
2. A trap question has hit@5 = 1 but fails. Did retrieval or generation fail, and which
   Phase 4 node targets it?
3. Why is follow-up retrieval on the last question alone expected to fail, and why not fix it
   in the baseline?
