# Phase 7: Evaluation

Plan: [../plans/phase-7.md](../plans/phase-7.md). Decisions: D-069 (design), D-071 (judge-3 for traps). Scores: `eval/results/phase7/scores.json` (ignored by git; made by `scripts/phase7_report.py`).

## Goal (5 sentences)
Measure the Self-RAG system against the Phase 2 naive baseline on the same 83 golden questions, with one judge and one pass rule (D-038). Run two main arms (`selfrag_full`: hybrid search with neighbour expansion; `selfrag_vector`: vector search only) and three ablations on a 30-question subset (no context, no revision, no rewrite). Score retrieval and answers against the D-040 targets, report the 18 held-back questions as the fair "unseen" score, and say what the judge cannot tell us. Every live run has a dry run first, a request cap and the D-043 stop rules, and the whole phase stays under 2,000 requests. The report states the gaps: a self-judged measurement, no RAGAS, 83 questions used during development, and a hand check written by Claude.

## New terms
Arm, ablation, held-back score, self-judged, processing latency, reservation, hand check, premise rejected, judge-3 (see the glossary).

## Group 7.1: offline build (0 requests; commit `4e79226`)

### (a) What was built
- `eval/phase7.py`: the five arms, a separate Phase 7 cache, the answer stage (one question at a time, resumable), the judge and retrieval stages, scoring, the hand check, and a request log (`sent.jsonl`) with the 2,000 hard stop.
- `scripts/run_phase7.py`: one arm, one stage per command (`answers`, `judge`, `retrieval`, `reset-traps`), with `--dry-run` and `--max-requests`.
- `scripts/phase7_report.py` (comparison, D-040 targets, held-back, ablations, calibration, overview modes), `scripts/phase7_handcheck.py` (blind sheet of 20 answers, then `--score`).

### (b) Why this design
A run that stops at its cap or on a 503 must resume without paying twice, so answers and verdicts are saved one by one and the cache is keyed on the exact prompt. The ablations reuse identical calls from `selfrag_full` until they diverge, which keeps them cheap and makes "no change" visible as zero new requests. Storage is read only (D-037), so a measurement can never change what it measures.

### (c) How to run (offline checks, 0 requests)
    env -u GOOGLE_API_KEY -u GEMINI_API_KEY HF_HUB_OFFLINE=1 uv run python scripts/run_phase7.py --arm selfrag_full --stage judge --dry-run --max-requests 10
    env -u GOOGLE_API_KEY -u GEMINI_API_KEY HF_HUB_OFFLINE=1 uv run python scripts/phase7_report.py --agreement 0.8
Live runs add `SELFRAG_MAX_LLM_RETRIES=0 SELFRAG_CIRCUIT_COOLDOWN_SECONDS=60 uv run --env-file .env` and `--max-requests N`; the owner ran each in Terminal after a yes.

## Group 7.2: live runs (2026-11-29 to 2026-12-01 PT)

| Run | Requests | Notes |
|---|---|---|
| `selfrag_full` answers | 440 (420 + 20) | 83 of 83 over 5 runs; first run stopped on 503s (A03, A07, A08 failed, retried later) |
| `selfrag_full` judge | 87 + 7 | 4 judge calls hit a 503 and were retried; 7 trap re-judges after D-071 |
| `selfrag_vector` answers | 276 | 6 runs; a 503 spell, then one 504 (C07, a 60 s timeout, passed on retry) |
| `selfrag_vector` judge | 50 + 5 | 33 calls came from the cache; 5 trap re-judges |
| ablation answers | 20 | `abl_no_context` 20; `abl_no_revision` 0; `abl_no_rewrite` 0 |
| ablation judge | 13 | 6 + 1 + 6 |
| **Phase 7 total** | **898 of 2,000** | days: 2026-11-29 (420), 2026-11-30 (433), 2026-12-01 (45) |

Every failure was a Google 503 "high demand" (one 504); all were skipped or stopped under D-043 and re-run later, nothing was lost. The two overload spells began at about 2 AM Pacific; two samples prove nothing. Some latency rows were slowed by them.

### (d) Tests and lint (2026-12-01)
1300 passed, 2 live deselected (`HF_HUB_OFFLINE=1 uv run pytest -q`); ruff check and format clean; spec hash OK (`check_spec.py`).

## Results

### Comparison (83 questions; `scores.json`)
| metric | naive | selfrag_vector | selfrag_full |
|---|---|---|---|
| pass | 69/83 | 70/83 | **73/83** |
| hit@5 | 0.91 | 0.95 | **1.00** |
| MRR | 0.81 | 0.86 | **0.91** |
| refusal accuracy | 0.88 | 0.95 | **1.00** |
| citation validity | 1.00 | 1.00 | 1.00 |
| LLM calls median | - | 5 | 5 |

`selfrag_full` p95 processing latency 16.8 s (waits excluded); the rate limiter waited 1,473 s in total (p95 46 s per question). Latency is reported for `selfrag_full` only: the other arms reuse its cached calls.

### D-040 targets for `selfrag_full`: 13 of 16 met, 3 not met
| target | result | status |
|---|---|---|
| pass overall >= 75/83 | 73 | **not met** |
| pass overview >= 0.70 | 0.60 (3 of 5) | **not met** |
| judge agreement >= 0.85 | 0.80 (16 of 20) | **not met** |
| hit@5 >= 0.95, MRR >= 0.85, follow-up hit@5 >= 0.85 | 1.00, 0.91, 1.00 | met |
| pass answerable / unanswerable / comparison / follow-up >= 0.70 | 0.90 / 1.00 / 0.86 / 1.00 | met |
| pass trap >= 0.70 | 0.714 (5 of 7) | met, narrowly (see D-071) |
| should-refuse refused 9/9, false refusals <= 3/74, citation validity 1.00 | 9, 0, 1.00 | met |
| latency p95 <= 30 s, LLM calls median <= 6 | 16.8 s, 5 | met |

### Questions that missed (pass rule, D-038)
- `selfrag_full` failed 10: A17, A22, P06, X01, X02 (answerable); T02, T07 (trap); O01, O05 (overview); C06 (comparison).
- `selfrag_vector` failed 13: A11, A13, A17, A22, P08, P10, X01; T02, T07; O01, O05; C06; F07.
- Overview misses: O01 partial (no warranty extension, no 2026 guidance), O05 incorrect.
- T02 fails by the pass rule's own quirk: a correct refusal has `premise_rejected` empty. It failed the same way under judge-1; it was not changed.
- T07 fails for a real reason: the answer gives the right headcount but never says Maria Lindqvist is not the CEO.
- A sensitivity, not a result: the judge was stricter than the hand check on A22 and P06 (and T02 fails only by the quirk). Counting those three would give 76/83. They stay failures here.

### Ablations (30 questions, vs `selfrag_full` 23/30)
| ablation | passed | vs full |
|---|---|---|
| no context (no expansion, no budget) | 21/30 | -2, within noise |
| no revision | 23/30 | +0 |
| no rewrite | 23/30 | +0 |

`abl_no_revision` and `abl_no_rewrite` sent 0 requests: every call was already in the cache. Revision fired on 1 of these 30 (T07; 3 of 83 overall), so 29 of 30 answers are identical. Rewrite fired on 6 (U02, U03, U04, U06, T02, S01); all six are "not found" with or without it, and only the list of searches in the answer differs. With 30 questions none of these differences is measurable; the honest reading is "no effect shown", not "no effect".

### Held-back (unseen, 18 questions; `selfrag_full`)
13/18: answerable 2/3, unanswerable 3/3, trap 2/3, overview 1/3, comparison 2/3, follow-up 3/3.

### Other measurements
- Confidence vs pass: high 12/14, medium 53/59, low 8/9. Confidence does not separate passes from failures on this set.
- Paraphrase probes (Phase 3 open item, D-047), top 5 of 12: keyword 6, vector 10, hybrid 7, hybrid with expansion and budget 10. The weakness of plain hybrid on paraphrases is real; the full arm's expansion and budget recover it. PP02 (lead time) is found by none.

## Judge and hand check

### (e) The judge (D-071)
- Hand check: 20 `selfrag_full` answers, picked by type with a fixed seed, judged blind. The verdicts were written by Claude at the owner's explicit request, **not by the owner** (`eval/results/phase7/handcheck_provenance.txt`). Agreement with the judge: **0.8** (16 of 20), target 0.85. The owner chose to report it as it is.
- Disagreements: A22 and P06 (judge stricter), C01 (judge more lenient), T07 (judge wrong).
- T07 showed a real judge error: two near-identical answers that never say the premise is false were graded in opposite ways by judge-1. judge-2 would not have fixed it. **judge-3** (traps that are not refusals only) counts a premise as rejected only when the answer says it is wrong or gives the contradicting fact.
- First live re-judge: T07 became incorrect, T01 and T03 to T06 stayed correct, but T02 (a correct refusal) was graded incorrect. T02 went back to judge-1 (cached, 0 requests), and D-071 records the correction.
- Effect: `selfrag_full` trap pass changed from 6/7 to 5/7. The earlier "7 of 7" was never true: T02 never passed the rule.
- Remaining noise: the model ignores the temperature setting (D-027), so the same input can get different verdicts.

### (f) Gaps stated, not hidden
- Self-judged: the judge and the generator are the same model family.
- No RAGAS or other independent grader.
- 83 questions were used during development; only the 18 held-back are unseen, and 18 is small.
- The hand check is Claude's, not a human's.
- The ablations use 30 questions, so differences of one or two questions are noise.
- A day of 503s means some latency numbers look worse than the system is.

### (g) Open items
- Hand-check agreement 0.8 against 0.85: the owner may redo the check by hand later.
- Overview pass 0.60 (O01 partial, O05 incorrect) and the overview thresholds (Phase 4 open item).
- T07: the generator never corrects a false premise (generate-2 was not adopted, D-062; IsSUP fix open, D-063).
- Stored chat text after a document delete, and collection delete deleting its chats (Phase 8).

## Checkpoint questions (answers withheld)
1. In `selfrag_full` and `selfrag_vector`, the T07 answers were almost the same text, yet judge-1 graded one correct (premise rejected) and one incorrect. Give two reasons this can happen, and say what judge-3 changed to make T07 fail in both arms.
2. `abl_no_revision` sent 0 requests and 29 of its 30 answers equal `selfrag_full`'s. Why were no requests needed, and why does this not prove that revision is useless?
3. `selfrag_full` passed 73 of 83, below the target of 75. The judge was stricter than the hand check on A22 and P06, which would make 75 or more. Why can't the report simply count them as passes?

### Checkpoint answers (written by Claude Code at the owner's request, 2026-12-01)
1. Two reasons the T07 verdicts differed: the judge's model ignores the temperature setting
   (D-027), so near-identical input can get different verdicts; and judge-1's rule marks a
   premise rejected only if the answer "clearly says the assumption is wrong", while "the
   documents do not cover X" can be read either way and the prompt never says which (the two
   answers were also worded slightly differently). judge-3 counts a premise as rejected only
   when the answer says it is wrong or gives the contradicting fact; "not covered" no longer
   counts, unless the reference itself says the information is absent. T07 then failed in
   both arms.
2. Revision fired on only 1 of the 30 questions (T07). With revision off, the other 29 take
   the same path and make the same calls as `selfrag_full`, and every call was already in the
   cache, so nothing was sent. It does not prove revision is useless: the benchmark rarely
   needs it (3 of 83 questions) and 30 questions cannot show a small effect, so the honest
   reading is "no effect shown". On T07 revision ran twice and the answer still ended
   partially supported.
3. The pass rule and the judge were fixed before the results (D-038, D-040); changing verdicts
   after seeing a score that misses the target would be moving the goalposts. The hand check's
   "correct" on A22 and P06 was one reading (Claude's), not an independent human's, and the
   judge's A22 "partial" follows its own rule because the reference includes "down 6 percent".
   The report gives 73 as the result and 76 only as a labelled sensitivity.
