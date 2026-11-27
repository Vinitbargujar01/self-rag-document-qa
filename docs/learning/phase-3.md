# Phase 3 report: Retrieval (hybrid search, reranker, neighbor expansion, context budget)

**Status (2026-11-27):** steps 0 to 9 done on branch `phase-3-retrieval`. Not committed,
not merged; waiting for the owner's checkpoint answers and approval. 0 Gemini requests.

**Goal:** Phase 3 replaces vector-only top-5 retrieval with a pipeline that can be switched
on and off step by step: vector + FTS5 keyword search fused with RRF, then a local
cross-encoder reranker, then neighbor-chunk expansion and a context token budget. Each step
is built test-first and switched from `app/config.py`. Each one is measured offline on the
same read-only Phase 1 index (D-037), with every system ending at the same final k = 5. We
measure how much each step moves hit@5, MRR@5, all-facts@5, context tokens and chunk count
against the Phase 2 baseline, by question type and by question. The phase sends no Gemini
request; answer quality waits for Phase 4/7.

Decisions: D-044 (MRR@5 and the gate), D-045 (MMR deferred to 4.8), D-046 (every
configuration tried, the base, the reranker rejection, expansion and budget, the defaults).

## What was built
- `app/retrieval/keyword.py`: FTS5 keyword search on the read-only, immutable index; the
  same query as `Database.keyword_search`, proven identical by test.
- `app/retrieval/fusion.py` and `hybrid.py`: reciprocal rank fusion of vector and keyword
  candidates (k = 60, pool 25); ties keep the order of first appearance, vector first.
- `app/retrieval/rerank.py`: a switchable cross-encoder reranker (BAAI/bge-reranker-base on
  CPU, 512-token window), reading the body or title + section + body. Tried, rejected, off.
- `app/retrieval/expand.py`: neighbor expansion (chunk_index ± 1, same document, no
  duplicates, a retrieved chunk never becomes another's neighbor).
- `app/retrieval/context.py`: the 3000-token budget (BGE tokens on the block as sent; the
  weakest groups dropped first) and the strongest-first, second-strongest-last order.
- `app/baseline.py`: `format_document`, the one place that builds a chunk's prompt block
  (the baseline prompt is unchanged, pinned by hash).
- `eval/retrieval_eval.py` and `scripts/run_retrieval_eval.py`: the offline harness (hit@1/3/5,
  MRR@5 and @10, all-facts@5, context size, seconds per question, changes against the
  stored Phase 2 rows, the D-044 gate, the comparison table), every run inside the D-037
  storage fingerprint check. `scripts/fetch_models.py --reranker`: the exact-file download.
- `app/config.py`: the switches (`retrieval_mode`, `reranker`, `reranker_text`,
  `neighbor_expansion`, `neighbor_window`, `context_budget`) with the winner as default;
  `eval/baseline_run.py`: `BASELINE_RETRIEVAL`, the Phase 2 baseline's own pins.

## Why this design
- Each feature is one switch, and every compared system is a named set of explicit settings
  that ends with the same final k = 5, so each number measures one change.
- Hit@5 and MRR@5 are read on the ranked 5 before expansion (D-044), so expansion and the
  budget can only change the context, never the ranking; all-facts in context measures them.
- Vector and keyword find different things: vector finds paraphrases, keyword finds exact
  names and codes. RRF fuses ranks, not raw scores, so cosine and BM25 never need the same
  scale.
- The keep rules for expansion and budget were set before the results (owner).

## How to run (offline, 0 requests)
- One configuration (prints the per-type report, the rank changes and the gate):
  `env -u GOOGLE_API_KEY -u GEMINI_API_KEY HF_HUB_OFFLINE=1 uv run python scripts/run_retrieval_eval.py --config vector`
- Every configuration and the comparison table (the three reranker runs take about 2 min each):
  `env -u GOOGLE_API_KEY -u GEMINI_API_KEY HF_HUB_OFFLINE=1 uv run python scripts/run_retrieval_eval.py --config all`
- The reranker model (once, network on, owner approval): see `scripts/fetch_models.py --reranker`.

## Results (`--config all`, 2026-11-27; 75 questions with facts, final k = 5)
Tokens are BGE tokens of the context as sent (`format_document`), not Gemini tokens. The
gate is D-044 (hit@5 ≥ 69/75, no type's hit@5 count lower, MRR@5 not lower than 0.8087).

| config | hit@5 | MRR@5 | MRR@10 | all-facts@5 | all-facts in context | chunks | tokens mean | tokens max | s/q p50 | gate |
|---|---|---|---|---|---|---|---|---|---|---|
| vector (Phase 2 baseline) | 68/75 | 0.8087 | 0.8109 | 64/75 | 64/75 | 5.00 | 987 | 1677 | 0.006 | FAIL |
| keyword | 74/75 | 0.8971 | 0.8971 | 70/75 | 70/75 | 4.95 | 881 | 1665 | 0.000 | PASS |
| hybrid | 72/75 | 0.8811 | 0.8811 | 67/75 | 67/75 | 5.00 | 990 | 1669 | 0.006 | PASS |
| vector_rerank | 64/75 | 0.7438 | 0.7523 | 60/75 | 60/75 | 5.00 | 984 | 1680 | 1.346 | FAIL |
| hybrid_rerank | 65/75 | 0.7678 | 0.7794 | 60/75 | 60/75 | 5.00 | 979 | 1680 | 1.362 | FAIL |
| hybrid_rerank_ctx (variant 1) | 72/75 | 0.8733 | 0.8750 | 67/75 | 67/75 | 5.00 | 923 | 1659 | 1.455 | FAIL |
| hybrid_expand | 72/75 | 0.8811 | 0.8811 | 67/75 | 70/75 | 9.55 | 1989 | 4533 | 0.006 | PASS |
| **hybrid_expand_budget** (default) | 72/75 | 0.8811 | 0.8811 | 67/75 | 70/75 | 8.75 | 1736 | 2995 | 0.006 | PASS |

All-facts per question type (reported, not gated), as all-facts@5 / all-facts in context:

| config | answerable (49) | trap (7) | overview (5) | comparison (7) | follow_up (7) |
|---|---|---|---|---|---|
| vector | 47 / 47 | 7 / 7 | 2 / 2 | 4 / 4 | 4 / 4 |
| keyword | 49 / 49 | 7 / 7 | 2 / 2 | 6 / 6 | 6 / 6 |
| hybrid | 49 / 49 | 7 / 7 | 1 / 1 | 5 / 5 | 5 / 5 |
| vector_rerank | 44 / 44 | 6 / 6 | 2 / 2 | 5 / 5 | 3 / 3 |
| hybrid_rerank | 45 / 45 | 6 / 6 | 1 / 1 | 5 / 5 | 3 / 3 |
| hybrid_rerank_ctx | 47 / 47 | 6 / 6 | 2 / 2 | 6 / 6 | 6 / 6 |
| hybrid_expand | 49 / 49 | 7 / 7 | 1 / 3 | 5 / 6 | 5 / 5 |
| hybrid_expand_budget | 49 / 49 | 7 / 7 | 1 / 3 | 5 / 6 | 5 / 5 |

- **Base = hybrid**, for robustness, not score (D-046): keyword scores higher here but
  finds nothing when the user's words differ from the document's, sometimes returns fewer
  than 5 chunks, and ranked 7 baseline hits lower (hybrid: 1, P13 1 → 2). Keyword stays as
  a Phase 7 ablation.
- **Reranker rejected on this benchmark** (D-046); no bug found. Code and switch kept,
  default off. Model commit `2cfc18c9415c912f9d8155881c133215df768a70`. If a later phase
  turns it on, the Phase 9 Docker image must include the model (about 1.1 GB).
- **Expansion and budget kept** under the owner's rules (below). The default context is
  **about 75% larger** in tokens than plain hybrid (mean 1736 against 990).
- **Phase 2 baseline unchanged:** it pins its own settings (`BASELINE_RETRIEVAL`), and its
  prompt and cache key are pinned by hash (`tests/unit/test_baseline_pinned.py`).

## Notes
- **Context tokens (step 7):** the budget counts BGE tokens, not Gemini tokens, on the
  text that is actually sent to the model. Today that is each chunk's block as the generator
  prompt builds it (`app/baseline.py:77-80`):
  `<document id="…" source="[file, locator]">` + the chunk body + `</document>`. The
  embedding prefix (title and section path in `embed_text`) is not sent, so it is not
  counted. Since step 7, `context_tokens` counts these blocks for every configuration
  (before step 7 it counted the chunk body only, so earlier token numbers were lower).
- **Scale:** the corpus has 59 chunks, so one question is 1/75 = 1.3 points of hit@5, and
  a rerank pool of 25 is 42% of the corpus.

- **What the gate cannot see (owner decision, recorded in D-046 at step 8):** the D-044
  gate counts hit@5, so it cannot see drops in all-facts@5. Example: under `hybrid`,
  overview all-facts@5 falls from 2/5 to 1/5 while the gate passes. The step 8 table
  therefore reports all-facts@5 per question type (reported, not gated).
- **P10 and A13 hits are real (checked 2026-11-27):** under `keyword` and `hybrid`, the
  matched chunk contains the fact's evidence sentence word for word. P10's chunk (page 3,
  "Operations") contains "Average order lead time fell from 19 days to 11 days"; FTS5's
  porter stemmer matches the question's "orders" to "order". A13's chunk ("Maintenance")
  contains "A blinking amber status light means a filter replacement is due".

## Open items
- **For Phase 4: confidence needs another signal.** SPEC.md:43 and D-008 plan confidence
  from rerank scores ("strong rerank scores"). The reranker is off (D-046), so Phase 4
  must choose another signal, for example RRF scores or the grader's relevance verdicts,
  and set its thresholds from the benchmark.
- **For Phase 7: hybrid can bury a passage that only vector search finds (paraphrased
  questions).** Found 2026-11-27 while answering checkpoint question 3; re-run and
  reproduced the same day on branch `docs-phase3-hybrid-weakness` (read-only, offline,
  0 requests, storage fingerprint unchanged, all 12 ranks equal to the first run).
  - **Method:** keyword and vector search each return k = 25 chunks; hybrid is RRF
    (k = 60) over those two pools of 25 (the Phase 3 settings). The table gives the rank of
    the first chunk matching the fact's locator (D-019), or "-" if it is not in the 25. A
    rank above 5 is a miss at the final k = 5. Expansion and budget don't change ranks.

    | # | question | target fact | keyword | vector | hybrid |
    |---|---|---|---|---|---|
    | 1 | What does the orange warning lamp signal? | M-AMBER | - | - | - |
    | 2 | How quickly do buyers get their purchases now? | R-LEADTIME | - | - | - |
    | 3 | When is the team returning to the lake? | N-NEXT | 4 | 1 | 1 |
    | 4 | How much carbon came from purchased electricity? | R-EMISSIONS | - | 1 | **11** |
    | 5 | How many people does the firm employ? | R-HEADCOUNT | - | 1 | **15** |
    | 6 | Who runs the company? | R-CEO | 5 | 1 | 1 |
    | 7 | Will shareholders get a payout this year? | R-DIVIDEND | 3 | 1 | 2 |
    | 8 | How hot can the incoming water be? | M-MAXTEMP | 8 | 2 | 4 |
    | 9 | How often should I swap the coarse pre-filter? | M-SEDIMENT | - | 1 | **16** |
    | 10 | Who was on the survey crew? | N-TEAM | 5 | 1 | 2 |
    | 11 | How big is the lake? | N-AREA | 1 | 1 | 1 |
    | 12 | Did the engine on the boat break? | N-MOTOR | 2 | 2 | 2 |

  - **Summary:** in the top 5, vector 10/12, hybrid 7/12, keyword 6/12. On the benchmark
    the order is reversed (hybrid 72/75, vector 68/75). In 3 questions (4, 5, 9) hybrid
    buried a vector rank-1 passage at rank 11, 15 and 16. In 3 more (7, 8, 10) hybrid ranked
    the passage lower than vector but kept it in the top 5 (1 → 2, 2 → 4, 1 → 2). Question 8
    is the reverse case: keyword misses (rank 8) and hybrid still finds it (rank 4).
  - **Cause:** RRF rewards agreement over one strong vote. Each pool is 25 of only 59
    chunks, so most chunks appear in both lists. A chunk in both lists at ranks up to 25
    scores at least 2/85 ≈ 0.0235, more than a rank-1 vote from one list (1/61 ≈ 0.0164).
    Keyword search rarely returns nothing: its terms are joined with OR and common words
    are not filtered, so it adds stray matches.
  - **Limits:** 12 questions written by the assistant after seeing the corpus; the second
    batch of 8 (questions 5 to 12) was written after seeing question 4 fail, so the count
    may be biased. They are not in the golden set and were not used for tuning. This is a
    signal, not a measurement.
  - **Why it waits:** Phase 4's rewrite step (4.7) writes a new search query when nothing
    relevant is found, and relevance grading (4.2) filters stray chunks; both may recover
    some of these losses.
  - **Phase 7:** ablation of vector against hybrid (and full Self-RAG) on a paraphrase set
    written in advance and reviewed by the owner (a benchmark change). Possible fixes (RRF
    weights, a smaller keyword pool, filtering common words) are decided then. No code or
    default was changed for this item.

## Rules for steps 6 and 7 (owner, set before results) and the outcome
- Expansion is kept only if all-facts in context is higher than plain hybrid (67/75)
  overall and lower for no question type. **Pass:** 70/75; no type lower.
- The budget is kept only if tokens are ≤ 3000 for every question and all-facts in
  context is not lower than with expansion alone. **Pass:** max 2995; 70/75, no type lower.
- hit@5 and MRR@5 must equal plain hybrid in both. **Pass:** the final 5, the first-hit
  rank and the reciprocal rank are identical to hybrid for all 75 questions.

## Test and lint output (2026-11-27, offline, all with `env -u GOOGLE_API_KEY -u GEMINI_API_KEY`)
```
HF_HUB_OFFLINE=1 uv run pytest -q
580 passed, 2 deselected in 91.85s (0:01:31)
uv run ruff check --no-cache .
All checks passed!
uv run ruff format --check .
97 files already formatted
uv run python scripts/check_spec.py
OK: SPEC.md matches the approved version (b7ded423d5e7...)
HF_HUB_OFFLINE=1 uv run pytest -q -k test_corpus_files_match_the_manifest
1 passed, 581 deselected in 4.75s
```
82 new tests in Phase 3 (498 before): `test_retrieval_eval.py` 25, `test_keyword_search.py`
12, `test_rerank.py` 11, `test_context_budget.py` 9, `test_expand.py` 8, `test_fusion.py` 7,
`test_baseline_pinned.py` 3, `tests/integration/test_retrieval_eval_readonly.py` 2, and 5 in
`test_config.py`. Each new behavior test failed on an assertion before its code existed (a
stub first where the import alone would have failed); the two pinning tests were proven by
mutation (a changed prompt and a baseline that read a Phase 3 setting both made them fail).

## Design rules and decisions covered
- **Rule 20** (no other owner's chunks): keyword search stays inside its owner and
  collection (`test_keyword_search.py::test_search_stays_inside_owner_and_collection`); the
  keyword retriever raises `ScopeError` on a chunk outside the scope.
- **Rule 1** (the first search uses the user's question): every retriever is called with
  the golden question itself (`test_retrieval_eval.py::test_retriever_is_asked_for_10_ranks`).
- **Rule 14** (no domain words outside config and the benchmark): none in `app/retrieval`,
  `app/baseline.py` or `app/config.py` (grep for the corpus names, 2026-11-27).
- **D-037** (read-only index, storage provably unchanged): `tests/integration/test_retrieval_eval_readonly.py`;
  every eval run prints the fingerprint result.
- **D-003** (512-token window): the reranker's window is a setting, and each reranker run
  reports chunks over it (0 of 59).
- **D-044** (MRR@5 and the gate) and **D-046** (configurations, base, defaults, baseline
  pins): `test_retrieval_eval.py`, `test_config.py`, `test_baseline_pinned.py`.
- Not covered by Phase 3: rules 2 to 9, 11, 12, 15 to 19, 22 (Phase 4 onward).

## Findings and limits
- **The corpus is small and synthetic:** 59 chunks, so one question is 1.3 points of hit@5
  and a pool of 25 is 42% of the corpus. Its questions share many words with the documents,
  which favors keyword search; tuning and scoring use the same 83 questions (D-040). All
  numbers here are optimistic.
- **The gate cannot see all-facts:** hybrid lowers overview all-facts@5 from 2/5 to 1/5
  while it passes; expansion brings the context back to 3/5.
- **Tokens:** the budget counts BGE tokens with special tokens per block, a slight
  overcount; Gemini will count differently.
- **The reranker** misses this benchmark's paraphrases (P13: "go back" against "next survey"
  scores 0.00012; asked directly it scores 0.193). Confidence was planned from rerank scores;
  see the open item above.

## Check by hand (owner)
- Read D-044 to D-046 in `docs/decisions.md` and the tables above; confirm the defaults.
- Run `--config all` (command above): the table must match the one here, and every config
  must print "storage unchanged".
- Pick 2 questions in `eval/results/phase3_hybrid_expand_budget.jsonl` (for example O03 and
  C06) and check that `context_chunk_ids` holds the chunks you would expect.
- `git diff main -- app/baseline.py`: the only change is `format_document`, which builds the
  same string as before.
- Nothing under `eval/results`, `storage/` or the model cache is staged.

## Checkpoint questions (answers withheld until the owner replies)
1. `hybrid`, `hybrid_expand` and `hybrid_expand_budget` have exactly the same hit@5 and
   MRR@5, yet all-facts in context differs (67, 70, 70). Why can expansion and the budget
   never change hit@5 or MRR@5 here, and what does all-facts in context measure that they
   miss?
2. Reciprocal rank fusion adds 1/(k + rank) from each list instead of adding the raw cosine
   and BM25 scores. Why fuse ranks rather than scores, and what happens to a chunk found by
   only one of the two searches?
3. Keyword-only search scored higher than hybrid on this benchmark (74/75 against 72/75), but
   hybrid became the base. Give one kind of real user question where keyword-only search
   would fail and hybrid would still find the passage, and say why.
