# Pre-Phase-7 review (2026-11-29, branch `pre-phase-7-review`, D-068)

## Why
Phase 7 spends about 580 Gemini requests measuring the system. Before that, the owner asked
for a review of the whole pipeline:
- bugs and logic errors;
- anything fundamental that is broken;
- answer leaks that would make the scores look better than they are.

Plan: [docs/plans/pre-phase-7-review.md](../plans/pre-phase-7-review.md). The review sent
**0 Gemini requests**.

## (a) What was checked and built
**Leak audit.** New guard tests in `tests/security/test_eval_isolation.py`:
- `app/` never imports `eval/`;
- only `app/config.py` names the golden or held-back files;
- none of the 18 held-back questions (D-048) appears, as text or as an ID, in the prompts, the
  12 grader-case files or the probe files;
- no demo run used a held-back question.

**Trust tests.** In `tests/unit/graph/test_graph.py` and `tests/unit/test_llm.py`:
- across 7 scripted situations, 3 call limits (5, 8, 20) and both lookup and comparison
  questions, "verified" appears only after IsSUP said fully supported and IsUSE said useful;
  every other run ends as partial or not-found through the fallback;
- a failed condense still needs both checks;
- the cache never serves an answer when the retrieved passages differ.

**Fresh review of the whole pipeline.** One reviewer (opus, read-only) covered ingestion →
retrieval → graph → memory → API → UI. Result: **0 Critical, 2 Important, 7 Minor.** It found
no defect in:
- the "verified" guarantee;
- the call limits;
- loop ends;
- owner separation;
- key handling.

**Fixes, each with a test that failed first:**
| Finding | Effect on you | Fix | Test |
|---|---|---|---|
| 1 (Important) | Overview answers showed no Sources in the app | the chat lookup resolves summary sentences (`sum:` ids), this owner's only (`app/retrieval/live.py`) | `test_the_chat_lookup_resolves_summary_sentences` |
| 2 (Important) | Neighbor expansion and the context budget (D-046) never ran in the app; D-051 placed them in the graph | `make_context_builder` (`app/retrieval/context.py`), applied in `is_relevant` and wired in `app/wiring.py`; generation, IsSUP and revision see the same context | `test_context_builder.py` (5), `test_the_context_builder_shapes_what_the_generator_sees`, `test_the_app_graph_gets_expansion_and_the_budget` |
| 3 (re-graded to Important) | A delete during a question stored a verified answer with no Sources | the citation comes from the pass's own record and reads back as "document deleted" | `test_a_chunk_deleted_during_the_question_keeps_its_citation` |

**Small app items:**
- readable report lines instead of raw JSON;
- the upload box clears after an upload;
- "1 chunk" and "1 statement" in the trace;
- the sidebar request count is read after the question;
- a 15-second timeout on the key check (`google.genai` `HttpOptions`, verified in 3.6.1);
- `run_app.sh` prints one stop message.

## (b) Why this design
- Guard tests turn today's clean audit into checks that fail if a leak ever appears.
- Expansion sits right after relevance grading, "where the generator needs it" (D-051).
  Neighbors are context and are not graded. IsSUP still checks every quote that is cited.
- The closed runners keep their old behaviour (`context=None`), so their stored results
  stay reproducible.

## (c) How to run
    HF_HUB_OFFLINE=1 uv run pytest -q tests/security/test_eval_isolation.py
    HF_HUB_OFFLINE=1 uv run pytest -q tests/unit/test_context_builder.py tests/integration/test_wiring.py
    scripts/run_app.sh

## (d) Tests and lint (2026-11-29)
- `HF_HUB_OFFLINE=1 uv run pytest -q` -> 1235 passed, 2 deselected (1210 before the review)
- ruff check: all passed; ruff format: 187 files formatted; `check_spec.py` OK

## (e) Rules covered
- 3: verified only after IsSUP and IsUSE.
- 11 and 18: citations on overview answers.
- 13: call limits.
- 14: no benchmark data in `app/`.
- 20: owner filters on summary lookups and on neighbors.
- 21: citations after a delete.
- SPEC.md:59: context budget with the strongest chunks first and last.

## (f) Decisions for Phase 7 (inputs this review settles)
- The held-back set is intact. Phase 7 can report it separately as an unseen-question score.
- **The cache:** Phase 7 runs with a fresh cache file or with `SELFRAG_LLM_CACHE_ENABLED=0`.
  The Phase 7 plan decides which, with the owner.
- **Expansion:** the Phase 7 Self-RAG arm must use the same context builder as the app
  (`app_context_builder`). Answers from Phases 4 to 6 were made without it, so Phase 7 is its
  first live measurement.

## Left for later (Minor, not fixed)
- Documents that are processing or failed can still be retrieved (`load_chunks` has no status
  filter).
- Citation locators follow the file-name extension, not the validated kind.
- The LLM cache keeps model outputs about a deleted document (rule 21; Phase 8 decision).
- An error outside a job's try block leaves a document "processing" until restart.
- PDF validation runs in the API process with no timeout (Phase 8 hardening).
- Kept by ruling: a pass IsUSE rejected can later be shown as a partial answer. Its statements
  are verified, and this is D-060's best-pass behaviour.
- From Phase 6: stored old trace text still says "1 statements"; the other deferred UI items
  are in [phase-6.md](phase-6.md).

## Manual check (owner, 0 requests)
`scripts/run_app.sh`:
- a report shows as plain lines;
- the upload box empties after an upload;
- Ctrl-C prints one stop message.

## Checkpoint questions (answers withheld)
1. Why does a test that passes the first time prove nothing until you have seen it fail, and
   how did this review show each guard test can fail?
2. Expansion adds neighbors that IsREL never graded. Why can an answer still not cite
   unsupported text?
3. Why does the review leave the old evaluation runners without expansion, and what must the
   Phase 7 plan do about it?
