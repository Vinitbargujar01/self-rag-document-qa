# Progress

Read [SPEC.md](SPEC.md) and this file at the start of every session. Decisions: [decisions.md](decisions.md). Phase reports: [learning/](learning/).
Evidence for each claim is in parentheses. Audit run on 2026-11-25 (PT).

## RESUME HERE
- **Stress test (2026-12-22 and 23, branch `ui-chat-layout`, D-083), MERGED into `main` (`89d0e71`, 2026-12-25):** all 100 questions answered live (339 + 331 requests); **94 of 100 right on the latest result of each**, none of the other six states something false. `generate-3` adopted; `isrel-3` checked live (38 requests) and **not** adopted, because ST055 and ST056 still fail. Committed (`ed440c8`). Docker build and check passed. Benchmark on `generate-3`: **75 of 83** (was 73), but P06 marked a wrong "the passages do not mention" as verified: fixed test first and checked live (D-084). 1691 passed, 2 deselected; ruff, format and spec clean. `transformers` updated and merged (D-085, owner "Approved", 2026-12-25), pushed by the owner (`c018999`). GitHub Actions tests added and merged, Dependabot alerts on (D-086). **Next:** the owner pushes `main`, then the first run on GitHub is checked. Open owner decisions: a multilingual embedding model, collection delete.
- **Production review (2026-12-22, branch `ui-chat-layout`, D-082), built and committed on the branch (owner, 2026-12-22: "yes" to the two commits), merged 2026-12-25 (`89d0e71`):** own review plus an independent code review; every confirmed bug fixed test first (47 new tests). **1640 passed, 2 deselected; ruff and format clean; spec OK.** Live check by the owner in the UI (6 requests, all answered): one question verified with its source, one summary (4 sentences with sources); its log showed one more bug (the log line of every upload), fixed. A quick check then used 6 more requests and stopped at a Google 503; pressing its button twice had lost the result, fixed (the button is replaced by a note while it runs). The five benchmark files give identical parts before and after. Not checked: the combining step of a long summary live, and a Docker build (Docker was not running). **Next:** the Docker build, then the owner approves the merge; open owner decisions are listed in D-082.
- **UI chat-first layout (2026-12-22, branch `ui-chat-layout`, D-081), merged 2026-12-25 (`89d0e71`):** question box pinned to the bottom, Chat / Documents switch, quotes and trace in closed sections with plain names, shorter sidebar, starter questions, indigo icons; new README screenshot (synthetic data only). 0 Gemini requests; no live question was asked in the new layout (tests use a fake client). **Next:** the owner tries it, then approves the commit and the merge.
- **Phase 9 (delivery: Docker, README, publishing; 2026-12-05, branch `phase-9-delivery`, D-080), built, reviewed and checked; APPROVED by the owner (2026-12-05, "I approve Phase 9") and MERGED into `main` (`3baafae`, `--no-ff`, after "yes, merge"); PUBLISHED by the owner (2026-12-05: public, MIT, only `main` pushed, `46e8d97`; verified with `gh repo view` and `git ls-remote`; the owner checked that the README, the Mermaid diagram and the screenshot render on https://github.com/Vinitbargujar01/self-rag-document-qa):** group 9.1 (Docker) approved by the owner ("I approve group 9.1"); group 9.2 (README, screenshot, MIT license, hygiene tests, fresh-clone check) built, one fresh review done (1 Critical, 3 Important, 4 minors fixed test first). Offline suite **1579 passed, 2 deselected**; ruff, format and spec clean; **39 Gemini requests** in the whole phase, all run by the owner in Docker: **7** in live check 8b (maximum 84) and **32** in a test on a new 6-page PDF (maximum 244): 8b gave a Verified answer with 11 cited statements and found a missing "create a collection" step in the README quick start (fixed); the new-PDF test gave two right answers with real quotes and a correct refusal, with 4 transient Google 503s (3 recovered by the app's retry) and one question cut off without a retry, unexplained (see the report). README now has a Known-limits line about 503s. Report with the 3 checkpoint questions: [learning/phase-9.md](learning/phase-9.md); plan: [plans/phase-9.md](plans/phase-9.md). **Next:** nothing planned: Phase 9 is the last phase of the plan (the checkpoint answers were written by Claude Code at the owner's request on 2026-12-05, not by the owner; they are in the report).
- **Pre-Phase-9 review (2026-12-04, branch `pre-phase-9-review`, D-079), approved by the owner (2026-12-04, "I approve the review") and merged to `main` (`d113d7f`, `--no-ff`):** whole-codebase review, 14 findings: 11 bugs fixed test first, 2 by design (D-066, key panel note added), 1 recorded gap (empty conversation after a refused first question); the manual check (real API, no key) found a 12th: the key panel blamed Google for a too-short key, fixed (`KeyTooShort`). Fresh review of the fixes: no Critical, its Important and Minor items fixed. **1520 passed, 2 deselected; ruff and format clean; spec OK; 0 Gemini requests.** Checkpoint answers written by Claude Code at the owner's request. Report: [learning/pre-phase-9-review.md](learning/pre-phase-9-review.md). **Next:** Phase 9 (Docker, README, publishing the repo), planned when the owner says "plan Phase 9".
- **Before Phase 9, final (2026-12-04, branch `pre-phase-9-quality`, D-078):** diagnosis of O01 (the stored summary lacks warranty and guidance) and O05 (routed to chat) in [learning/pre-phase-9-quality.md](learning/pre-phase-9-quality.md); RAGAS, LangSmith, the O01/O05 fixes and judge agreement stay recorded gaps, with reasons in D-078. 0 requests. **Next:** Phase 9, planned when the owner says "plan Phase 9".
- **Pre-Phase-9 tidy (2026-12-04, branch `pre-phase-9-tidy`, 0 Gemini requests):** checked `main` offline: **1497 passed, 2 deselected; ruff and format clean; spec OK**. Read-only check of `storage/app.sqlite`: **all 5 documents are ready with summary `done`**, so the Velmora report summary (pending in Phase 1) is resolved; the Phase 1 notes below that call it pending are history. The 7 Minor findings that older lines call "recorded" were fixed in the Phase 8 follow-up round 2; the only open items before Phase 9 are `CappedGraph` (by design), RAGAS (recorded gap, D-073/D-077), LangSmith off (D-074) and the 3 missed D-040 targets (D-072, D-074).
- **Before Phase 9 (2026-12-02, branch `phase-8-cleanup`, D-077), built, approved by the owner (2026-12-02, "I approve the cleanup") and merged to `main` (`b5fd58a`, `--no-ff`):** the server log keeps no file name (access-log filter); a question and a quick check never run together (409 both ways); RAGAS confirmed a recorded gap; 17 merged local branches deleted; 0 requests. **Next:** Phase 9 (Docker, README, and publishing the repository) is planned only when the owner asks ("plan Phase 9").
- **Phase 8 follow-up (2026-12-01, branch `phase-8-followup`, D-076), built, approved by the owner (2026-12-02, "I approve the follow-up") and merged to `main` (`fd245a4`, `--no-ff`):** Tasks 0 to 7 committed (`30cfe5b`..`b2e2941`) plus the final review fix; one fresh review done (Review Focus 1 to 5 held; 1 Important fixed test first); on the owner's request the 6 Minor findings of that review and 5 of the 7 earlier open ones were fixed too (round 2, see the report); 0 Gemini requests; full suite 1491 passed; evidence digests equal. The question limit is now about two minutes past its deadline at worst (was about 11 minutes); the quick check runs with 0 retries (61 requests in the app too); all 19 Minor findings are fixed or closed by design (7 of them in round 2, see [learning/phase-8-followup.md](learning/phase-8-followup.md)); only `CappedGraph` (a second guard, by design) and RAGAS (a recorded gap) stay open. **Next:** Phase 9 (Docker, README), planned only when the owner asks ("plan Phase 9"). Phase 8 itself is merged (`02cecf9`).
- **Phase 8 (hardening) approved by the owner 2026-12-01 ("I approve Phase 8") and merged into `main` with `--no-ff` (branch `phase-8-hardening`, D-073 to D-075):** groups 8.1 and 8.2 approved by the owner 2026-12-01; group 8.3 (quick check) built and checked live (16 requests, 3 of 3 answered). Tasks 0 to 13 done: **1445 tests, ruff clean, evidence digests unchanged, 16 Gemini requests in the whole phase**; two fresh reviews (no Critical; Important findings fixed or recorded). Report with the Phase 8 summary and 3 checkpoint questions (answers withheld): [learning/phase-8.md](learning/phase-8.md). Checkpoint answers were written by Claude Code at the owner's request. **Next:** plan Phase 9 (Docker and the README) only when the owner asks. Open for the owner: bound model retries by the question deadline (the 180 s limit is soft)? run the quick check with retries 0? (see the report).
- **Phase 8 scope (2026-12-01, D-073):** feedback is built in Phase 8; a minimal generated-test-questions check is built last (cut rule: becomes a recorded gap if Phase 8 runs long); RAGAS stays a recorded gap. Decided (D-074, delegated to Claude's recommendation): LangSmith stays off (tracing = the local trace plus the cost log); the Phase 7 quality items wait until after delivery. Phase 8 backlog: collection delete deletes its chats (test, D-064); stored chat quotes and the LLM cache after a document delete (rule 21); PDF validation timeout; documents processing or failed are still retrievable; an error outside a job's try block leaves a document "processing"; limits, timeouts, retries, tracing and cost log audit. UI check done 2026-12-01 (screenshots): no stray card shadows; the trace table's last columns need a sideways scroll (cosmetic).
- **Phase 7 (evaluation): all live runs done, report written, **approved by the owner 2026-12-01** (branch `phase-7-evaluation`, D-069, D-071, D-072):** 898 of the 2,000 hard stop. `selfrag_full` 73/83 (naive 69, `selfrag_vector` 70), hit@5 1.00, MRR 0.91, held-back 13/18, ablations within noise on 30 questions. **13 of 16 D-040 targets met; missed: pass overall 73 vs 75, overview 0.60 vs 0.70, judge agreement 0.80 vs 0.85** (the hand-check verdicts were written by Claude at the owner's request, not by the owner; reported as it is, D-072). Judge-3 (D-071, committed `98b311b` and `fe81bd0`) lowered `selfrag_full`'s trap pass from 6/7 to 5/7. Report and 3 checkpoint questions (answers withheld): [learning/phase-7.md](learning/phase-7.md). Checkpoint answers were written by Claude Code at the owner's request. **Next:** merge `--no-ff` into `main` (owner said yes 2026-12-01), then plan Phase 8 only when the owner asks. Open items are in the report's section (g).
- **UI Clean Pro (2026-11-30, branch `ui-clean-pro`, D-070):** restyled Streamlit UI (static stylesheet, key status badge, compact stat cards, gradient title with a solid fallback); fresh review "ready with fixes", 2 fixed; merged into `main` as `9a43efb`. Card shadows checked 2026-12-01 from screenshots: no stray shadows. The page fetches the document list 3 times per refresh (left as is).
- **Pre-Phase-7 review (2026-11-29, branch `pre-phase-7-review`, D-068):** leak audit clean (guard tests), trust tests, fresh whole-pipeline review: 2 important + 1 re-graded fixed test first (overview citations, **expansion + budget now in the app's graph**, citations after a mid-question delete), small app items done; 1235 tests, 0 requests. Report [learning/pre-phase-7-review.md](learning/pre-phase-7-review.md). Merged into `main` (`8e9af3d`); then Phase 7 was planned (fresh cache or cache off; Self-RAG arm with `app_context_builder`).
- **Phase 6 (2026-11-29, branch `phase-6-api-ui`, D-066, D-067):** built and checked. 6.1 (API, switchable key, streaming) `2c8918e` + `40513c7`; 6.2 (Streamlit UI, `scripts/run_app.sh`) `d725e3c`. Live checks: 7 + 11 requests, all answers verified; a key switch mid-conversation works, each key counted on its own, no key on disk. Report and checkpoint questions in [learning/phase-6.md](learning/phase-6.md). **Phase 6 approved 2026-11-29 and merged into main (`--no-ff`).** Next: Phase 7 (evaluation), plan only when the owner asks; small UI items listed in the report. App data in `/appdata/` (seeded, ignored).
- **Open item for the Phase 4 plan and Phase 7 (2026-11-27):** hybrid retrieval can bury a passage that only vector search finds, on paraphrased questions (in the top 5: vector 10/12, hybrid 7/12 on 12 hand-written probes). Details, table and limits: "Open items" in [learning/phase-3.md](learning/phase-3.md). No code or default changed.
- **Phase 3 (retrieval) is merged into `main`** (merge commit `727b097`, `--no-ff`,
  2026-11-27; branch commit `2b44f98`; docs follow-up merged as `fcf8bce`). 0 Gemini
  requests. Results table: [learning/phase-3.md](learning/phase-3.md); decisions D-044 to
  D-046. Defaults: **hybrid + neighbor expansion + 3000-token budget, no reranker** (hit@5
  72/75, MRR@5 0.8811, all-facts in context 70/75; baseline 68/75, 0.8087, 64/75). The
  reranker was tried and rejected (model in `~/.cache/huggingface`, commit `2cfc18c9`). The
  Phase 2 baseline pins its own settings and its prompt hash. Open item for Phase 4:
  confidence needs a signal other than rerank scores.
- **Next: Phase 4 (Self-RAG graph)**, branch `phase-4-graph` (created 2026-11-27 from
  `fcf8bce`). Step 0 done (0a, 0b, 0c, 0d); committed `a618b5c`.
- **Stage 4.1 (2026-11-27): done.** Offline code committed as `d14d01b` (state,
  analyze_query, chat from the database, compiled graph, routing; D-051 owner-approved; prompt
  `analyze-2`; 28 grader cases in `tests/graders/analyze_query.jsonl`). **Live run 2026-11-27
  06:28 to 06:31 PT:** 40/40 flash-lite requests ok, 0 failures, 0 cache hits (`usage.py
  --attempts`); grader cases 28/28 correct, document questions labelled chat 0; demo 12/12
  intents correct, LLM calls per question median 1, max 1. Results in
  `eval/results/phase4_1_cases.jsonl` and `phase4_1_demo.jsonl` (ignored). Never re-run it.
  The D-049 group report for {4.1 to 4.3} comes after 4.3.
- **Stage 4.2 (2026-11-27): offline code committed `b3bb8ba`; live run partly done (D-053).**
  Flash-lite 18/18 ok: batched IsREL 24/25, recall 7/8, 0 false positives (miss IR07; 22/22
  without IR04, IR07, IR12); demo LLM calls median 2, max 2, zero relevant on U04, U06, T07,
  fact chunk kept 9 of 10. Batched results are final, never re-run. Gemma per-chunk stopped
  at `failures_in_a_row` after 4 requests (IR02 ok; IR01, IR03, IR04 503); judge test not
  started. Option A: judge-1 removed from 4.2; D-022 uses judge-2 only; Gemma stage maximum
  45 (4 sent, 34 left: 24 per-chunk + 10 judge-2). Dry run: flash-lite 0, Gemma 34 to send.
  **Resume run 2026-11-27 11:03 PT (D-054):** 3 Gemma requests (IR01 ok; IR03, IR04 503),
  stopped at `failures_in_a_row`; judge-2 not started; Gemma in 4.2: 7 of 45. **4.2 closed by
  D-054:** batched flash-lite stays the IsREL default (D-052 rule); the D-022 judge test moves
  to Phase 7; 4.3 to 4.7 get two grouped live runs ({4.3, 4.4}, {4.5 to 4.7}); every Phase 4
  node uses flash-lite; 4.9 (web) dropped.
- **Stage 4.3 (2026-11-28): done.** Offline code `d4ede0e` (D-055 live runs follow the D-049
  groups; D-056 design: generate_from_context, prompt `generate-1`, answer rendered in code,
  new per-pass field `not_covered`). **Live run 2026-11-27 11:46 PT:** 9 of 9 flash-lite ok,
  24 cached; source validity 28/28, 0 unknown tags; LLM calls median 3, max 3; no call on
  U04, U06, T07. Never re-run it (`eval/results/phase4_3_demo.jsonl`).
- **Group {4.1 to 4.3} approved 2026-11-28** (D-057; report [learning/phase-4.md](learning/phase-4.md);
  checkpoints answered by Claude Code at the owner's request).
- **Group {4.4, 4.5, 4.6} (2026-11-28): offline code done, not committed** (plan approved,
  `docs/plans/phase-4-group-2.md`, D-058; executed with superpowers:executing-plans). is_sup
  (code check + strict call), revise_answer, is_use + confidence, full graph with the cap and
  call limit, injection test, 25 IsSUP + 25 IsUSE cases (8 flagged). 880 tests pass, ruff
  clean, spec OK. Dry run: cases 25 + 25, demo exact 8 + worst 40 = at most 98 of 104.
  **Owner reviewed the 8 flagged cases 2026-11-28: all labels agreed** (SUP01, SUP03, SUP09,
  SUP10, SUP19, USE07, USE13, USE14; D-057). One group commit (not three: shared files). One
  fresh code review (superpowers:requesting-code-review, owner exception) before the commit:
  verdict "with fixes"; 1 critical + 3 important fixed test first, 7 minor deferred (ledger).
  Committed `8e7ee2a`. **Live run 2026-11-27 12:49 to 12:53 PT:** 60 flash-lite, 0 failures;
  IsSUP cases 24/25 (SUP16 lenient), IsUSE 25/25, gate passed; demo fully 8, no support 4,
  revised 0, useful 8/8, LLM calls median 5, max 5. Never re-run it. Report: group 2 in
  [learning/phase-4.md](learning/phase-4.md). **Group {4.4 to 4.6} approved 2026-11-28** (D-059;
  checkpoints answered by Claude Code at the owner's request). **Next:** plan group {4.7, 4.8}
  when the owner asks (open: confidence after the cap, T07, F02-style answers, report summary).
  Open for 4.7: T07 got 0 of 5 relevant, including both chunks that disprove its premise.
  Open: `doc_ids` filter in retrieve by 4.8; `build_retriever` to `app/retrieval/` before Phase 6.
- **Group {4.7, 4.8} (2026-11-28): offline code done, not committed** (plan approved in plan
  mode, `docs/plans/phase-4-group-3.md`, D-060; executed with superpowers:executing-plans by
  owner exception). rewrite_question + fallback + 4.7 routing, IsREL v2 (`isrel-batch-2`,
  premise rule, setting `isrel_prompt=2`), doc_ids filter in every retriever, overview path
  (summaries picked by local BGE; thresholds 0.57 / 0.06 tuned offline on 12 probes, 12/12),
  comparison path (`split_comparison`, prompt `split-1`), T04 de-dup, best-pass rule.
  976 tests pass, ruff clean, spec OK. **Dry run (0 requests):** IsREL 7 + split 20 + rewrite
  10 + demo capped 100 = at most 137 (analyze cached 12). Plus the report summary retry: 1.
  Committed `c5c4e33` (SP07 also accepts "Day 1"/"Day 2", D-060). **Report summary retried
  2026-11-28 00:4x PT: done, 1 request** (day 1 of 450). Dry run after it: at most 137.
  **Live cases 00:48-00:52 PT (owner ran it):** 37 requests, 0 failures; IsREL v2 24/25, FP 0,
  premise 3/3; splitter 20/20; rewrite 7/10 measured -> 8/10 after the RW04 scorer fix (owner
  decision, D-060); gate passes. **Demo 15:13 PT:** 11 of 12 ran (F02 503, skipped, D-043), 40
  requests; verified 8, not found 3 (U04, U06 correct; T07 half fixed: IsREL kept the chunks, the
  generator wrote an uncited statement). Report: group 3 + Phase 4 summary in
  [learning/phase-4.md](learning/phase-4.md). **Phase 4 approved 2026-11-28 (D-061)** and merged into `main`
  (`--no-ff`). **Next: Phase 5 (memory: chat history and follow-up condensing)**, planned when
  the owner asks. Open items: T07 premise correction in generation; revision loop live;
  overview thresholds (Phase 7); `build_retriever` to `app/retrieval/` before Phase 6.
- **Phase 4 follow-up (2026-11-28, branch `phase-4-followup`, D-062): offline done, not
  committed.** generate-2 (premise correction), revision-loop and fresh rewrite cases, 20
  overview probes (19/20 at 0.57 / 0.06), `build_retriever` moved to `app/retrieval/build.py`,
  request count corrected (78 = 1 + 37 + 40), one fresh code review (3 important fixed).
  993 tests pass. Committed `baeea34`. **Live check 03:17-03:20 PT (owner ran it in
  Terminal):** 38 requests, 0 failures (day 116 of 450). Revision loop live 3/3; fresh rewrite
  9/10; generate-2 premise 5/6, regular 2/2, but T04 not verified -> **not adopted,
  `generate_prompt` back to 1**. Cause: IsSUP rejects correction statements that name the false
  value (open item: an IsSUP fix with its own cases). Merged into main (`3216dd3`).
- **IsSUP premise fix (2026-11-28, branch `phase-4-issup-fix`, D-063): offline done, not
  committed.** `issup-2`, 10 premise cases, runner `scripts/demo_issup_fix.py` (dry run 73,
  cap 75). **Live 03:51-03:55 PT:** 39 requests (day 155 of 450); premise 9/10 but trap
  SUPP09 accepted; old 24/25; T04 and T07 verified -> **not adopted** (both settings stay 1).
  Open item: stricter IsSUP rule + fresh traps. **Next: Phase 5** (owner's choice).
- **Phase 5 (2026-11-28, branch `phase-5-memory`, D-064): offline build done, not committed.** Plan `docs/plans/phase-5.md` (owner-approved with changes). Chat store, history window, `standalone_question` + `asked(state)`, condense step (`condense-1`), chat service, live-check runner; 25 condense cases (flagged CD05, CD10, CD18, CD21, CD25). Owner decisions: separate condense call; several conversations; collection delete deletes its chats (when built); demo runs F01-F04 only (F05-F07 stay held back). Dry run 0 requests: minimum 30, reservation 165, cap 120. Report: [learning/phase-5.md](learning/phase-5.md). **Next:** owner reviews the flagged labels and the staged list; then yes or no to the live run (at most 120, owner runs it in Terminal). **Update 2026-11-28:** committed `dc40f7c`; live condense cases 07:58-08:00 PT, 25 requests (day 180): measured 24/25, CD23 leak, gate failed; owner fixed CD23's label after the result, re-scored 0 requests: 25/25, gate passes (both kept, D-064). **Demo 08:36-08:38 PT (owner ran it):** 36 requests, 0 failures (Phase 5 total 61 of 120; day 216): F01-F04 and M01-M03 all verified with the expected answers; hit@5 standalone 4/4 vs typed 3/4. **Phase 5 approved 2026-11-28 (D-065)** and merged into `main` (`--no-ff`); checkpoints answered by Claude Code at the owner's request. **Next: Phase 6 (API and UI)**, planned when the owner asks. Open items: stricter IsSUP rule (D-063); overview thresholds (Phase 7); F05-F07 held back (Phase 7); collection delete deletes its chats (D-064); stored chat text after a document delete (Phase 8).
- **Open item (2026-11-28, D-064):** whichever phase builds collection delete must add its test: the collection's conversations and messages are removed in the same transaction, and the foreign keys stay satisfied.
- *Phase 2 notes below.* Phase 2 was merged into `main` (`a4b3761`) before Phase 3 started.
- **Phase 2 status (2026-11-26 PT, end of day):** all 83 golden questions answered and judged;
  scored offline with `scripts/run_baseline.py --stage score` (self-judged pass 69/83, hit@5
  0.91, MRR 0.81, refusal accuracy 0.88, citation validity 1.00; table in
  [learning/phase-2.md](learning/phase-2.md)). About 173 Phase 2 requests (budget 220).
  Commits: `d994552` (D-041), `2d1e6f8` (D-043 skip a 503, D-042 fewer stop points); the
  scoring stage is not committed yet. 498 tests pass.
- **2026-11-27:** owner hand-check done (15 verdicts): agreement 13/15 on verdict, 12/15 on
  pass/fail (disagreements T02, T05, O04). Phase report (a) to (g), proposed targets and
  the code review are in [learning/phase-2.md](learning/phase-2.md); uncommitted, with a
  docs/decisions.md fix to D-042/D-043.
- **2026-11-27: metric targets approved** (D-040, with the owner's changes; table in
  [learning/phase-2.md](learning/phase-2.md)).
- **Remaining for Phase 2:** (1) owner answers the 3 checkpoint questions; (2) commit the
  docs, after the staged list is shown; (3) owner approves Phase 2; merge `--no-ff` into
  main. No more Gemini requests are planned for Phase 2.
- Live baseline commands: `HF_HUB_OFFLINE=1 SELFRAG_MAX_LLM_RETRIES=0
  SELFRAG_CIRCUIT_COOLDOWN_SECONDS=60 uv run --env-file .env python scripts/run_baseline.py
  --stage <generate|judge> --max-requests N` (D-043); a dry run first (D-042).
- *Older notes below (from 2026-11-26 morning) are kept as history; where they say "no live
  results" or "477 tests", the lines above are current.*
- **Phase 1 is merged into `main`** (merge commit `27b7413`, `--no-ff`, 2026-11-26; `main` was `8b92a78`). Branch commits: `e97747d` (WIP), `42a80b7` (permissions, CLAUDE.md), `bf95463` (complete except the report summary) (`git log --graph`). Not pushed.
- State: all 5 documents ready (searchable). Summaries: 4 done, **report pending** (`sqlite documents`).
- 2026-11-26, live (all retries 0; evidence: `usage.py --attempts`, `eval/results/diagnose_summary.json`):
  - 14:02 local, diagnostic, 4 requests: control OK; report map json_schema 503; report map function_calling OK (not stored); handbook reduce function_calling 503.
  - 16:29 local (02:59 PT), `retry_summaries.py`, 2 requests: **handbook reduce json_schema OK** (1,845 chars, 530/384 tokens, 4,794 ms; summary done, 8 sentences); **report map json_schema 503** (3,342 chars, 2,102 ms).
  - 16:34 local (03:04 PT), live smoke test, 2 requests: **2 passed** (`pytest -m live tests/live -x`).
- Report error (sqlite `summary_error`): `RateLimitedError: gemini-3.5-flash-lite: HTTP 503 UNAVAILABLE: This model is currently experiencing high demand. Spikes in demand are usually temporary. Please try again later. (gave up after 1 attempts; pausing calls for 300 s)`
- Evidence: the two calls show opposite mode patterns (handbook: function_calling 503, json_schema OK; report: json_schema 503 twice, function_calling OK once), 3 samples each. That fits random overload but proves nothing about mode or request; UNVERIFIED.
- Requests: 35 on 2026-11-25, 8 on 2026-11-26, **43 in Phase 1** vs the estimate of 40 (`usage.py --all`). Failed attempts recorded: 3 of the 8 on 2026-11-26; 2026-11-25 has no per-attempt record (35 requests, 6 recorded successes in `llm_cache`).
- Owner decisions 2026-11-26: no more live retries today; the report summary stays pending (acceptable until stage 4.8) and **must not be retried by any run until the owner says so**.
- **Data change (ignored `/storage`, not in git), 2026-11-26:** `documents.summary_next_at` for `velmora_annual_report_2025.pdf` moved by a local sqlite UPDATE from 1795694361.2 (2026-11-26 17:29:21 local) to 1795766460 (2026-11-27 13:31 local = 00:01 PT). Before that time no run retries it automatically. **After it, an `ingest_demo.py` run would retry it**, and `retry_summaries.py` ignores the schedule at any time, so don't run either until the owner says so.
- **Phase 2 (baseline) in progress on branch `phase-2-baseline`** (created 2026-11-26 with owner approval; no commit yet). Plan approved in chat; decisions D-037 to D-039 recorded (D-038's pass rule approved 2026-11-26 with the change: traps need verdict correct and premise_rejected). **Offline code written; 477 tests pass** (`HF_HUB_OFFLINE=1 uv run pytest -q`, 2 live deselected). Phase 2 Gemini requests: **0** (today's 8 are all Phase 1; `usage.py`). See "Phase 2" below.
  - Offline retrieval run done 2026-11-26 18:30 local (0 requests; 75 questions scored; `eval/results/baseline_retrieval.jsonl`; storage fingerprint and the report's `summary_*` unchanged).
  - Staged dry run done 2026-11-26 18:37 local (A01, U01, T01, TB01, F01): already answered 0, cached 0, to send 5; nothing written; no new `llm_attempts` rows.
- **API key environment (2026-11-26):** a `GOOGLE_API_KEY` was found in the VS Code terminal environment (`env | grep -c GOOGLE_API_KEY` = 1). The two offline runs above sent nothing (requests stayed 8, `llm_attempts` stayed 4). All project commands now run from the macOS Terminal app; the key is loaded only through `uv run --env-file .env` for live commands.
- Next: the staged live run, after the owner's go-ahead: at most 5 generate requests, then at most 5 judge requests.

## Phase 0 – Setup — done, on main (2026-11-25)
- Built the scaffold, config, spec with its hash check, decisions D-001 to D-025, the corpus and the golden set. Checkpoints: 3 of 3 correct (reported by user).

## Phase 1 – Ingestion (2026-11-25 to 2026-11-26) — done, merged into main (`27b7413`), except the report summary (pending)
- Checkpoints: 3 of 3 correct (2026-11-26; answers in [learning/phase-1.md](learning/phase-1.md)).
### B. State (audit 2026-11-25)
- **Git:** 48 staged, 9 changed again after staging, 2 untracked (`git status --porcelain`).
  - Untracked: `scripts/retry_summaries.py`, `tests/integration/test_summary_status.py`.
  - Changed after staging: `app/config.py`, `app/ingestion/service.py`, `app/llm.py`, `app/storage/db.py`, `docs/PROGRESS.md`, `docs/decisions.md`, `docs/learning/phase-1.md`, `scripts/ingest_demo.py`, `tests/unit/test_llm.py`.
  - **The staged snapshot is out of date: re-stage everything before committing.**
- **Ignore rules:** `.env`, `.vscode`, `/storage`, `.venv`, `.pytest_cache`, `.ruff_cache` and `__pycache__` are ignored; `app/storage` (the code) is not; no forbidden path is staged (`git check-ignore -v`, `git diff --cached`).
- **Corpus:** 5 files match `MANIFEST.sha256` and the hashes stored at ingest, so re-ingesting creates no duplicates (`shasum -c`, sqlite `documents.sha256`). Against Phase 0, only report p.3 text changed (the dated PX-114 edit, D-020). The manual's text is identical; only its bytes differ, because a rebuilt DOCX gets new zip timestamps (`git diff --stat ef7e1e2`, text comparison).
- **Data:** collection `benchmark`, owner `local` (sqlite `collections`).

  | document | status | summary | attempts | chunks |
  |---|---|---|---|---|
  | halcyon7_user_manual.docx | ready | done | 0 | 5 |
  | lake_orvane_field_notes.md | ready | done | 0 | 6 |
  | northbridge_transit_handbook.pdf | ready | pending | 1 | 41 |
  | px114_maintenance_log.txt | ready | done | 0 | 1 |
  | velmora_annual_report_2025.pdf | ready | pending | 0 | 6 |

  Both pending summaries retry next at 2026-11-26 13:31 local = 00:01 PT (sqlite `documents`).
- **Numbers:** Gemini requests 2026-11-25: 35 of 450, 9 cache hits; Phase 1 estimate was ≤ 40 (`scripts/usage.py --all`). 6 cached responses (sqlite `llm_cache`). 353 passed, 2 live deselected (`HF_HUB_OFFLINE=1 pytest -q`). ruff clean, 63 files formatted (`ruff check`, `ruff format --check`). Spec hash OK (`check_spec.py`). 71 golden questions, 84 facts (`grep -c`, facts.json). `eval/results` holds only the tracked `.gitkeep`; results are ignored (`ls`, `git check-ignore`). `app/api`, `app/graph`, `app/retrieval` and `app/ui` hold only `__init__.py` (`ls`).

### C. Done (details: [learning/phase-1.md](learning/phase-1.md); its test and request counts are a snapshot from before the follow-ups; UNVERIFIED in this audit)
- `ingestion/validate.py`: checks file type by content, plus size, page, zip-bomb, encryption and executable checks.
- `ingestion/parse.py`: PDF/DOCX/MD/TXT → blocks with page, section or line locators; tables; empty pages; subprocess timeout.
- `ingestion/chunk.py`: ~400 BGE tokens (max 480), 12% overlap, prefix, stable ids, never crosses a page or section.
- `ingestion/embed.py`: local BGE-small plus a deterministic fake. `ingestion/summarize.py`: map-reduce with checked locators.
- `ingestion/service.py`: collections, upload + dedup, checkpointed jobs, recovery, summary pending/retry, list, report, delete.
- `llm.py`: RPM/TPM limiter, daily budget, cache, backoff, circuit breaker, Google's error text. `prompts.py`: summary prompts.
- `storage/db.py`, `vectors.py`, `files.py`: SQLite + FTS5 with migrations, Chroma, random file names.
- Scripts: `fetch_models`, `ingest_demo`, `retry_summaries`, `usage`, `build_corpus` + `build_handbook`, `benchmark_sheet`.
- Decisions (one line each; full text in decisions.md):
  - D-019 citation locator per format · D-020 newer info vs conflict · D-021 rate limiting · D-022 judge model (pending the 4.2 test)
  - D-023 IsREL experiment plan · D-024 rubrics (C06) · D-025 request budget per phase · D-026 circuit breaker, 3 retries
  - D-027 flash-lite ignores temperature · D-028 storage layout · D-029 chunks never cross a page or section · D-030 summary locators
  - D-031 job steps and resume · D-032 upload validation rules · D-033 parse subprocess with timeout
  - D-034 failed summary → document ready, summary pending, automatic retry in budget · D-035 keep Google's error text

### D. Open problems and hypotheses (updated 2026-11-26)
1. The report summary is pending after a 503; the handbook summary is done (2026-11-26 02:59 PT, json_schema) (sqlite `documents`). Its next automatic retry is deferred to 2026-11-27 13:31 local (see RESUME HERE).
2. Why the two calls failed: the evidence fits random overload. Per call, the output modes show opposite patterns (handbook: function_calling 503, json_schema OK; report: json_schema 503 twice, function_calling OK once), with 3 samples each, and every recorded failure is `HTTP 503 UNAVAILABLE` "high demand" (`usage.py --attempts`, `diagnose_summary.py` results). A mode or request effect is not ruled out: UNVERIFIED.
3. ~~Live smoke test~~ passed 2026-11-26 03:04 PT, 2 of 2 (`pytest -m live tests/live -x`).
4. Requests: 43 recorded in Phase 1 (35 on 2026-11-25, 8 on 2026-11-26) vs the estimate of 40. 2026-11-25 has no per-attempt record; from 2026-11-26 on, every attempt is in `llm_attempts` (D-036).

### E. Owner decisions (reported by user)
- A document whose summary fails stays ready and searchable, with the summary pending (implemented as D-034).
- 2026-11-25: no more retries that day; a 2–4 request diagnostic the next day.
- 2026-11-26: a pending summary is acceptable until stage 4.8. The smoke test rule ("only after both summaries succeed") was relaxed once the handbook succeeded. No more live retries on 2026-11-26; the report summary is retried only when the owner says so.

### F. Benchmark
- Checked against copies of the real files by the user's Claude chat assistant, not by the user: 71 questions, 84 facts, no errors found; the user relayed the result.
- Known coverage gaps: report p.5 and other unused facts (the list is coming from the user).
- Never open corpus files in an editor: the VS Code text editor rewrote the handbook PDF once (the restore from `storage/files` was an earlier session; UNVERIFIED here, but all corpus hashes now match: `shasum -c`).

### G. Next, in order
1. ~~Diagnostic~~ done 2026-11-26 14:02 local (4 requests).
2. ~~Checkpoint commits~~ `e97747d`, `42a80b7`, `bf95463` on `phase-1-ingestion`.
3. ~~Summary retry~~ done 16:29 local (2 requests): handbook done, report pending (503).
4. ~~Live smoke test~~ done 16:34 local (2 requests): 2 passed.
5. ~~Phase 1 approved~~ by the owner 2026-11-26; checkpoints 3 of 3 correct.
6. ~~Merged~~ into `main` with `--no-ff`: merge commit `27b7413` (not pushed).
7. Plan Phase 2 (baseline) in plan mode, with a request estimate (≤ 220, D-025).
8. The report summary: retry only when the owner says so (by stage 4.8 at the latest).

### H. Traps and rules
- There are two folders named storage: `app/storage/` is code (tracked); `/storage/` at the root is runtime data (ignored).
- Show the staged files before every commit. Never stage `.env`, `.vscode`, `.venv`, `/storage`, `.pytest_cache` or `.ruff_cache`.
- One phase at a time; stop for approval at the end of each phase. Estimate the cost before any paid or large job.
- Live commands need `--env-file .env`. Never read or print `.env`. Offline tests: `HF_HUB_OFFLINE=1 uv run pytest -q`.
- `retry_summaries.py` ignores the retry schedule; any `ingest_demo` run also retries due summaries.

## Phase 2 – Baseline (from 2026-11-26) — in progress, branch `phase-2-baseline`
- **Done:** plan approved; owner answers recorded as D-037 to D-039; settings `baseline_top_k` = 5 and `baseline_max_failures_per_day` = 10 approved and in `app/config.py`; glossary terms; `learning/phase-2.md` skeleton; tests written; **offline code written** (`app/retrieval/naive.py`, `app/baseline.py`, prompts, settings, `eval/metrics.py`, `eval/judge.py`, `eval/baseline_run.py`, `scripts/run_baseline.py`); **477 tests pass** (`HF_HUB_OFFLINE=1 uv run pytest -q`, 2 live deselected).
- **Not done:** every live run; **no live results yet**; metric targets (D-040).
- **Index facts (read-only, 2026-11-26):** collection `benchmark`, owner `local`; 59 chunks in SQLite, 59 vectors (384 dimensions) in Chroma; `storage/chroma` is 548 KB, all of `storage` 1.2 MB. A hash of `storage` (except `llm.sqlite*`) was identical before and after these reads.
- **Requests:** 0 in Phase 2. Plan: 166 of 220 (D-039).
- **Must not happen:** `ingest_demo.py`, `retry_summaries.py`, or anything that touches the pending report summary (see RESUME HERE).
