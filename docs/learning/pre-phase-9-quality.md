# Before Phase 9: diagnosis of the missed Phase 7 targets (0 requests)

Read-only. Sources: `eval/results/phase7/selfrag_full/{answers,judged}.jsonl`, `eval/golden.jsonl`, the stored summary in `storage/app.sqlite` (opened `-readonly`), `app/prompts.py`. No code changed, no Gemini request sent.

## Judge agreement (0.80, 16 of 20): left as it is
The hand-check verdicts were written by Claude, not by the owner. Raising the number myself would mean rewriting them to fit the judge, which is not evidence. It stays a reported miss; only a hand check by the owner can change it (`eval/results/phase7/handcheck_blind.md`).

## O01 (partial): the stored summary lacks the facts
- Routing and retrieval were right: intent `overview`, the Velmora summary picked at 0.81 (next best 0.52), 6 summary sentences used, answer verified.
- The 6 stored summary sentences (`summary_sentences`, Velmora) cover founding, revenue 48.2 vs 42.3, two plants, product shares, water recycling, Corvel risk. They do **not** say the Halcyon-7 warranty was extended or give the 2026 guidance, and PX-209 appears only as "operates", not "opened".
- Cause: **the summary**, not retrieval or generation. The answer cannot contain what the summary does not.
- Fix would be a better summary of that report (more sentences or a prompt that keeps forward guidance and warranty-type changes). That sends Gemini requests (map-reduce per document), changes stored data, and would be tuned on a question already seen. Not done.

## O05 (incorrect): routed to chat
- `analyze_query` chose `chat` ("a meta-question about the collection's records"). The `analyze-2` prompt says chat covers "which documents it holds ... never their content". The answer was therefore the file list with status, not the topics.
- The golden answer wants the five documents described by subject. Cause: **routing**, a mismatch between the question ("what topics") and the chat rule.
- Fix options: (a) a prompt change (`analyze-3`: "what do the documents cover" is `overview`), needing the 28 grader cases re-run live; (b) offline, no model: when the chat answer lists documents, add each document's first summary sentence. (b) needs no request but changes chat behaviour and the spec's "answer from the database" rule still holds (summaries are in the database).

## Pass overall (73, target 75)
Two more passes are needed. O01 and O05 are two of the ten misses; fixing both would give 75. The judge was stricter than the hand check on A22 and P06 (76 if counted); the pass rule is not changed.

## Proposed next step (needs the owner's yes; nothing sent yet)
1. **O05, offline option (b):** test first, no requests; checked on the 5 stored summaries; effect on the Phase 7 score is only visible after a re-run of O05 (1 `analyze_query` call cached, 1 judge call: at most 2 requests).
2. **O01, summary rebuild:** at most the map-reduce calls for one document (about 8), plus 1 judge call, then the other 4 documents are untouched. Needs a prompt or setting change first.
3. Both are tuned on seen questions; the held-back set (O01, O02, O05) contains O01 and O05 themselves, so these two are no longer a clean test. Say so in the README.
