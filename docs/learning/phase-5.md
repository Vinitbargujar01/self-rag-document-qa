# Phase 5 report: memory (chat history and follow-up condensing)

Branch `phase-5-memory`. Plan: [docs/plans/phase-5.md](../plans/phase-5.md). Decision: D-064.
Built offline, test first (superpowers:test-driven-development and
verification-before-completion). No Gemini request was sent while building (155 of 450 on
2026-11-28, before and after). The live check has not run yet.

## Goal (five sentences)
Phase 5 lets the app remember a conversation and answer follow-ups. A collection can hold
several conversations, stored in SQLite with each turn's text, citations and trace. When a
question comes with earlier turns, one extra flash-lite call rewrites it into a standalone
question that says what "it", "he" or "that part" means. Search, grading and generation use
that standalone question, while the user's own words are stored and shown unchanged. Only
verified or partial answers enter the history (the whole stored answer: verified statements
plus the unchecked "not cover" line), so no unsupported statement can shape a later question.

## (a) What was built
- **Chat store** (`app/storage/chats.py`; tables `conversations`, `messages` in
  `app/storage/db.py`): create, list and read conversations; add a turn, or both turns of an
  exchange in one transaction; read turns in order. Every query filters by owner; another
  owner's conversation or collection, or an unknown one, is refused. A citation to a deleted
  document reads back with `deleted=True` and an empty quote (the stored row is unchanged).
- **History window** (`history_window`): the last 3 exchanges; an assistant turn only when it
  was verified or partial; each turn cut to 1000 characters at a word boundary (one long word
  is hard-cut, never emptied). Settings `chat_history_turns`, `chat_turn_max_chars`,
  `condense_max_chars`, each above 0.
- **Standalone question** (`app/graph/state.py`): global field `standalone_question` and
  `asked(state)`; every node after analyze reads the question through it (12 reads switched).
- **Condense step** (`app/graph/nodes.py`, prompt `condense-1`, role `condense`): inside
  `analyze_query`, only with history. History turns escaped, one line each; codes and numbers
  of the user's question that the rewrite dropped are appended (never from history); a result
  over 500 characters is traced "failed" and the user's question is used.
  `GraphDeps.condense_on_error`: "raise" (default, every runner) or "continue" (chat service).
- **Chat service** (`app/chat.py`): `start` and `ask`; `doc_ids` outside the conversation's
  collection are refused before any call; citations rebuilt from the verified statements by
  chunk id; both turns stored together.
- **Live-check runner** (`eval/memory_demo.py`, `scripts/demo_memory.py`): 25 condense cases
  (`tests/graders/condense.jsonl`, written and flagged by Claude Code), a gate, F01 to F04
  with their golden histories, a 3-turn conversation (M01 to M03) whose history comes from our
  own answers in a throwaway chat database, and typed-vs-standalone hit@5 (0 requests).
- **Closed Phase 4 runners** (`eval/analyze_demo.py`, `isrel_demo.py`, `generate_demo.py`,
  `check_demo.py`) no longer pass the golden history: Phase 4 ignored it (D-051, D-055), and
  passing it now would add the condense call to closed stages.

## (b) Why this design
- A separate condense call (owner) keeps `analyze-2` and every proven prompt unchanged: with
  no history every prompt is byte-for-byte what it was, so Phase 4 results and the LLM cache
  still hold (a test checks each node).
- `question` and `standalone_question` stay separate (rule 1): the user's words are stored and
  shown; the rewrite is a working copy that can be wrong, and the trace shows both.
- Only verified or partial answers enter the history (rules 3, 9): a statement IsSUP rejected
  never reaches the condense prompt (tested, mutation-checked).
- "raise" in every runner keeps D-043: an outage stops the run. "continue" helps the chat
  service only with errors that do not open the breaker (after a 503 the next call is
  refused too).
- Several conversations per collection (owner), so Phase 6 can offer "new chat" without a
  migration.

## (c) How to run
- Offline tests: `HF_HUB_OFFLINE=1 uv run pytest -q`
- Dry run, 0 requests:
  `env -u GOOGLE_API_KEY -u GEMINI_API_KEY HF_HUB_OFFLINE=1 uv run python scripts/demo_memory.py --dry-run`
  prints minimum known calls 30, reservation (worst case) 165, cap 120, and exits 0.
- Live, only after the owner's yes, from the macOS Terminal (at most 120 flash-lite requests,
  expected about 66 to 74):
  `HF_HUB_OFFLINE=1 SELFRAG_MAX_LLM_RETRIES=0 SELFRAG_CIRCUIT_COOLDOWN_SECONDS=60 uv run --env-file .env python scripts/demo_memory.py --max-flash 120`

## (d) Test and lint output (2026-11-28, offline, final run of Task 7)
```
1090 passed, 2 deselected in 104.82s (0:01:44)
All checks passed!
164 files already formatted
OK: SPEC.md matches the approved version (b7ded423d5e7...)
```
Phase 5 added 88 tests (1002 before). Every new rule test was seen failing first (RED) and
the key ones were mutation-checked: the code was broken on purpose, the test failed, and the
file was restored byte-for-byte (`cmp`).

## (e) Design rules covered
Rule tracker rows updated in `docs/decisions.md`: 1 (question vs standalone, scan), 3 (no
rejected statement in the history), 9 (global field, history window), 19 (history escaped,
injection cases), 20 (chats and `doc_ids` across owners and collections), 21 (chats kept,
citation marked deleted; the stored quote stays, Phase 8), 22 (25 condense cases; live
accuracy pending).

## (f) Check by hand (owner)
1. The 5 flagged condense labels in `tests/graders/condense.jsonl`: CD05, CD10, CD18, CD21,
   CD25 (each `note` starts with "flag:" and says why).
2. The 4 closed Phase 4 runners that no longer pass the golden history (see (a)).
3. Then yes or no to the live run (at most 120 requests), which you run in Terminal.

Known limits:
- A standalone question is model output and reaches later prompts as the question text (as
  the user's own words did before); it is escaped in condense and the graders treat it as
  data, but it can carry history words into a later search.
- The "not cover" line of a stored answer is model text IsSUP never checks (D-064).
- The conversation cannot resume after a failure (its history is in a throwaway database):
  a partly done conversation is refused, never resumed (tested).
- The condense cases and flags were written by Claude Code, not hand-labelled (D-064).

## (g) Checkpoint questions (answers withheld until the owner replies)
1. A follow-up "And what about E-52?" is rewritten by the model as "What does error E52 on
   the pump mean?". What does the code do next, and why does it never add codes found only in
   the earlier turns?
2. Why does the app keep both `question` and `standalone_question` instead of replacing the
   user's question with the rewrite, and which nodes read which one?
3. In the chat service a condense call fails with HTTP 503 and `condense_on_error` is
   "continue". What happens to the question, and why is that the right behaviour here?

## Results (live run)
**Condense cases, 2026-11-28 07:58 to 08:00 PT** (owner ran it in Terminal): 25 flash-lite
requests, 0 failures (day 180 of 450); storage and the report summary unchanged.

| | correct | leaks | gate (>= 23/25, no leak) |
|---|---|---|---|
| measured | 24/25 (miss CD23) | CD23 | failed: demo not run |
| after the owner's label fix (0 requests) | 25/25 | none | passes |

By kind (measured): pronoun 6/6, ellipsis 4/4, topic switch 4/4, already standalone 3/3,
greeting 2/2, code 3/4, injection 2/2. All 5 flagged cases right (e.g. CD05: "Does the
cancellation fee of one night's rate for cancelling within 48 hours apply to group bookings
too?"; CD18 stayed "Thanks, that helps!").

CD23: "Does the 6:45 group ride start earlier?" became "Does the 6:45 group ride start
earlier than the Saturday ride at 7:30?". "Earlier" points back to the history, so 7:30 is
a valid referent; the label wrongly banned it. The owner decided after the result to fix the
label and re-score the saved rows (as D-060 did for RW04); both numbers are kept
(`phase5_condense_cases.measured.jsonl`). The condense prompt was not changed.

**Demo, 2026-11-28 08:36 to 08:38 PT** (owner ran it in Terminal, `--max-flash 95`): 36
flash-lite requests, 0 failures (Phase 5 total 61 of 120; day 216 of 450); the cases sent 0
(already done); storage and the report summary unchanged.

| id | typed question -> standalone question | answer | expected |
|---|---|---|---|
| F01 | "And what should I do about it?" -> "And what should I do about error E-47?" | check that the supply valve is fully open | ✅ |
| F02 | "How often should that part normally be replaced?" -> "How often should the membrane normally be replaced?" | every 24 months, or earlier if E-52 appears | ✅ (Phase 4: "not covered") |
| F03 | "How many employees did he thank in his letter?" -> "...did Idris Calloway thank..." | 312 employees | ✅ |
| F04 | "And the lowest?" -> "Which sampling site had the lowest nitrate level?" | Site S1, 0.9 mg/L | ✅ |
| M01 | (no history) | Idris Calloway is the CEO | ✅ |
| M02 | "How many employees did he thank in his letter?" -> "...did Idris Calloway thank..." | 312 employees | ✅ |
| M03 | "Since when has he been in that role?" -> "...Idris Calloway been in the role of Chief Executive Officer of Velmora Dynamics?" | since 2021 | ✅ |

- All 7 verified; confidence medium for 6, high for F02 (from the chunks cited, D-058).
- LLM calls: 6 per follow-up (condense + 5), 5 without history (D-040 median <= 6); no rewrite
  or revision. M02's standalone question equalled F03's, so its last 5 calls came from the
  cache: the conversation sent 12, not 17.
- M02 and M03 resolved "he" and "that role" from M01's own stored, verified answer.
- hit@5 on F01 to F04, same retriever, 0 requests: standalone 4/4, typed 3/4. (The baseline's
  4/7 covered F01 to F07 with the Phase 2 retriever: not directly comparable.)
F05, F06 and F07 are held back (D-048) and are not run in Phase 5.

## Owner approval
**Phase 5 approved 2026-11-28** (owner, direct yes; D-065) and merged into `main` with `--no-ff`.
The 3 checkpoint questions were answered by Claude Code at the owner's request, not by the owner
(as in D-057 and D-059); the answers are in the chat of 2026-11-28.
