# Phase 8: Hardening

Plan: [../plans/phase-8.md](../plans/phase-8.md), design: [../plans/phase-8-design.md](../plans/phase-8-design.md). Decisions: D-073, D-074, D-075.

## Goal (5 sentences)
After Phase 9, other people will run this app on their own computer with their own free Gemini key, one user per install and no login. Phase 8 makes it safe and predictable for a stranger: a missing key or model, a bad or oversized file and a slow day each give a plain message, and no document stays stuck in "processing". Deleting a document removes its text from search, from stored chat answers and from the app's model cache. Every expensive step has a time limit, including each whole question (3 minutes). Feedback on answers and an on-demand quick check for uploaded documents complete the spec's remaining items (D-073).

## New terms
Deadline, cache scope, feedback signal, quick check (see the glossary).

## Evidence before (2026-12-01, `scripts/evidence_hash.py`, 0 requests)
The benchmark and the Phase 7 results must be unchanged when the phase ends; the same command is run again at the end and the three digests must be equal.

    benchmark_cache_rows  02718dce67bf4fdd6bf763e8745db546af2e0274a67c83ffbdd6b017d22a667d
    benchmark_storage     59c711d09b8af07959ed0126298b409251998f5c77ce6b2dcf3d39c6a29d9148
    phase7_results        259b73bd440e319ac9fa580a0728d6428d24ce73a77f5e9187618519bb98ac4f

## Group 8.1: hardening
(filled in as the tasks are done)

## Group 8.2: feedback
(filled in as the tasks are done)

## Group 8.3: quick check
(filled in as the tasks are done)

## Checkpoint questions
(three questions, answers withheld, at the end of the phase)
