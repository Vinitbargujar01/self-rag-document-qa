# Progress

## Phase 0 – Setup — done, merged to main (2026-11-25)
**Done:**
- uv project (Python 3.11.18, uv.lock) with ruff and pytest; .gitignore and .env.example.
- `app/config.py`, with per-role models and per-model rate limits.
- `app/textnorm.py`, the rule-17 matcher.
- Verbatim SPEC.md with a hash check.
- Decisions log with the rule tracker; CLAUDE.md; glossary.
- Synthetic corpus: 4 documents, 63 facts. Golden set: 52 questions.

**Checkpoints:** 3 of 3 correct.

**Decisions:** D-001 to D-025 (docs/decisions.md). Revised after the owner's review:
- D-003: chunk limit of 400 tokens, hard maximum 480.
- D-004: cache on by default.
- D-012: all roles use gemini-3.5-flash-lite; models with 20 requests/day are blocked.

New: D-019 (citation locators), D-020 (newer information vs conflict), D-021 (rate limiting), D-022 (judge, pending), D-023 (IsREL experiment), D-024 (rubrics), D-025 (request budget).

**Owner to verify before Phase 2 (benchmark spot-check):**

| # | Q | Where to look | Confirm |
|---|---|---|---|
| 1 | U01 revenue 2022 | report p.2 | only 2025 and 2024 are given |
| 2 | U02 CFO | all files, mainly report p.1 | no CFO named |
| 3 | U03 Halcyon-7 price | report p.4, manual | no price |
| 4 | U04 fish species | field notes | no wildlife |
| 5 | U05 Tessel cost | report p.4 | launch date only |
| 6 | U06 watts | manual §Installation | 230 V only |
| 7 | U07 S3 temperature | notes §Day 1, §Sampling sites | 14.2 °C is the surface reading, not S3 |
| 8 | A18/C01 warranty | manual §Warranty and Service; report p.4 | 3 years vs 5 years for units sold after 1 July 2025 |
| 9 | A19/C04 PX-114 capacity | report p.3 (dated "As of 30 June 2025" from Phase 1); log last line | 220,000 (mid-2025) vs 240,000 (2025-12-15) |
| 10 | F07 E-60 safety | manual §Troubleshooting | "do not drink the water until the unit is repaired" |

## Phase 1 – Ingestion (branch `phase-1-ingestion`) — in progress
See the plan in docs/learning/phase-1.md once finished. Request estimate: ≤ 40 flash-lite requests.
