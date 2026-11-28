"""IsSUP premise fix live check (D-063), tested offline: 10 premise cases and the 25 old
IsSUP cases on issup-2, then T04 and T07 through the full graph with generate-2 + issup-2.
scripts/demo_issup_fix.py only wires the real objects.

Adoption rule, fixed before any result: generate-2 and issup-2 become the defaults together
only if the premise cases score at least 9 of 10 with no trap accepted, the old cases score
at least 24 of 25 with no lenient mistake other than the known SUP16, and T04 and T07 both end
as verified answers with T07 naming the real chief executive; otherwise both stay at 1.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path

from eval.check_demo import run_issup_cases

ROOT = Path(__file__).resolve().parent.parent
PREMISE_CASES = ROOT / "tests" / "graders" / "is_sup_premise.jsonl"
PREMISE_FILE = "issupfix_premise_cases.jsonl"
OLD_FILE = "issupfix_old_cases.jsonl"
DEMO_FILE = "issupfix_demo.jsonl"
DEMO_IDS = ("T04", "T07")
KNOWN_LENIENT = {"SUP16"}  # issup-1's one lenient miss (D-059)
REAL_CEO = "Idris Calloway"
STAGE_MAX_FLASH = 75  # 10 premise + 25 old + demo 2 x 20 (D-063)

run_issup_cases_v2 = partial(run_issup_cases, prompt=2)


def check_cap(max_flash: int | None) -> None:
    if max_flash is None or not 0 <= max_flash <= STAGE_MAX_FLASH:
        raise ValueError(
            f"flash-lite cap must be between 0 and {STAGE_MAX_FLASH} (got {max_flash})"
        )


def lenient_ids(rows: list[dict]) -> list[str]:
    """Cases where a statement labelled unsupported was accepted."""
    return [r["id"] for r in rows
            if set(r["expected_unsupported"]) - set(r["predicted_unsupported"])]  # fmt: skip


def traps_accepted(rows: list[dict]) -> list[str]:
    """Premise traps (labelled not fully supported) that the check let through."""
    return [r["id"] for r in rows if r["expected_issup"] != "fully_supported"
            and r["id"] in lenient_ids(rows)]  # fmt: skip


def adopt_issup_v2(
    *, premise_correct: int, premise_n: int, traps_accepted: list[str], old_correct: int,
    old_n: int, old_lenient: list[str], t04_verified: bool, t07_verified: bool,
    t07_names_ceo: bool,
) -> bool:  # fmt: skip
    """D-063, fixed before any result."""
    return (
        premise_n == 10
        and premise_correct >= 9
        and not traps_accepted
        and old_n == 25
        and old_correct >= 24
        and set(old_lenient) <= KNOWN_LENIENT
        and t04_verified
        and t07_verified
        and t07_names_ceo
    )
