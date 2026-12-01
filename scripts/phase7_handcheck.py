"""Phase 7 hand check (D-069, D-040), 0 requests.

# write the blind sheet of 20 selfrag_full answers
env -u GOOGLE_API_KEY -u GEMINI_API_KEY HF_HUB_OFFLINE=1 uv run python scripts/phase7_handcheck.py
# after filling in every `verdict:` line
env -u GOOGLE_API_KEY -u GEMINI_API_KEY HF_HUB_OFFLINE=1 \\
      uv run python scripts/phase7_handcheck.py --score
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings  # noqa: E402
from eval.baseline_run import read_rows  # noqa: E402
from eval.phase7 import (  # noqa: E402
    ANSWERS,
    JUDGED,
    RESULTS,
    agreement,
    handcheck_sample,
    read_filled,
    write_blind,
)
from eval.schema import load_golden  # noqa: E402

SHEET = RESULTS / "handcheck_blind.md"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Phase 7 hand check")
    p.add_argument("--score", action="store_true", help="score the filled sheet")
    args = p.parse_args(argv)
    folder = RESULTS / "selfrag_full"
    answers = read_rows(folder / ANSWERS)
    if not answers:
        print("no selfrag_full answers yet")
        return 1
    if not args.score:
        if SHEET.exists():
            print(f"{SHEET} exists; not overwritten")
            return 1
        ids = handcheck_sample(answers)
        write_blind(SHEET, ids, answers, load_golden(get_settings().golden_path))
        print(f"written: {SHEET} ({len(ids)} answers)")
        return 0
    filled = read_filled(SHEET)
    value = agreement(filled, read_rows(folder / JUDGED))
    print(f"filled verdicts: {len(filled)}; agreement with the judge: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
