"""Fail if docs/SPEC.md changed without an approved, recorded update.

The approved SPEC.md hash lives in docs/SPEC.sha256. After you approve a spec change:
record it in docs/decisions.md, then run:  uv run python scripts/check_spec.py --update
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPEC = ROOT / "docs" / "SPEC.md"
HASH_FILE = ROOT / "docs" / "SPEC.sha256"
REQUIRED_SECTIONS = [
    "<inputs>",
    "<spec>",
    "<product>",
    "<architecture>",
    "<ingestion>",
    "<retrieval_and_answers>",
    "<coding_style>",
    "<design_rules>",
    "<testing_and_evaluation>",
    "<stack>",
    "<working_agreement>",
    "<limits>",
]


def digest() -> str:
    return hashlib.sha256(SPEC.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--update", action="store_true", help="record the current hash")
    args = parser.parse_args()
    text = SPEC.read_text("utf-8")
    missing = [s for s in REQUIRED_SECTIONS if s not in text]
    if missing:
        print(f"FAIL: SPEC.md is missing sections: {missing}")
        return 1
    if args.update:
        HASH_FILE.write_text(digest() + "\n")
        print(f"recorded {digest()}")
        return 0
    expected = HASH_FILE.read_text().strip()
    if digest() != expected:
        print("FAIL: SPEC.md differs from the approved version (docs/SPEC.sha256).")
        return 1
    print(f"OK: SPEC.md matches the approved version ({expected[:12]}...)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
