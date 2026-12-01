"""Phase 7 report (D-069), 0 requests: the comparison, the D-040 targets, the held-back
scores, the ablation deltas, confidence calibration and the overview modes, from the files in
eval/results/phase7/ and the stored Phase 2 baseline. Writes eval/results/phase7/scores.json.

  env -u GOOGLE_API_KEY -u GEMINI_API_KEY HF_HUB_OFFLINE=1 uv run python scripts/phase7_report.py

The paraphrase probes (Phase 3 open item, D-047) are their own offline command:
  env -u GOOGLE_API_KEY -u GEMINI_API_KEY HF_HUB_OFFLINE=1 \\
      uv run python scripts/run_retrieval_eval.py --probes
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.phase7 import RESULTS, collect_scores, report_lines  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--agreement",
        type=float,
        default=None,
        help="the owner's hand-check agreement (scripts/phase7_handcheck.py --score)",
    )
    args = p.parse_args(argv)
    scores = collect_scores(RESULTS)
    if not scores:
        print("no results yet")
        return 1
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "scores.json").write_text(json.dumps(scores, indent=2, default=str), "utf-8")
    print("\n".join(report_lines(scores, args.agreement)))
    print(f"\nwritten: {RESULTS / 'scores.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
