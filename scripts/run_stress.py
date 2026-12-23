"""The stress test (D-083): see eval/stress/run.py.

  # 0 requests: builds the test folder and checks what search finds for every question
  env -u GOOGLE_API_KEY -u GEMINI_API_KEY HF_HUB_OFFLINE=1 \\
      uv run python scripts/run_stress.py retrieval
  # live, after the owner's yes; run it again to continue where it stopped
  HF_HUB_OFFLINE=1 uv run --env-file .env python scripts/run_stress.py answers --max-requests N
  # 0 requests: the scores of the saved answers
  uv run python scripts/run_stress.py score
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import PROJECT_ROOT  # noqa: E402
from eval.stress import run as stress  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Stress test (D-083)")
    p.add_argument("stage", choices=("retrieval", "answers", "score"))
    p.add_argument("--max-requests", type=int)
    p.add_argument(
        "--reserve", type=int, help="requests kept free per question (default: its worst case)"
    )
    p.add_argument("--run", default="run1", help="name of the answers file")
    p.add_argument("--ids", nargs="*", help="only these questions")
    args = p.parse_args(argv)
    questions = stress.load_questions()
    out = stress.FOLDER / f"answers_{args.run}.jsonl"
    if args.stage == "score":
        print("\n".join(stress.score(stress.read_rows(out), questions)))
        return 0
    if args.ids:
        questions = [q for q in questions if q["id"] in args.ids]
    if args.stage == "answers" and not args.max_requests:
        print("REFUSED: a live run needs --max-requests")
        return 2
    settings = stress.stress_settings()
    env = stress.prepare(settings, PROJECT_ROOT / "storage")
    if args.stage == "retrieval":
        rows = stress.check_retrieval(env, questions, settings)
        for key in ("missing_found", "missing_context"):
            bad = [r for r in rows if r[key]]
            print(f"{key}: {len(rows) - len(bad)} of {len(rows)} questions have all their text")
            for r in bad:
                print(f"  {r['id']} {r['category']}: {r['question']} -> {r[key]} | {r['files']}")
        print("0 Gemini requests sent")
        return 0
    llm = env["services"].llm
    report = stress.run_answers(
        env, questions, out, max_requests=args.max_requests,
        sent=lambda: llm.requests_sent, reserve=args.reserve or stress.worst_case(settings),
        wait=lambda: time.sleep(settings.circuit_cooldown_seconds + 1),
    )  # fmt: skip
    print(f"answered {report.answered}, requests {llm.requests_sent}, stopped: {report.stopped}")
    print("\n".join(report.failed))
    return 0 if report.stopped != "provider errors" else 1


if __name__ == "__main__":
    raise SystemExit(main())
