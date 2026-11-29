"""Show Gemini requests per model per day against the daily budget (no API call).

uv run python scripts/usage.py                    # today (Pacific time)
uv run python scripts/usage.py --all              # every recorded day
uv run python scripts/usage.py --attempts         # today's attempt log (D-036)
uv run python scripts/usage.py --attempts --all   # every recorded attempt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings  # noqa: E402
from app.llm import UsageStore  # noqa: E402

ERROR_WIDTH = 60  # the full text (up to 300 chars) is in llm_attempts.error


def _cell(value: object) -> str:
    return "-" if value is None else str(value)


def format_attempts(rows: list[dict]) -> str:
    """One line per attempt-log row; blocked calls show as blocked:<circuit|budget>."""
    lines = [
        f"{'time (PT)':23} {'model':22} {'label':15} {'mode':16} {'chars':>6} {'in':>6} "
        f"{'out':>5} {'outcome':16} {'code':>4} {'ms':>6}  error"
    ]
    for r in rows:
        outcome = f"blocked:{r['blocked']}" if r["outcome"] == "blocked" else r["outcome"]
        error = r["error"] or ""
        if len(error) > ERROR_WIDTH:
            error = error[: ERROR_WIDTH - 3] + "..."
        lines.append(
            f"{r['ts_pt'][:23]:23} {r['model'][:22]:22} {r['label'][:15]:15} "
            f"{r['output_mode'][:16]:16} {r['input_chars']:>6} {_cell(r['input_tokens']):>6} "
            f"{_cell(r['output_tokens']):>5} {outcome:16} {_cell(r['status_code']):>4} "
            f"{_cell(r['duration_ms']):>6}  {error}"
        )
    if not rows:
        lines.append("(no attempts recorded)")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--attempts", action="store_true", help="print the attempt log")
    args = parser.parse_args()
    s = get_settings()
    path = s.usage_db_path  # D-066: the counter stays in storage/ when the app data moves
    if not path.exists():
        print("no usage recorded yet")
        return
    store = UsageStore(path)
    if args.attempts:
        rows = store.attempt_rows(None if args.all else store.today())
        print(format_attempts(rows))
        sent = sum(r["sent"] for r in rows)
        print(f"\n{len(rows)} rows, {sent} requests sent ({len(rows) - sent} blocked)")
        return
    rows = store.usage_rows(None if args.all else store.today())
    print(
        f"{'day (PT)':10} {'model':24} {'requests':>8} {'budget':>6} {'in tok':>8} "
        f"{'out tok':>8} {'cache hits':>10}"
    )
    for day, model, req, inp, out, hits in rows:
        limits = s.model_limits.get(model)
        budget = int(limits[2] * s.daily_budget_fraction) if limits else "-"
        print(f"{day:10} {model:24} {req:>8} {budget:>6} {inp:>8} {out:>8} {hits:>10}")
    if not rows:
        print("(no requests today)")
    keyed = store.key_usage_rows(None if args.all else store.today())
    if keyed:  # D-066: keys entered in the app's key panel, by key id (never the key)
        print(f"\nkeys entered in the app\n{'day (PT)':10} {'key id':16} {'model':24} "
              f"{'requests':>8} {'budget':>6}")  # fmt: skip
        for day, kid, model, req, _inp, _out in keyed:
            limits = s.model_limits.get(model)
            budget = int(limits[2] * s.daily_budget_fraction) if limits else "-"
            print(f"{day:10} {kid:16} {model:24} {req:>8} {budget:>6}")


if __name__ == "__main__":
    main()
