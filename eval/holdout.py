"""Phase 4 step 0d (D-048): the held-back questions and the demo sample.

3 questions per type are held back from all Phase 4 prompt tuning (18); the demo sample is 2
per type (12) from the rest. Both come from one seeded draw over the golden ids in file order,
types in schema order, so `python -m eval.holdout` rewrites eval/holdout.json identically.
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Sequence
from pathlib import Path
from typing import get_args

from eval.schema import GoldenQuestion, QuestionType, load_golden

SEED = 20261127  # fixed before the draw (D-048)
HOLDOUT_PER_TYPE = 3
DEMO_PER_TYPE = 2
HOLDOUT_PATH = Path(__file__).resolve().parent / "holdout.json"


def split(questions: Sequence[GoldenQuestion], seed: int = SEED) -> dict:
    """{"holdout": {type: [ids]}, "demo": {type: [ids]}}, ids in golden file order."""
    rnd = random.Random(seed)
    order = {q.id: n for n, q in enumerate(questions)}
    holdout: dict[str, list[str]] = {}
    demo: dict[str, list[str]] = {}
    for t in get_args(QuestionType):
        ids = [q.id for q in questions if q.type == t]
        held = rnd.sample(ids, HOLDOUT_PER_TYPE)
        picked = rnd.sample([i for i in ids if i not in held], DEMO_PER_TYPE)
        holdout[t] = sorted(held, key=order.get)
        demo[t] = sorted(picked, key=order.get)
    return {"holdout": holdout, "demo": demo}


def leaks(texts: dict[str, str], held: Sequence[GoldenQuestion]) -> list[tuple[str, str, str]]:
    """(source, question id, "id" | "question") for every held-back id (as a whole word) or
    question text (any case) found in a text."""
    found = []
    for source, text in texts.items():
        lower = text.lower()
        for q in held:
            if re.search(rf"\b{re.escape(q.id)}\b", text):
                found.append((source, q.id, "id"))
            if q.question.lower() in lower:
                found.append((source, q.id, "question"))
    return found


def main() -> None:
    from app.config import get_settings

    stored = {"seed": SEED, **split(load_golden(get_settings().golden_path))}
    HOLDOUT_PATH.write_text(json.dumps(stored, indent=2) + "\n", "utf-8")
    print(f"wrote {HOLDOUT_PATH}")


if __name__ == "__main__":
    main()
