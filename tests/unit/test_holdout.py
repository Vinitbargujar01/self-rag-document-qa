"""Phase 4 step 0d (D-048): 18 held-back golden questions and the 12-question demo sample."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from app.config import Settings
from eval.schema import GoldenQuestion, load_golden

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = load_golden(Settings().golden_path)
BY_ID = {q.id: q for q in GOLDEN}


def types_of(ids: list[str]) -> Counter:
    return Counter(BY_ID[i].type for i in ids)


def flat(by_type: dict[str, list[str]]) -> list[str]:
    return [i for ids in by_type.values() for i in ids]


def test_split_holds_back_3_per_type_and_picks_2_per_type_for_the_demo() -> None:
    from eval.holdout import split

    s = split(GOLDEN)
    six = {"answerable", "unanswerable", "trap", "overview", "comparison", "follow_up"}
    assert set(s["holdout"]) == set(s["demo"]) == six
    for t in six:
        assert len(s["holdout"][t]) == 3 and len(s["demo"][t]) == 2, t
        assert {BY_ID[i].type for i in s["holdout"][t] + s["demo"][t]} == {t}


def test_split_is_disjoint_and_leaves_the_planned_phase4_counts() -> None:
    from eval.holdout import split

    s = split(GOLDEN)
    held, demo = flat(s["holdout"]), flat(s["demo"])
    assert len(set(held)) == 18 and len(set(demo)) == 12 and not set(held) & set(demo)
    remaining = types_of([q.id for q in GOLDEN if q.id not in held])
    assert remaining == Counter(
        answerable=46, unanswerable=5, trap=4, comparison=4, follow_up=4, overview=2
    )


def test_split_depends_only_on_the_seed() -> None:
    from eval.holdout import SEED, split

    assert split(GOLDEN) == split(GOLDEN, seed=SEED) == split(list(GOLDEN))
    assert split(GOLDEN, seed=SEED + 1) != split(GOLDEN)


def test_the_holdout_file_is_the_seeded_split() -> None:
    from eval.holdout import HOLDOUT_PATH, SEED, split

    assert HOLDOUT_PATH == ROOT / "eval" / "holdout.json"
    stored = json.loads(HOLDOUT_PATH.read_text("utf-8"))
    assert stored == {"seed": SEED, **split(GOLDEN)}


def q(qid: str, text: str) -> GoldenQuestion:
    return GoldenQuestion(id=qid, type="answerable", question=text, expected_answer="x",
                          fact_ids=[], should_refuse=True)  # fmt: skip


def test_leaks_finds_a_held_back_id_or_question_text() -> None:
    from eval.holdout import leaks

    held = [q("A07", "How many valves does the pump have?")]
    texts = {
        "ok.jsonl": '{"id": "A070", "question": "something else"}',  # A070 is not A07
        "id.jsonl": '{"source": "A07"}',
        "text.py": 'EXAMPLE = "how many valves does the pump have?"',  # case-insensitive
    }
    assert leaks(texts, held) == [("id.jsonl", "A07", "id"), ("text.py", "A07", "question")]


def test_no_grader_case_prompt_or_demo_script_uses_a_held_back_question() -> None:
    from eval.holdout import HOLDOUT_PATH, leaks

    stored = json.loads(HOLDOUT_PATH.read_text("utf-8"))
    held = [BY_ID[i] for i in flat(stored["holdout"])]
    files = [
        *sorted((ROOT / "tests" / "graders").rglob("*.jsonl")),
        ROOT / "app" / "prompts.py",
        *sorted((ROOT / "scripts").glob("demo*.py")),
    ]
    texts = {str(p.relative_to(ROOT)): p.read_text("utf-8") for p in files}
    assert "app/prompts.py" in texts
    assert leaks(texts, held) == []
    assert not set(flat(stored["demo"])) & {x.id for x in held}
