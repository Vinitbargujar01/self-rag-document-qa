"""Pre-Phase-7 review (leak audit A1 to A3): the evaluation's answers cannot reach the app.

- app/ never imports eval/ and never names the golden or held-back files (only config.py
  holds the path, for the scripts).
- The 18 held-back questions (D-048) appear in no prompt, grader case or probe file.
- The demo runs that tuned prompts used no held-back question.
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

from eval import analyze_demo, followup_demo, issup_fix_demo, memory_demo
from eval.schema import load_golden

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "app"
HOLDOUT = ROOT / "eval" / "holdout.json"
GOLDEN = ROOT / "eval" / "golden.jsonl"
PREFIX = 60  # characters of each held-back question searched for

TUNING_FILES = [
    ROOT / "app" / "prompts.py",
    *sorted((ROOT / "tests" / "graders").glob("*.jsonl")),
    ROOT / "eval" / "overview_probes.jsonl",
    ROOT / "eval" / "paraphrase_probes.jsonl",
]


def held_back_ids(path: Path = HOLDOUT) -> set[str]:
    stored = json.loads(path.read_text("utf-8"))
    return {qid for ids in stored["holdout"].values() for qid in ids}


def eval_imports(root: Path) -> dict[str, set[str]]:
    """{file: {imported eval modules}} for every .py file under root."""
    hits: dict[str, set[str]] = {}
    for path in sorted(root.rglob("*.py")):
        names = set()
        for node in ast.walk(ast.parse(path.read_text("utf-8"))):
            if isinstance(node, ast.Import):
                names |= {a.name for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names.add(node.module)
        if found := {n for n in names if n == "eval" or n.startswith("eval.")}:
            hits[path.relative_to(root).as_posix()] = found
    return hits


def scan_texts(paths: list[Path], needles: dict[str, str]) -> dict[str, set[str]]:
    """{file: {needle labels}} where needle text (lowercased) or the label as a whole word
    occurs in the file."""
    hits: dict[str, set[str]] = {}
    for path in paths:
        text = path.read_text("utf-8").lower()
        found = {
            label
            for label, needle in needles.items()
            if needle.lower() in text or re.search(rf"\b{re.escape(label.lower())}\b", text)
        }
        if found:
            hits[path.name] = found
    return hits


def held_back_needles() -> dict[str, str]:
    ids = held_back_ids()
    return {q.id: q.question[:PREFIX] for q in load_golden(GOLDEN) if q.id in ids}


def test_app_never_imports_eval() -> None:
    assert eval_imports(APP) == {}


def test_only_config_names_the_golden_and_holdout_files() -> None:
    names = ("golden_path", "golden.jsonl", "holdout")
    hits = {
        p.relative_to(APP).as_posix()
        for p in APP.rglob("*.py")
        if p.name != "config.py" or p.parent != APP
        if any(n in p.read_text("utf-8") for n in names)
    }
    assert hits == set()


def test_held_back_questions_appear_in_no_prompt_or_grader_case() -> None:
    needles = held_back_needles()
    assert len(needles) == 18
    assert scan_texts(TUNING_FILES, needles) == {}


def test_demo_question_lists_skip_the_held_back_set() -> None:
    held = held_back_ids()
    demo = {q.id for q in analyze_demo.demo_questions(load_golden(GOLDEN))}
    assert len(demo) == 12
    for ids in (memory_demo.FOLLOWUP_IDS, followup_demo.DEMO_IDS, issup_fix_demo.DEMO_IDS, demo):
        assert held.isdisjoint(ids), sorted(held & set(ids))


def test_the_scans_catch_planted_leaks(tmp_path) -> None:
    (tmp_path / "graph").mkdir()
    (tmp_path / "graph" / "x.py").write_text("from eval.schema import load_golden\n", "utf-8")
    (tmp_path / "y.py").write_text("import eval\n", "utf-8")
    assert eval_imports(tmp_path) == {"graph/x.py": {"eval.schema"}, "y.py": {"eval"}}

    label, needle = next(iter(held_back_needles().items()))
    prompt = tmp_path / "prompts.py"
    prompt.write_text(f'EXAMPLE = "{needle.upper()} ..."\n', "utf-8")
    cases = tmp_path / "cases.jsonl"
    cases.write_text(f'{{"id": "{label}"}}\n', "utf-8")
    assert scan_texts([prompt, cases], {label: needle}) == {
        "prompts.py": {label},
        "cases.jsonl": {label},
    }
