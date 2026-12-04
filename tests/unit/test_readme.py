"""Phase 9 Task 6 (D-080): the README keeps its promises to the two readers (someone judging the
work, someone running it). Static checks over README.md and the files it points to: no network,
no Docker, no model. A number in the README must also appear in the report it is copied from."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
README = (ROOT / "README.md").read_text()
REPO_URL = "https://github.com/Vinitbargujar01/self-rag-document-qa"

SECTIONS = [  # in this order: the judging reader first, the trying reader second
    "What it does",
    "Quick start with Docker",
    "Your Gemini key and your privacy",
    "How it works",
    "Results",
    "Known limits",
    "Run without Docker",
    "Tests",
    "Project layout",
    "How it was built",
    "License",
]

# (text the README states, file it is copied from). Checked in both places.
FACTS = [
    ("69/83", "docs/learning/phase-7.md"),  # naive RAG
    ("70/83", "docs/learning/phase-7.md"),  # Self-RAG, vector only
    ("73/83", "docs/learning/phase-7.md"),  # Self-RAG, full
    ("75/83", "docs/learning/phase-7.md"),  # the target that was missed
    ("13 of 16", "docs/learning/phase-7.md"),
    ("0.91", "docs/learning/phase-7.md"),  # MRR, hit rate table
    ("0.60", "docs/learning/phase-7.md"),  # overview pass
    ("0.70", "docs/learning/phase-7.md"),  # overview target
    ("0.80", "docs/learning/phase-7.md"),  # judge agreement
    ("0.85", "docs/learning/phase-7.md"),  # its target
    ("13/18", "docs/learning/phase-7.md"),  # held-back questions
    ("16.8 s", "docs/learning/phase-7.md"),
    ("450 of 500", "app/config.py"),  # the app's own daily stop
    ("50 MB", "docs/decisions.md"),
    ("547 MiB", "docs/learning/phase-9.md"),  # measured memory
    ("3.48 GB", "docs/learning/phase-9.md"),  # measured image size
]


def headings() -> list[str]:
    return re.findall(r"^## (.+)$", README, flags=re.MULTILINE)


def section(name: str) -> str:
    match = re.search(rf"^## {re.escape(name)}.*?$(.*?)(?=^## |\Z)", README, re.M | re.S)
    assert match, f"no section {name}"
    return match.group(1)


def test_readme_sections_in_order() -> None:
    found = headings()
    positions = []
    for wanted in SECTIONS:
        index = next((i for i, h in enumerate(found) if h.startswith(wanted)), None)
        assert index is not None, f"missing section: {wanted}"
        positions.append(index)
    assert positions == sorted(positions)


def test_readme_numbers_match_the_reports() -> None:
    for text, source in FACTS:
        assert text in README, f"README does not state {text}"
        assert text in (ROOT / source).read_text(), f"{text} is not in {source}"


def test_readme_states_the_three_missed_targets() -> None:
    results = section("Results")
    for needle in ("73/83", "75/83", "0.60", "0.70", "0.80", "0.85"):
        assert needle in results
    assert "not met" in results or "missed" in results.lower()


def test_readme_graph_lists_every_node() -> None:
    nodes = re.findall(r'add_node\(\s*"(\w+)"', (ROOT / "app/graph/build.py").read_text())
    assert len(nodes) == 11
    block = re.search(r"```mermaid\n(.*?)```", README, re.S)
    assert block, "no mermaid diagram"
    for node in nodes:
        assert node in block.group(1), f"the diagram does not show {node}"


def test_readme_local_links_resolve() -> None:
    targets = re.findall(r"\]\(([^)\s]+)\)", README)
    local = [t.split("#")[0] for t in targets if not re.match(r"(https?:|mailto:|#)", t)]
    assert "docs/images/app.png" in local, "the screenshot is part of the README"
    assert [t for t in local if t and not (ROOT / t).exists()] == []


def test_readme_repo_url_and_license() -> None:
    assert f"git clone {REPO_URL}.git" in README
    assert "MIT" in section("License") and "(LICENSE)" in section("License")


def test_readme_quick_start_matches_the_docker_files() -> None:
    quick = section("Quick start with Docker")
    assert "docker compose up --build" in quick
    assert "http://localhost:8501" in quick
    assert "docker compose exec app python scripts/docker_smoke.py" in quick
    assert "docker compose down" in quick
    assert "selfrag-data" in (ROOT / "compose.yaml").read_text()


def test_readme_example_files_and_questions_exist() -> None:
    quick = section("Quick start with Docker")
    for name in re.findall(r"`([\w.-]+\.(?:pdf|docx|md|txt))`", quick):
        assert (ROOT / "eval" / "corpus" / name).exists(), name  # existence only: never opened
    golden = {json.loads(line)["question"] for line in (ROOT / "eval/golden.jsonl").open()}
    asked = re.findall(r"^> (.+)$", quick, flags=re.MULTILINE)
    assert len(asked) == 3 and all(q in golden for q in asked)


def test_readme_states_the_gaps() -> None:
    limits = section("Known limits")
    privacy = section("Your Gemini key and your privacy")
    for needle in ("RAGAS", "LangSmith", "agreement", "no login", "English", "OCR", "amd64"):
        assert needle in limits, needle
    assert "per install" in limits and "smoke-check" in limits
    assert "Google may use" in privacy and "private" in privacy
    # what Google's terms say (read 2026-12-05): human reviewers, "do not submit sensitive,
    # confidential, or personal information", paid keys differ, the EEA/CH/UK get paid terms
    for needle in ("human reviewers", "sensitive, confidential or personal", "paid key"):
        assert needle in privacy, needle
    assert "EEA" in privacy and "https://ai.google.dev/gemini-api/terms" in privacy
    assert "memory only" in privacy.lower() or "in memory" in privacy


def test_readme_tests_need_the_model_first() -> None:
    """The `tokenizer` test fixture loads BGE's tokenizer from the local cache (conftest)."""
    tests = section("Tests")
    assert "scripts/fetch_models.py" in tests and "pytest" in tests
    assert tests.index("scripts/fetch_models.py") < tests.index("pytest")


def test_readme_says_who_built_it() -> None:
    built = section("How it was built")
    assert "Claude Code" in built and "docs/decisions.md" in built
