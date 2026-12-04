import re
import subprocess
import sys

import pytest

from app.config import PROJECT_ROOT


def test_gitignore_excludes_secrets_and_storage() -> None:
    lines = (PROJECT_ROOT / ".gitignore").read_text().splitlines()
    assert ".env" in lines
    assert "/storage/" in lines


def test_eval_results_are_git_ignored() -> None:
    """Phase 2 per-question results must never be committed; .gitkeep stays tracked."""

    def ignored(path: str) -> bool:
        return subprocess.run(["git", "check-ignore", "-q", path], cwd=PROJECT_ROOT).returncode == 0

    for name in ("retrieval", "answers", "judged", "failures"):
        assert ignored(f"eval/results/baseline_{name}.jsonl"), name
    assert not ignored("eval/results/.gitkeep")


def test_env_example_has_placeholder_only() -> None:
    text = (PROJECT_ROOT / ".env.example").read_text()
    assert "GOOGLE_API_KEY=your-google-ai-studio-key-here" in text


def test_spec_matches_approved_hash() -> None:
    result = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "scripts" / "check_spec.py")],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout


# ---- Phase 9 Task 7 (D-080): the repository is ready to be public ----


def tracked_files() -> list[str]:
    """Every file git tracks (committed or staged). A source copy without git skips."""
    done = subprocess.run(
        ["git", "ls-files", "-z"], cwd=PROJECT_ROOT, capture_output=True, text=True
    )
    if done.returncode != 0:
        pytest.skip("not a git checkout")
    return [name for name in done.stdout.split("\0") if name]


def tracked_text(skip_corpus: bool = True) -> dict[str, str]:
    """name -> text for the tracked files that are UTF-8 text (the corpus files are never
    opened: CLAUDE.md)."""
    out: dict[str, str] = {}
    for name in tracked_files():
        if skip_corpus and name.startswith("eval/corpus/"):
            continue
        path = PROJECT_ROOT / name
        if not path.is_file():
            continue
        try:
            out[name] = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
    return out


def test_license_is_mit() -> None:
    text = (PROJECT_ROOT / "LICENSE").read_text() if (PROJECT_ROOT / "LICENSE").exists() else ""
    assert text.startswith("MIT License")
    assert "Copyright (c) 2026 Vinit Bargujar" in text
    assert "Permission is hereby granted, free of charge" in text


def test_no_personal_paths_in_tracked_files() -> None:
    """A Mac home-folder path in a public repository names the owner's machine. The search
    text is built from two pieces so this file does not contain it."""
    needle = "/Us" + "ers/"
    hits = [name for name, text in tracked_text().items() if needle in text]
    assert hits == []


def test_no_real_keys_in_tracked_files() -> None:
    """Test keys all start with AIzaFAKE; anything else shaped like a Google key is real."""
    shape = re.compile(r"AIza[0-9A-Za-z_-]{20,}")
    hits = [
        name
        for name, text in tracked_text(skip_corpus=False).items()
        if any(not m.startswith("AIzaFAKE") for m in shape.findall(text))
    ]
    assert hits == []


def test_no_large_tracked_files() -> None:
    too_big = [
        name
        for name in tracked_files()
        if (PROJECT_ROOT / name).is_file() and (PROJECT_ROOT / name).stat().st_size > 5_000_000
    ]
    assert too_big == []
