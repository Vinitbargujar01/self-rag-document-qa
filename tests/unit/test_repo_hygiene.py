import subprocess
import sys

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
