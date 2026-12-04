"""Phase 9 (D-080): the Docker delivery files keep their promises. Static checks only: they read
the files as text, need no Docker and send no request.

Task 1: Linux gets PyTorch's CPU build (no NVIDIA GPU packages); macOS is unchanged.
Task 2: the Dockerfile and .dockerignore."""

from __future__ import annotations

import shlex
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def read(name: str) -> str:
    """A missing file reads as empty, so a test fails with a message instead of an error."""
    path = ROOT / name
    return path.read_text() if path.exists() else ""


def pyproject() -> dict:
    return tomllib.loads((ROOT / "pyproject.toml").read_text())


def test_torch_is_a_direct_dependency() -> None:
    """[tool.uv.sources] only applies to direct dependencies, and torch used to arrive only
    through sentence-transformers. The pin is the version the lock already had."""
    deps = pyproject()["project"]["dependencies"]
    torch = [d for d in deps if d.replace(" ", "").lower().startswith("torch")]
    assert torch == ["torch>=2.15.0,<2.16"]


def test_linux_torch_comes_from_the_cpu_index() -> None:
    uv = pyproject()["tool"]["uv"]
    source = uv["sources"]["torch"]
    assert source["index"] == "pytorch-cpu"
    assert "sys_platform == 'linux'" in source["marker"]
    indexes = {i["name"]: i for i in uv["index"]}
    cpu = indexes["pytorch-cpu"]
    assert cpu["url"] == "https://download.pytorch.org/whl/cpu"
    assert cpu["explicit"] is True  # only torch is looked up there


def test_lock_has_no_gpu_packages() -> None:
    """The NVIDIA libraries (and triton) are what makes the Linux image 6 to 8 GB."""
    lock = (ROOT / "uv.lock").read_text()
    assert 'name = "nvidia-' not in lock
    assert 'name = "triton"' not in lock


# ---- Task 2: Dockerfile and .dockerignore ----


def instructions() -> list[tuple[str, str]]:
    """The Dockerfile as (INSTRUCTION, rest) pairs, comments dropped, continuations joined."""
    out: list[tuple[str, str]] = []
    buffer = ""
    for raw in read("Dockerfile").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.endswith("\\"):
            buffer += line[:-1].strip() + " "
            continue
        buffer += line
        keyword, _, rest = buffer.partition(" ")
        out.append((keyword.upper(), rest.strip()))
        buffer = ""
    return out


def env_values() -> dict[str, str]:
    values: dict[str, str] = {}
    for keyword, rest in instructions():
        if keyword == "ENV":
            for pair in shlex.split(rest):
                key, _, value = pair.partition("=")
                values[key] = value
    return values


def index_of(keyword: str, needle: str) -> int:
    for i, (kw, rest) in enumerate(instructions()):
        if kw == keyword and needle in rest:
            return i
    return -1


def test_dockerignore_keeps_secrets_and_data_out() -> None:
    lines = [ln.strip() for ln in read(".dockerignore").splitlines()]
    for must in (".env", ".env.*", "!.env.example", "storage", "appdata", ".venv", ".git"):
        assert must in lines, f".dockerignore must list {must}"
    for must in ("eval/results", ".claude", ".superpowers", ".vscode"):
        assert must in lines, f".dockerignore must list {must}"
    # Docker matches patterns from the context root, so "storage" leaves app/storage (code) in.
    assert "**/storage" not in lines


def test_dockerignore_keeps_what_the_image_runs() -> None:
    """eval/*.py is needed: scripts/seed_app_storage.py imports eval.baseline_run."""
    excluded = {ln.strip().rstrip("/") for ln in read(".dockerignore").splitlines()} - {""}
    assert "eval/results" in excluded  # the file exists and is a real list, not empty
    for needed in (
        "app",
        "scripts",
        "eval",
        "docker",
        ".streamlit",
        "pyproject.toml",
        "uv.lock",
        ".python-version",
        "README.md",
    ):
        assert needed not in excluded, f".dockerignore must not exclude {needed}"
    assert (ROOT / "eval" / "baseline_run.py").exists()


def test_dockerfile_runtime_env() -> None:
    env = env_values()
    assert env.get("HF_HOME") == "/opt/hf"
    assert env.get("HF_HUB_OFFLINE") == "1"
    assert env.get("SELFRAG_STORAGE_DIR") == "/data"
    assert env.get("SELFRAG_USAGE_DB_PATH") == "/data/llm.sqlite"
    # HF_HOME is set before the model is fetched, so the build writes where the app reads
    # (ensure_local_models looks in that cache only, app/ingestion/embed.py).
    fetch = index_of("RUN", "scripts/fetch_models.py")
    assert 0 <= index_of("ENV", "HF_HOME=/opt/hf") < fetch
    assert "HF_HUB_OFFLINE=0" in instructions()[fetch][1]  # offline at runtime, not at build


def test_dockerfile_has_no_key() -> None:
    for keyword, rest in instructions():
        if keyword in ("ENV", "ARG"):
            for forbidden in ("GOOGLE_API_KEY", "GEMINI_API_KEY", "AIza"):
                assert forbidden not in rest, f"{keyword} line holds {forbidden}"
    assert instructions(), "no Dockerfile"


def test_dockerfile_runs_as_non_root_with_data_owned() -> None:
    steps = instructions()
    users = [i for i, (kw, rest) in enumerate(steps) if kw == "USER"]
    assert users, "no USER instruction"
    assert steps[users[-1]][1] not in ("root", "0")
    chown = [i for i, (kw, rest) in enumerate(steps) if kw == "RUN" and "chown" in rest]
    assert chown and "/data" in steps[chown[0]][1] and chown[0] < users[0]


def test_dockerfile_bakes_the_model() -> None:
    assert index_of("RUN", "scripts/fetch_models.py") >= 0


def test_dockerfile_puts_the_venv_on_path() -> None:
    """The start script and the docker exec checks call bare `python` and `uvicorn`."""
    assert env_values().get("PATH", "").startswith("/app/.venv/bin")


def test_dockerfile_copies_streamlit_config_and_starts_the_script() -> None:
    steps = instructions()
    assert ("WORKDIR", "/app") in steps
    copies = " ".join(rest for kw, rest in steps if kw == "COPY")
    assert ".streamlit" in copies or "COPY . ." in " ".join(f"{k} {r}" for k, r in steps)
    assert ".streamlit" not in read(".dockerignore")
    assert any(kw == "CMD" and "docker/start.sh" in rest for kw, rest in steps)
