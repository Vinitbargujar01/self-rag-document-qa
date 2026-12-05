"""Phase 9 (D-080): the Docker delivery files keep their promises. Static checks only: they read
the files as text, need no Docker and send no request.

Task 1: Linux gets PyTorch's CPU build (no NVIDIA GPU packages); macOS is unchanged.
Task 2: the Dockerfile and .dockerignore.
Task 3: the container's start script.
Task 4: the compose file."""

from __future__ import annotations

import os
import re
import shlex
import subprocess
import tomllib
from pathlib import Path

import yaml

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
    """The NVIDIA libraries (and triton) are the GPU-only part of torch's Linux build: this
    app runs on the CPU and never uses them."""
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


# ---- Task 3: docker/start.sh ----


def start_lines() -> list[str]:
    """The script's commands, comments dropped, backslash continuations joined into one."""
    lines: list[str] = []
    pending = ""
    for raw in read("docker/start.sh").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.endswith("\\"):
            pending += line[:-1].strip() + " "
            continue
        lines.append(pending + line)
        pending = ""
    return lines


def line_with(needle: str) -> str:
    for ln in start_lines():
        if needle in ln:
            return ln
    return ""


def test_start_script_exists_and_is_executable() -> None:
    path = ROOT / "docker" / "start.sh"
    assert path.exists() and os.access(path, os.X_OK)
    assert read("docker/start.sh").startswith("#!/usr/bin/env bash")
    assert "set -euo pipefail" in start_lines()


def test_start_script_unsets_keys() -> None:
    """The key comes only from the UI key panel (D-066); neither process may inherit one."""
    unset = [i for i, ln in enumerate(start_lines()) if ln.startswith("unset ")]
    assert unset and "GOOGLE_API_KEY" in start_lines()[unset[0]]
    assert "GEMINI_API_KEY" in start_lines()[unset[0]]
    # and it comes before either process is started
    first_process = min(
        i for i, ln in enumerate(start_lines()) if "uvicorn" in ln or "streamlit run" in ln
    )
    assert unset[0] < first_process


def test_start_script_binds_api_to_loopback() -> None:
    api = line_with("uvicorn")
    assert "--factory app.api.main:create_from_env" in api
    assert "--host 127.0.0.1" in api and "--port 8765" in api
    assert "0.0.0.0" not in api


def test_start_script_ui_listens_for_docker() -> None:
    ui = line_with("streamlit run")
    assert "app/ui/streamlit_app.py" in ui
    assert "--server.address 0.0.0.0" in ui and "--server.port 8501" in ui
    assert "SELFRAG_API_URL=" in ui and "127.0.0.1:8765" in " ".join(start_lines())


def test_start_script_removes_stale_token_before_api() -> None:
    """The volume keeps /data/.token from the last run; the UI must wait for a fresh one."""
    lines = start_lines()
    rm = next(i for i, ln in enumerate(lines) if ln.startswith("rm -f") and ".token" in ln)
    api = next(i for i, ln in enumerate(lines) if "uvicorn" in ln)
    assert rm < api


def test_start_script_waits_for_the_api_before_the_ui() -> None:
    lines = start_lines()
    health = next(i for i, ln in enumerate(lines) if "/health" in ln or "api_ready" in ln)
    ui = next(i for i, ln in enumerate(lines) if "streamlit run" in ln)
    api = next(i for i, ln in enumerate(lines) if "uvicorn" in ln)
    assert api < health < ui


def test_start_script_stops_when_either_process_exits() -> None:
    """Docker only sees a failure if the script itself exits."""
    assert any(ln.startswith("wait -n") for ln in start_lines())
    assert any(ln.startswith("trap ") for ln in start_lines())


def test_start_script_seeds_an_empty_data_folder_and_never_prints_the_token() -> None:
    assert "--or-empty" in line_with("seed_app_storage.py")
    for ln in start_lines():
        assert not (ln.startswith("echo") and "token" in ln.lower())


def test_start_script_parses() -> None:
    result = subprocess.run(
        ["bash", "-n", str(ROOT / "docker" / "start.sh")], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_streamlit_config_still_local() -> None:
    """The Mac keeps listening on 127.0.0.1 only; the container overrides it on the command line."""
    config = tomllib.loads(read(".streamlit/config.toml"))
    assert config["server"]["address"] == "127.0.0.1"


# ---- Task 4: compose.yaml ----


def compose() -> dict:
    return yaml.safe_load(read("compose.yaml")) or {}


def test_compose_publishes_only_loopback_8501() -> None:
    config = compose()
    assert list(config.get("services", {})) == ["app"]
    app = config["services"]["app"]
    assert app["image"] == "self-rag-document-qa:local"
    assert app["build"] == "."
    assert app["ports"] == ["127.0.0.1:8501:8501"]  # this computer only; 8765 is never published


def test_compose_has_no_key_or_env_file() -> None:
    config = compose()
    app = config.get("services", {}).get("app", {})
    assert "env_file" not in app
    assert "environment" not in app  # nothing is passed in: the key is entered in the UI
    text = read("compose.yaml")
    assert text, "no compose.yaml"
    for forbidden in ("GOOGLE_API_KEY", "GEMINI_API_KEY", "AIza"):
        assert forbidden not in text


def test_compose_volume_and_init_and_health() -> None:
    config = compose()
    app = config["services"]["app"]
    assert app["volumes"] == ["selfrag-data:/data"]
    assert "selfrag-data" in config["volumes"]
    assert app["init"] is True  # forwards the stop signal, so `down` ends both programs
    health = app["healthcheck"]
    command = " ".join(health["test"])
    assert "python" in command and "127.0.0.1:8501/_stcore/health" in command  # no curl in slim
    # the model loads on the first start, so failures in the first minute do not count
    assert int(re.fullmatch(r"(\d+)s", health["start_period"]).group(1)) >= 60


def test_dockerfile_does_not_keep_the_uv_cache() -> None:
    """The first build left 1.7 GB of uv's download cache in the image layer (Task 5)."""
    sync = next((rest for kw, rest in instructions() if kw == "RUN" and "uv sync" in rest), "")
    assert sync, "no uv sync step"
    assert env_values().get("UV_NO_CACHE") == "1" or "--no-cache" in sync


def test_start_script_streamlit_does_not_look_up_the_public_ip() -> None:
    """With headless=true and address 0.0.0.0, Streamlit asks checkip.amazonaws.com for the
    user's public IP on every start and prints it in the log (found by the group 9.1 review).
    Naming the browser address by hand skips that lookup."""
    ui = line_with("streamlit run")
    assert "--browser.serverAddress localhost" in ui


def test_dockerignore_matches_secrets_and_databases_at_any_depth() -> None:
    """Docker matches patterns from the context root only, unlike .gitignore: a nested .env
    would be ignored by git but copied into the image (group 9.1 review, minor 6)."""
    lines = [ln.strip() for ln in read(".dockerignore").splitlines()]
    for must in (
        "**/.env",
        "**/.env.*",
        "!**/.env.example",
        "**/.DS_Store",
        "**/*.sqlite*",
        "**/*.db",
    ):
        assert must in lines, f".dockerignore must list {must}"


def test_compose_gives_a_running_job_time_to_stop() -> None:
    """`down` waits for an indexing job to finish (group 9.1 review, minor 3)."""
    grace = compose()["services"]["app"]["stop_grace_period"]
    assert int(re.fullmatch(r"(\d+)s", grace).group(1)) >= 30
