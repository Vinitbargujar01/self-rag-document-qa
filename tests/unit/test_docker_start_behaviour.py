"""Phase 9 group 9.1 review fixes: how docker/start.sh behaves while it waits for the API.

The script runs against stand-in programs (a fake uvicorn, streamlit and python) in a temp
folder: no Docker, no model, no network. Only the part before `wait -n` is exercised, which also
works in macOS's bash 3.2; the later stop logic was checked in the real container's bash 5.2."""

from __future__ import annotations

import os
import shutil
import signal
import stat
import subprocess
import time
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "docker" / "start.sh"
pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")


def stub(path: Path, body: str) -> None:
    path.write_text("#!/usr/bin/env bash\n" + body)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def setup(tmp_path: Path, uvicorn_body: str) -> tuple[Path, dict[str, str]]:
    bin_dir, data, app = tmp_path / "bin", tmp_path / "data", tmp_path / "app"
    for folder in (bin_dir, data, app):
        folder.mkdir()
    (data / "app.sqlite").write_text("stub")  # an existing app folder: no seeding
    stub(bin_dir / "uvicorn", f'echo $$ > "{tmp_path}/api.pid"\n{uvicorn_body}\n')
    stub(bin_dir / "streamlit", "sleep 30\n")
    stub(bin_dir / "python", 'if [ "$1" = "-c" ]; then exit 1; fi\nexit 0\n')  # never "ready"
    script = tmp_path / "start.sh"
    script.write_text(SCRIPT.read_text().replace("cd /app", f"cd {app}"))
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "SELFRAG_STORAGE_DIR": str(data),
        "API_WAIT_SECONDS": "3",
    }
    return script, env


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_a_dead_api_is_reported_with_its_own_exit_code(tmp_path) -> None:
    script, env = setup(tmp_path, "exit 7")
    done = subprocess.run(
        ["bash", str(script)], env=env, capture_output=True, text=True, timeout=30
    )
    assert done.returncode == 7
    assert "The API stopped before it was ready (status 7)" in done.stderr
    assert "did not start in time" not in done.stderr


def test_an_api_that_never_answers_times_out_and_is_stopped(tmp_path) -> None:
    # `exec`: the stand-in becomes the sleeping process itself, so no child outlives it and
    # holds the output pipe open after the script has stopped it.
    script, env = setup(tmp_path, "exec sleep 30")
    started = time.monotonic()
    done = subprocess.run(
        ["bash", str(script)], env=env, capture_output=True, text=True, timeout=30
    )
    assert done.returncode == 1
    assert "The API did not start in time (3 s)" in done.stderr
    assert time.monotonic() - started < 15  # a real deadline, not 3 loops of unknown length
    pid = int((tmp_path / "api.pid").read_text())
    for _ in range(20):
        if not alive(pid):
            break
        time.sleep(0.1)
    assert not alive(pid)


def test_a_stop_signal_while_waiting_for_the_api_stops_it(tmp_path) -> None:
    script, env = setup(tmp_path, "exec sleep 30")
    proc = subprocess.Popen(
        ["bash", str(script)], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    try:
        for _ in range(50):
            if (tmp_path / "api.pid").exists():
                break
            time.sleep(0.1)
        pid = int((tmp_path / "api.pid").read_text())
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=10) == 143
        for _ in range(20):
            if not alive(pid):
                break
            time.sleep(0.1)
        assert not alive(pid)
    finally:
        if proc.poll() is None:
            proc.kill()
