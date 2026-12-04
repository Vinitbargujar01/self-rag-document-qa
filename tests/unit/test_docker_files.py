"""Phase 9 (D-080): the Docker delivery files keep their promises. Static checks only: they read
the files as text, need no Docker and send no request.

Task 1 here: Linux gets PyTorch's CPU build (no NVIDIA GPU packages); macOS is unchanged."""

from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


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
