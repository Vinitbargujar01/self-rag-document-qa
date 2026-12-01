"""Run one function in a spawned child process with a time limit (D-033, Phase 8 D-075).

Used for work that calls a native library on a file the user chose: parsing and PDF validation.
A child that runs too long is killed; one that dies without a result (a crash in the native
library) raises `ChildProcessError`. An exception raised in the child comes back as the same
type with the same message when it can be pickled, otherwise as a `RuntimeError` that carries
its type name and message. `target` and `args` must be importable and picklable (spawn).
"""

from __future__ import annotations

import multiprocessing as mp
from collections.abc import Callable
from typing import Any


def _child(target: Callable, args: tuple, conn) -> None:  # runs in the subprocess
    try:
        conn.send(("ok", target(*args)))
    except Exception as exc:  # noqa: BLE001 - reported to the parent
        try:
            conn.send(("raised", exc))
        except Exception:  # noqa: BLE001 - an exception that cannot be pickled
            conn.send(("error", f"{type(exc).__name__}: {exc}"))
    finally:
        conn.close()


def run_in_child(
    target: Callable, args: tuple, timeout: float, on_timeout: Callable[[], Exception]
) -> Any:
    """Return `target(*args)` computed in a child process; raise `on_timeout()` after
    `timeout` seconds (the child is killed)."""
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_child, args=(target, args, child), daemon=True)
    proc.start()
    child.close()
    try:
        if not parent.poll(timeout):
            raise on_timeout()
        status, payload = parent.recv()
    except EOFError as exc:
        raise ChildProcessError("the child process exited without a result") from exc
    finally:
        if proc.is_alive():
            proc.kill()
        proc.join(5)
        parent.close()
    if status == "ok":
        return payload
    if status == "raised":
        raise payload
    raise RuntimeError(payload)
