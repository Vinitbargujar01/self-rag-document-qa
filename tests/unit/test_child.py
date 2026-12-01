"""Phase 8 Task 5 (D-075): the child-process runner shared by parsing and file validation.
Targets are top-level functions in tests/helpers.py so a spawned process can import them."""

from __future__ import annotations

import time

import pytest

from app.ingestion.child import run_in_child
from tests.helpers import add, die, raise_value_error, slow_parse


class TimedOutError(Exception):
    pass


def test_the_child_returns_the_result() -> None:
    assert run_in_child(add, (2, 3), 60, on_timeout=lambda: TimedOutError()) == 5


def test_a_child_that_runs_too_long_is_killed_and_the_timeout_error_is_raised() -> None:
    start = time.monotonic()
    with pytest.raises(TimedOutError):
        run_in_child(slow_parse, ("p", "txt"), 2, on_timeout=lambda: TimedOutError("too slow"))
    assert time.monotonic() - start < 20  # the child was killed, not waited for


def test_an_exception_in_the_child_comes_back_with_its_type_and_message() -> None:
    with pytest.raises(ValueError, match="boom") as info:
        run_in_child(raise_value_error, ("boom",), 60, on_timeout=lambda: TimedOutError())
    assert type(info.value) is ValueError


def test_a_child_that_dies_without_a_result_raises_child_process_error() -> None:
    with pytest.raises(ChildProcessError):
        run_in_child(die, (3,), 60, on_timeout=lambda: TimedOutError())
