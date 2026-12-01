"""Top-level helpers that a spawned parser process can import by name."""

import time


def slow_parse(path, kind):
    time.sleep(30)
    raise AssertionError("should have been killed by the timeout")


def crashing_parse(path, kind):
    raise ValueError("boom")


# Phase 8 Task 5 (D-075): top-level helpers for the child-process runner and validation.


def add(a, b):
    return a + b


def raise_value_error(message):
    raise ValueError(message)


def die(code):
    import os

    os._exit(code)  # the process ends without sending a result, like a native-library crash


def slow_validate(filename, data, settings):
    time.sleep(30)
    raise AssertionError("should have been killed by the timeout")


def crashing_validate(filename, data, settings):
    die(3)


def unpicklable_error_validate(filename, data, settings):
    """Raises an exception whose class cannot be pickled (defined inside the function)."""

    class LocalError(Exception):
        pass

    raise LocalError("not sendable")
