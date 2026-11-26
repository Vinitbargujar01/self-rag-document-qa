"""Top-level helpers that a spawned parser process can import by name."""

import time


def slow_parse(path, kind):
    time.sleep(30)
    raise AssertionError("should have been killed by the timeout")


def crashing_parse(path, kind):
    raise ValueError("boom")
