"""Stage 4.2 (D-052): a structured output that does not parse raises its own error type, so a
runner can record it as a result (Gemma parse rate, D-023) instead of treating it as an outage.
No network: the LangChain runnable is replaced by a stub."""

from __future__ import annotations

import pytest
from pydantic import BaseModel

from app.llm import GeminiBackend, StructuredOutputError
from tests.conftest import FakeAnswerBackend


class Out(BaseModel):
    ok: bool


class StubRunnable:
    def __init__(self, result: dict) -> None:
        self.result = result

    def invoke(self, messages):
        return self.result


def backend_returning(result: dict) -> GeminiBackend:
    backend = GeminiBackend(timeout=1.0)
    backend._models[("gemma-4-26b-a4b-it", "Out")] = StubRunnable(result)
    return backend


def test_a_parse_failure_raises_structured_output_error() -> None:
    backend = backend_returning({"raw": None, "parsed": None, "parsing_error": "bad json"})
    with pytest.raises(StructuredOutputError, match="bad json"):
        backend.invoke_structured("gemma-4-26b-a4b-it", Out, [("human", "x")], 0.0)


def test_a_missing_parsed_value_raises_structured_output_error() -> None:
    backend = backend_returning({"raw": None, "parsed": None, "parsing_error": None})
    with pytest.raises(StructuredOutputError):
        backend.invoke_structured("gemma-4-26b-a4b-it", Out, [("human", "x")], 0.0)


class ParseFailsOnce(FakeAnswerBackend):
    def invoke_structured(self, model, schema, messages, temperature):
        self.calls.append((schema.__name__, messages))
        if len(self.calls) == 1:
            raise StructuredOutputError("structured output did not parse: bad json")
        return schema(ok=True), 10, 2


def test_a_parse_failure_is_one_request_and_leaves_the_breaker_closed(answer_llm) -> None:
    llm, backend = answer_llm(ParseFailsOnce(), max_llm_retries=3)
    with pytest.raises(StructuredOutputError):
        llm.structured("isrel", Out, [("human", "first")], "v")
    assert llm.requests_sent == 1  # never retried: the same input would fail the same way
    out, _ = llm.structured("isrel", Out, [("human", "second")], "v")  # breaker still closed
    assert out.ok and llm.requests_sent == 2
