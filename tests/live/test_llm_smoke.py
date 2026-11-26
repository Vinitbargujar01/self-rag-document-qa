"""Live smoke test (opt-in): 2 real Gemini requests on the first run, 0 on reruns (cache).

uv run --env-file .env pytest -m live tests/live
"""

import os

import pytest
from pydantic import BaseModel, Field

from app.config import get_settings
from app.llm import GeminiBackend, LLMClient, UsageStore

pytestmark = pytest.mark.live


class Capital(BaseModel):
    city: str = Field(description="The city name only.")


class Sum(BaseModel):
    total: int = Field(description="The integer result.")


@pytest.fixture
def live_client():
    if not os.environ.get("GOOGLE_API_KEY"):
        pytest.skip("GOOGLE_API_KEY not set")
    s = get_settings()
    # the real usage store, so these requests appear in scripts/usage.py
    return LLMClient(
        s, UsageStore(s.storage_dir / "llm.sqlite"), GeminiBackend(s.llm_timeout_seconds)
    )


def test_structured_call_and_cache(live_client) -> None:
    messages = [
        ("system", "Answer with the requested field only."),
        ("human", "Which city is the capital of France?"),
    ]
    first, _ = live_client.structured("summarizer", Capital, messages, "smoke-1")
    second, info = live_client.structured("summarizer", Capital, messages, "smoke-1")
    assert first.city.strip().lower() == "paris"
    assert info.cached and second == first


def test_token_usage_is_reported(live_client) -> None:
    out, info = live_client.structured(
        "summarizer", Sum, [("human", "What is 17 + 25? Return the total.")], "smoke-1"
    )
    assert out.total == 42
    assert info.cached or info.input_tokens > 0
