"""The quick check (Phase 8, D-073, D-075): test questions for one uploaded document, written
from its stored summary and run through the normal question pipeline, so a user can see how the
app handles that document. One request writes the questions; each question then costs what a
question costs (at most the per-question call limit). Nothing is stored as a conversation.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from typing import Any, Literal, NotRequired, TypedDict

from pydantic import BaseModel, Field

from app.chat import ChunkLookup, citations_from
from app.config import Settings
from app.graph.state import initial_state
from app.keys import redact
from app.llm import (
    BudgetExceededError,
    CallPolicy,
    LLMClient,
    Messages,
    ProviderRequestError,
    ProviderUnreachableError,
    RateLimitedError,
    call_policy,
)
from app.prompts import (
    QUICKCHECK_SYSTEM,
    QUICKCHECK_USER,
    QUICKCHECK_VERSION,
)

_DOCUMENT_TAG = re.compile(r"<(/?)document", re.IGNORECASE)


class TestQuestions(BaseModel):
    """The model's answer: the test questions, nothing else."""

    __test__ = False  # not a pytest test class, whatever imports it

    questions: list[str] = Field(
        description="The test questions, one per item: each answerable from the summary alone "
        "and about a different fact, as plain text without numbering."
    )


def quickcheck_messages(summary: str, n: int) -> Messages:
    """The summary goes in as data: tag-like text inside it cannot close the wrapper."""
    safe = _DOCUMENT_TAG.sub(r"&lt;\1document", summary.strip())
    return [("system", QUICKCHECK_SYSTEM), ("human", QUICKCHECK_USER.format(summary=safe, n=n))]


def clean_questions(questions: list[str], n: int) -> list[str]:
    """Trimmed, no blanks, no repeats (ignoring case and spacing), at most `n`, in order."""
    seen: set[str] = set()
    out: list[str] = []
    for question in questions:
        text = " ".join(question.split())
        key = text.casefold()
        if text and key not in seen:
            seen.add(key)
            out.append(text)
    return out[:n]


def generate_test_questions(llm: LLMClient, summary: str, n: int) -> list[str]:
    """Up to `n` test questions from a document's summary: one model request. A blank summary
    is an error and `n` below 1 gives nothing; neither sends a request."""
    if not summary.strip():
        raise ValueError("a summary is needed to write test questions")
    if n < 1:
        return []
    with call_policy(CallPolicy(max_retries=0)):  # never retry into an outage (D-043, D-076)
        result, _ = llm.structured(
            "generator", TestQuestions, quickcheck_messages(summary, n), QUICKCHECK_VERSION,
            label="quick check",
        )  # fmt: skip
    return clean_questions(result.questions, n)


Outcome = Literal["answered", "partly answered", "not found", "error"]


class QuickCheckRow(TypedDict):
    question: str
    outcome: Outcome
    answer: str
    citations: list[dict]
    hint: NotRequired[str]  # an error row: what happened and what to do, in plain words


def error_hint(exc: Exception) -> str:
    """A plain sentence for a failed question (the raw text stays in `answer`)."""
    if isinstance(exc, BudgetExceededError):
        return ("This key has reached its daily limit (it resets at midnight Pacific time). "
                "Change the key in the sidebar or try again tomorrow.")  # fmt: skip
    if isinstance(exc, ProviderUnreachableError):
        return "The app could not reach Google. Check your internet connection and try again."
    if isinstance(exc, RateLimitedError):
        return "Google is busy right now. Try again in a few minutes."
    if isinstance(exc, ProviderRequestError):
        return "Google refused the request with this key. Check the key in the sidebar."
    return "The question could not be answered. Try again in a few minutes."


# answer_kind of the pipeline -> what the user sees. A timeout is shown as an error (its answer
# text says it took too long); anything else, such as a chat-intent answer, is not a verified
# answer from the document and reads as "not found".
OUTCOMES: dict[str | None, Outcome] = {
    "verified": "answered",
    "partial": "partly answered",
    "not_found": "not found",
    "timeout": "error",
}


def quick_check_estimate(settings: Settings) -> dict:
    """What a quick check can cost: one call to write the questions, then each question at most
    the per-question call limit (typically about 5 calls). The quick check never retries a failed
    call (D-043, D-076), so every call is one request and the maximum is the same in the app and
    in the live script, whatever the retry setting."""
    n = settings.quick_check_questions
    return {
        "questions": n,
        "max_requests": 1 + n * settings.max_llm_calls_per_question,
        "typical_requests": 1 + n * 5,
    }


def run_quick_check(
    *,
    llm: LLMClient,
    graph: Any,
    lookup: ChunkLookup,
    summary: str,
    owner_id: str,
    collection_id: str,
    document_id: str,
    n: int,
    deadline_s: float,
    clock: Callable[[], float] = time.monotonic,
    recursion_limit: int | None = None,
) -> list[QuickCheckRow]:
    """Write up to `n` questions from the summary, then run each through `graph` on this
    document alone, with its own time limit. Nothing is written to the chat tables. The run
    stops at the first question that errors or times out (D-043): that row shows a plain message
    and the remaining questions are not run, so a provider outage is not asked about again."""
    rows: list[QuickCheckRow] = []
    if recursion_limit is None:  # the setting, not a copy of its value (D-079)
        recursion_limit = llm.settings.recursion_limit
    for question in generate_test_questions(llm, summary, n):
        state = initial_state(
            question,
            owner_id=owner_id,
            collection_id=collection_id,
            doc_ids=[document_id],
            deadline_at=clock() + deadline_s,
            time_limit_s=deadline_s,
            max_llm_retries=0,
        )
        try:
            out = graph.invoke(state, config={"recursion_limit": recursion_limit})
        except Exception as exc:  # noqa: BLE001 - shown as a row, never as a stack trace
            message = f"{type(exc).__name__}: {redact(str(exc))}"[:300]
            rows.append({"question": question, "outcome": "error", "answer": message,
                         "citations": [], "hint": error_hint(exc)})  # fmt: skip
            break
        outcome = OUTCOMES.get(out.get("answer_kind"), "not found")
        rows.append(
            {
                "question": question,
                "outcome": outcome,
                "answer": out.get("answer") or "",
                "citations": citations_from(out, owner_id, lookup),
            }
        )
        if outcome == "error":  # a timeout: the provider is slow or down, so stop here too
            break
    return rows
