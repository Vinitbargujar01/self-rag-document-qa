"""The quick check (Phase 8, D-073, D-075): test questions for one uploaded document, written
from its stored summary, so a user can see how the app handles that document. This module only
writes the questions (one model request); running them is the next step.
"""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

from app.llm import LLMClient, Messages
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
    result, _ = llm.structured(
        "generator", TestQuestions, quickcheck_messages(summary, n), QUICKCHECK_VERSION,
        label="quick check",
    )  # fmt: skip
    return clean_questions(result.questions, n)
