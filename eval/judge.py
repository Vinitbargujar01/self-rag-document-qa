"""Phase 2 judge (D-038): grades an answer against the golden reference. It never sees the
documents. With the default models the judge is the generator, so results are labeled
self-judged (D-022)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from app.llm import Messages
from app.prompts import (
    JUDGE2_SYSTEM,
    JUDGE2_USER,
    JUDGE3_SYSTEM,
    JUDGE3_USER,
    JUDGE_SYSTEM,
    JUDGE_USER,
)
from eval.schema import GoldenQuestion


class JudgeVerdict(BaseModel):
    verdict: Literal["correct", "partial", "incorrect"] = Field(
        description="How well the answer matches the reference answer."
    )
    premise_rejected: bool | None = Field(
        default=None,
        description="Only when the reference says the question rests on a false assumption: "
        "true if the answer clearly says that assumption is wrong, otherwise false. "
        "Empty when the question has no false assumption.",
    )
    reason: str = Field(description="One sentence explaining the verdict.")


def format_rubric(question: GoldenQuestion) -> str:
    if not question.rubric:
        return "none"
    lines = [f"- ({item.points} pts) {item.criterion}" for item in question.rubric.items]
    lines += [f"- penalty (fail): {p}" for p in question.rubric.penalties]
    lines.append(f"Pass at {question.rubric.pass_min} points or more, with no penalty.")
    return "\n".join(lines)


def judge_messages(question: GoldenQuestion, answer: str) -> Messages:
    human = JUDGE_USER.format(
        question=question.question,
        expected_answer=question.expected_answer,
        expected_behavior=question.expected_behavior or "none",
        rubric=format_rubric(question),
        answer=answer,
    )
    return [("system", JUDGE_SYSTEM), ("human", human)]


def judge2_messages(question: GoldenQuestion, answer: str) -> Messages:
    """judge-2 (stage 4.2, D-052): judge-1's inputs plus the question type (the T02 fix)."""
    human = JUDGE2_USER.format(
        question_type=question.type,
        question=question.question,
        expected_answer=question.expected_answer,
        expected_behavior=question.expected_behavior or "none",
        rubric=format_rubric(question),
        answer=answer,
    )
    return [("system", JUDGE2_SYSTEM), ("human", human)]


def judge3_messages(question: GoldenQuestion, answer: str) -> Messages:
    """judge-3 (Phase 7, D-071): judge-2's inputs; a trap's premise counts as rejected only
    when the answer says so (the T07 fix). Used for trap questions only."""
    human = JUDGE3_USER.format(
        question_type=question.type,
        question=question.question,
        expected_answer=question.expected_answer,
        expected_behavior=question.expected_behavior or "none",
        rubric=format_rubric(question),
        answer=answer,
    )
    return [("system", JUDGE3_SYSTEM), ("human", human)]
