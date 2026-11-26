"""Schemas for the benchmark: recorded facts and golden questions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

QuestionType = Literal["answerable", "unanswerable", "trap", "overview", "comparison", "follow_up"]


TAGS = {
    "code",  # the question or answer contains an identifier that must be kept exactly
    "multi_fact",
    "conflict",  # sources disagree and dates don't settle it (D-020)
    "newer_info",  # sources disagree but one is clearly newer (D-020)
    "false_premise",
    "collection_level",
    "paraphrase",  # wording differs from the documents
    "table",
    "arithmetic",
    "ambiguous",
    "scanned",  # the answer is only on a page with no text layer
}


class Fact(BaseModel):
    """An invented fact and where it is. Locator per format (D-019):
    PDF -> page; DOCX/MD -> section path; TXT -> line range."""

    model_config = ConfigDict(extra="forbid")
    id: str
    file: str
    page: int | None = Field(default=None, ge=1)
    section: str | None = None
    lines: tuple[int, int] | None = None
    scanned: bool = False
    evidence: str = Field(min_length=10)


class RubricPoint(BaseModel):
    model_config = ConfigDict(extra="forbid")
    points: int = Field(ge=1)
    criterion: str


class Rubric(BaseModel):
    model_config = ConfigDict(extra="forbid")
    items: list[RubricPoint]
    penalties: list[str] = Field(default_factory=list)  # any penalty means fail
    pass_min: int


class Turn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: Literal["user", "assistant"]
    content: str


class GoldenQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    type: QuestionType
    question: str = Field(min_length=5)
    history: list[Turn] = Field(default_factory=list)
    expected_answer: str
    fact_ids: list[str]
    should_refuse: bool
    tags: list[str] = Field(default_factory=list)
    expected_behavior: str | None = None
    rubric: Rubric | None = None


def load_facts(path: Path) -> list[Fact]:
    return [Fact.model_validate(item) for item in json.loads(path.read_text("utf-8"))]


def load_golden(path: Path) -> list[GoldenQuestion]:
    lines = path.read_text("utf-8").splitlines()
    return [GoldenQuestion.model_validate_json(line) for line in lines if line.strip()]
