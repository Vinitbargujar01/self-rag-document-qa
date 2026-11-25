"""Schemas for the benchmark: recorded facts and golden questions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

QuestionType = Literal["answerable", "unanswerable", "trap", "overview", "comparison", "follow_up"]


class Fact(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    file: str
    page: int = Field(ge=1)
    evidence: str = Field(min_length=10)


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


def load_facts(path: Path) -> list[Fact]:
    return [Fact.model_validate(item) for item in json.loads(path.read_text("utf-8"))]


def load_golden(path: Path) -> list[GoldenQuestion]:
    lines = path.read_text("utf-8").splitlines()
    return [GoldenQuestion.model_validate_json(line) for line in lines if line.strip()]
