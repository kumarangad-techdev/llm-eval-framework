"""Core Pydantic schemas used throughout EvalOps."""

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class ToolCall(BaseModel):
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class Case(BaseModel):
    id: str
    input: str
    context: str | None = None
    expected_output: str | None = None
    expected_tools: list[ToolCall] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    relevant_chunk_ids: list[str] = Field(default_factory=list)


class Output(BaseModel):
    answer: str = ""
    retrieved_contexts: list[str] = Field(default_factory=list)
    retrieved_chunk_ids: list[str] = Field(default_factory=list)
    tool_calls: list[ToolCall] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)
    latency_ms: float = 0
    tokens: int = 0
    cost: float = 0
    error: str | None = None


class Score(BaseModel):
    value: float
    reason: str = ""
    passed: bool = True


class JudgeResult(BaseModel):
    score: float = Field(ge=0, le=1)
    reason: str
    confidence: float = Field(default=1, ge=0, le=1)


class DatasetStatus(StrEnum):
    pending = "pending"
    approved = "approved"
    rejected = "rejected"


class SyntheticCase(BaseModel):
    case: Case
    status: DatasetStatus = DatasetStatus.pending
