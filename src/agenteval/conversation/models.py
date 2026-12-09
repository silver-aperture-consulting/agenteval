"""Data models for multi-turn conversation evaluation."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from agenteval.core.models import MetricResult


class Turn(BaseModel):
    """A single turn in a multi-turn conversation."""

    model_config = ConfigDict(frozen=True)

    role: Literal["user", "assistant", "system", "tool"]
    content: str
    timestamp: float | None = None
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class Conversation(BaseModel):
    """An ordered sequence of turns representing a full conversation."""

    model_config = ConfigDict(frozen=True)

    turns: list[Turn]
    goal: str
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def turn_count(self) -> int:
        return len(self.turns)

    @property
    def assistant_turns(self) -> list[Turn]:
        return [t for t in self.turns if t.role == "assistant"]

    @property
    def user_turns(self) -> list[Turn]:
        return [t for t in self.turns if t.role == "user"]


class ConversationTestCase(BaseModel):
    """A test case for evaluating multi-turn conversation quality."""

    model_config = ConfigDict(frozen=True)

    conversation: Conversation
    expected_goal_achieved: bool
    max_turns: int | None = None
    required_tool_calls: list[str] = Field(default_factory=list)
    forbidden_topics: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ConversationResult(BaseModel):
    """Result of evaluating a single conversation."""

    model_config = ConfigDict(frozen=True)

    test_case: ConversationTestCase
    metric_results: dict[str, MetricResult] = Field(default_factory=dict)
    overall_score: float | None = None
    passed: bool = False
