"""Data models for tool use execution trace analysis."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ToolCallTrace(BaseModel):
    """A single tool call with full execution details."""

    model_config = ConfigDict(frozen=True)

    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    result: Any | None = None
    duration_ms: float | None = None
    error: str | None = None
    timestamp: float | None = None


class ToolTrace(BaseModel):
    """An ordered sequence of tool calls representing the agent's execution trace."""

    model_config = ConfigDict(frozen=True)

    calls: list[ToolCallTrace] = Field(default_factory=list)

    @property
    def unique_tools(self) -> set[str]:
        return {c.name for c in self.calls}

    @property
    def error_count(self) -> int:
        return sum(1 for c in self.calls if c.error is not None)

    @property
    def total_duration_ms(self) -> float:
        return sum(c.duration_ms for c in self.calls if c.duration_ms is not None)


class ExpectedSequence(BaseModel):
    """Specification of expected tool usage for a test case."""

    model_config = ConfigDict(frozen=True)

    required_calls: list[str] = Field(default_factory=list)
    forbidden_calls: list[str] = Field(default_factory=list)
    order_matters: bool = True
    max_calls: int | None = None
    required_params: dict[str, dict[str, Any]] = Field(default_factory=dict)
