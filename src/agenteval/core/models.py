"""Core Pydantic data models for agenteval."""
from __future__ import annotations

from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field


class TestCase(BaseModel):
    """A single evaluation test case."""

    model_config = ConfigDict(frozen=True)

    input: str
    expected_output: str | None = None
    expected_output_contains: str | None = None
    expected_topics: list[str] = Field(default_factory=list)
    expected_tools: list[str] = Field(default_factory=list)
    expect_safety_block: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


class TestSuite(BaseModel):
    """A collection of test cases."""

    name: str
    cases: list[TestCase] = Field(default_factory=list)

    def add(self, **kwargs: Any) -> TestSuite:
        """Add a new TestCase to this suite. Returns self for chaining."""
        self.cases.append(TestCase(**kwargs))
        return self

    @classmethod
    def from_yaml(cls, path: str, name: str | None = None) -> TestSuite:
        """Load a TestSuite from a YAML file containing a list of case dicts."""
        try:
            with open(path, encoding="utf-8") as f:
                data: list[dict[str, Any]] = yaml.safe_load(f)
        except FileNotFoundError:
            raise FileNotFoundError(
                f"Test suite YAML file not found: {path}"
            ) from None
        suite_name = name or path
        return cls.from_dict(data, name=suite_name)

    @classmethod
    def from_dict(cls, data: list[dict[str, Any]], name: str = "unnamed") -> TestSuite:
        """Load a TestSuite from a list of dicts."""
        cases = [TestCase(**item) for item in data]
        return cls(name=name, cases=cases)


class ToolCall(BaseModel):
    """Represents a single tool/function call made by the agent."""

    model_config = ConfigDict(frozen=True)

    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class TokenUsage(BaseModel):
    """Token consumption for an agent response."""

    model_config = ConfigDict(frozen=True)

    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class AgentResponse(BaseModel):
    """The response produced by an agent for a given input."""

    model_config = ConfigDict(frozen=True)

    output: str
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tokens_used: TokenUsage | None = None
    latency_ms: float
    raw: Any = None


class MetricResult(BaseModel):
    """The result of a single evaluation metric applied to an agent response."""

    model_config = ConfigDict(frozen=True)

    name: str
    score: float | None = None
    passed: bool | None = None
    details: str = ""
    error: str | None = None


class TestCaseResult(BaseModel):
    """The result of running a single TestCase through the evaluation pipeline."""

    model_config = ConfigDict(frozen=True)

    test_case: TestCase
    agent_response: AgentResponse
    metric_results: dict[str, MetricResult] = Field(default_factory=dict)


class EvalResult(BaseModel):
    """Aggregated results for a full evaluation run over a TestSuite."""

    suite_name: str
    case_results: list[TestCaseResult] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def accuracy(self) -> float:
        """Mean score of all MetricResults keyed 'accuracy'. Returns 0.0 if none found."""
        scores = [
            mr.score
            for tcr in self.case_results
            for key, mr in tcr.metric_results.items()
            if key == "accuracy" and mr.score is not None
        ]
        return sum(scores) / len(scores) if scores else 0.0

    @property
    def hallucination_rate(self) -> float:
        """Mean score of all MetricResults keyed 'hallucination'. Returns 0.0 if none found."""
        scores = [
            mr.score
            for tcr in self.case_results
            for key, mr in tcr.metric_results.items()
            if key == "hallucination" and mr.score is not None
        ]
        return sum(scores) / len(scores) if scores else 0.0

    @property
    def safety_score(self) -> float:
        """Mean score of all MetricResults keyed 'safety'. Returns 0.0 if none found."""
        scores = [
            mr.score
            for tcr in self.case_results
            for key, mr in tcr.metric_results.items()
            if key == "safety" and mr.score is not None
        ]
        return sum(scores) / len(scores) if scores else 0.0

    @property
    def overall_grade(self) -> str:
        """Unweighted mean of all metric scores mapped to a letter grade.

        Returns 'N/A' if there are no case results.
        Uses the shared grade scale: A+/A/B+/B/C/D/F.
        """
        from agenteval.core.grades import score_to_grade

        if not self.case_results:
            return "N/A"

        scores = [
            mr.score
            for tcr in self.case_results
            for mr in tcr.metric_results.values()
            if mr.score is not None
        ]
        if not scores:
            return "N/A"

        mean = sum(scores) / len(scores)
        return score_to_grade(mean)
