"""ToolUseMetric: scores tool usage via Jaccard similarity."""

from __future__ import annotations

from agenteval.core.models import AgentResponse, MetricResult, TestCase
from agenteval.metrics.base import BaseMetric


class ToolUseMetric(BaseMetric):
    """Evaluates whether the agent used the expected tools.

    Score is the Jaccard similarity between the set of expected tool names and
    the set of actual tool names used in ``response.tool_calls``.

    Skips (returns ``score=None, passed=None``) when ``test_case.expected_tools``
    is empty.
    """

    @property
    def name(self) -> str:
        return "tool_use"

    async def evaluate(self, test_case: TestCase, response: AgentResponse) -> MetricResult:
        if not test_case.expected_tools:
            return MetricResult(
                name=self.name,
                score=None,
                passed=None,
                details="no expected_tools defined; skipping",
            )

        expected = set(test_case.expected_tools)
        actual = {tc.name for tc in response.tool_calls}

        intersection = expected & actual
        union = expected | actual

        score = len(intersection) / len(union) if union else 1.0
        passed = score == 1.0

        details = (
            f"expected={sorted(expected)}, "
            f"actual={sorted(actual)}, "
            f"intersection={sorted(intersection)}, "
            f"jaccard={score:.4f}"
        )
        return MetricResult(name=self.name, score=score, passed=passed, details=details)
