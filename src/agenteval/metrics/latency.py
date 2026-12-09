"""LatencyMetric: scores agent response latency against a configurable threshold."""

from __future__ import annotations

from agenteval.core.models import AgentResponse, MetricResult, TestCase
from agenteval.metrics.base import BaseMetric


class LatencyMetric(BaseMetric):
    """Evaluates agent response latency.

    Score is 1.0 when latency is at or below ``threshold_ms``, then decays
    linearly to 0.0 at 3x the threshold. Responses slower than 3x the threshold
    receive a score of 0.0.
    """

    def __init__(self, threshold_ms: float = 5000.0) -> None:
        self._threshold_ms = threshold_ms

    @property
    def name(self) -> str:
        return "latency"

    async def evaluate(self, test_case: TestCase, response: AgentResponse) -> MetricResult:
        latency = response.latency_ms
        threshold = self._threshold_ms
        max_ms = 3.0 * threshold

        if latency <= threshold:
            score = 1.0
        elif latency >= max_ms:
            score = 0.0
        else:
            score = 1.0 - (latency - threshold) / (max_ms - threshold)

        passed = score >= 1.0
        details = (
            f"latency={latency:.1f}ms, threshold={threshold:.1f}ms, "
            f"max={max_ms:.1f}ms, score={score:.4f}"
        )
        return MetricResult(name=self.name, score=score, passed=passed, details=details)
