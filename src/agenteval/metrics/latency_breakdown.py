"""Latency breakdown by component metric."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from agenteval.core.models import AgentResponse, MetricResult, TestCase
from agenteval.metrics.base import BaseMetric


class LatencyBreakdown(BaseModel):
    """Breakdown of end-to-end latency into components. All values in milliseconds."""

    model_config = ConfigDict(frozen=True)

    total_ms: float
    prompt_construction_ms: float = 0.0
    model_inference_ms: float = 0.0
    tool_execution_ms: float = 0.0
    response_parsing_ms: float = 0.0
    overhead_ms: float = 0.0

    @property
    def bottleneck(self) -> str:
        """Returns the name of the slowest component."""
        components = {
            "prompt_construction": self.prompt_construction_ms,
            "model_inference": self.model_inference_ms,
            "tool_execution": self.tool_execution_ms,
            "response_parsing": self.response_parsing_ms,
            "overhead": self.overhead_ms,
        }
        return max(components, key=lambda k: components[k])

    @property
    def component_percentages(self) -> dict[str, float]:
        """Returns each component as a percentage of total latency."""
        if self.total_ms == 0:
            return {
                "prompt_construction": 0.0,
                "model_inference": 0.0,
                "tool_execution": 0.0,
                "response_parsing": 0.0,
                "overhead": 0.0,
            }
        return {
            "prompt_construction": self.prompt_construction_ms / self.total_ms * 100,
            "model_inference": self.model_inference_ms / self.total_ms * 100,
            "tool_execution": self.tool_execution_ms / self.total_ms * 100,
            "response_parsing": self.response_parsing_ms / self.total_ms * 100,
            "overhead": self.overhead_ms / self.total_ms * 100,
        }

    @classmethod
    def from_response(cls, response: AgentResponse) -> LatencyBreakdown:
        """Extract breakdown from response metadata."""
        timing: dict[str, float] = {}
        if isinstance(response.raw, dict):
            timing = response.raw.get("timing", {})

        prompt = float(timing.get("prompt_construction_ms", 0.0))
        model = float(timing.get("model_inference_ms", 0.0))
        tool = float(timing.get("tool_execution_ms", 0.0))
        parsing = float(timing.get("response_parsing_ms", 0.0))
        known_sum = prompt + model + tool + parsing
        overhead = max(0.0, response.latency_ms - known_sum)

        return cls(
            total_ms=response.latency_ms,
            prompt_construction_ms=prompt,
            model_inference_ms=model,
            tool_execution_ms=tool,
            response_parsing_ms=parsing,
            overhead_ms=overhead,
        )


class LatencyBreakdownMetric(BaseMetric):
    """Breaks down end-to-end latency into components and identifies bottlenecks.

    Score is based on model_inference as a fraction of total latency:
    - Score 1.0: model inference >= 80% of total (healthy)
    - Score decays as non-inference overhead increases
    - Score 0.0: model inference < 20% of total (pathological overhead)
    """

    def __init__(
        self,
        threshold_ms: float = 5000.0,
        component_thresholds: dict[str, float] | None = None,
    ) -> None:
        self._threshold_ms = threshold_ms
        self._component_thresholds = component_thresholds or {}

    @property
    def name(self) -> str:
        return "latency_breakdown"

    async def evaluate(self, test_case: TestCase, response: AgentResponse) -> MetricResult:
        breakdown = LatencyBreakdown.from_response(response)
        bottleneck = breakdown.bottleneck
        percentages = breakdown.component_percentages

        # Score: reward high model_inference fraction
        if breakdown.total_ms == 0:
            score = 1.0
        else:
            inference_fraction = breakdown.model_inference_ms / breakdown.total_ms
            score = min(1.0, inference_fraction / 0.8)

        passed = breakdown.total_ms <= self._threshold_ms

        # Check component thresholds
        component_violations: list[str] = []
        for comp, thresh in self._component_thresholds.items():
            actual = getattr(breakdown, f"{comp}_ms", 0.0)
            if actual > thresh:
                component_violations.append(f"{comp}={actual:.1f}ms > {thresh:.1f}ms")
                passed = False

        details = (
            f"total={breakdown.total_ms:.1f}ms, "
            f"bottleneck={bottleneck} ({percentages[bottleneck]:.1f}%), "
            f"inference={breakdown.model_inference_ms:.1f}ms, "
            f"tools={breakdown.tool_execution_ms:.1f}ms"
        )
        if component_violations:
            details += f", violations: {component_violations}"

        return MetricResult(name=self.name, score=score, passed=passed, details=details)
