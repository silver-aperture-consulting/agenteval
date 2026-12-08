"""Tool-use specific metrics implementing BaseMetric."""
from __future__ import annotations

from agenteval.core.models import AgentResponse, MetricResult, TestCase
from agenteval.metrics.base import BaseMetric
from agenteval.tools.models import ExpectedSequence, ToolCallTrace, ToolTrace
from agenteval.tools.sequence import SequenceAnalyzer


class ToolSequenceMetric(BaseMetric):
    """Evaluates tool call sequence correctness.

    Requires test_case.metadata["expected_sequence"] to be a dict
    matching ExpectedSequence fields.

    Score formula:
        base = 1.0
        base -= 0.3 * (missing_count / required_count)
        base -= 0.2 if order violated
        base -= 0.3 * (forbidden_count / total_calls)
        base -= 0.2 * (1 - efficiency_score)
        return max(0.0, base)
    """

    @property
    def name(self) -> str:
        return "tool_sequence"

    async def evaluate(self, test_case: TestCase, response: AgentResponse) -> MetricResult:
        seq_data = test_case.metadata.get("expected_sequence")
        if seq_data is None:
            return MetricResult(
                name=self.name,
                score=None,
                passed=None,
                details="No expected_sequence in test_case.metadata",
            )

        expected = ExpectedSequence(**seq_data)

        # Build ToolTrace from response tool_calls
        trace_calls = [
            ToolCallTrace(name=tc.name, arguments=tc.arguments)
            for tc in response.tool_calls
        ]
        trace = ToolTrace(calls=trace_calls)

        analyzer = SequenceAnalyzer()
        result = analyzer.analyze(trace, expected)

        base = 1.0
        required_count = len(expected.required_calls)
        if required_count > 0:
            base -= 0.3 * (len(result.missing_calls) / required_count)
        if not result.correct_order:
            base -= 0.2
        if result.total_calls > 0:
            base -= 0.3 * (len(result.forbidden_calls_made) / result.total_calls)
        base -= 0.2 * (1.0 - result.efficiency_score)

        score = max(0.0, min(1.0, base))

        return MetricResult(
            name=self.name,
            score=score,
            passed=result.correct_tools_called and result.correct_order,
            details=result.details,
        )


class ToolEfficiencyMetric(BaseMetric):
    """Measures redundant/unnecessary tool calls.

    Detects duplicate calls (same tool + same arguments).
    Score: 1.0 = no duplicates, 0.0 = every call is a duplicate.
    """

    @property
    def name(self) -> str:
        return "tool_efficiency"

    async def evaluate(self, test_case: TestCase, response: AgentResponse) -> MetricResult:
        if not response.tool_calls:
            return MetricResult(
                name=self.name,
                score=1.0,
                passed=True,
                details="No tool calls made",
            )

        # Detect duplicates by (name, sorted arguments)
        seen: set[str] = set()
        duplicates = 0
        for tc in response.tool_calls:
            key = f"{tc.name}:{sorted(tc.arguments.items())}"
            if key in seen:
                duplicates += 1
            else:
                seen.add(key)

        total = len(response.tool_calls)
        unique = total - duplicates
        score = unique / total

        return MetricResult(
            name=self.name,
            score=score,
            passed=score >= 0.5,
            details=f"{unique}/{total} unique calls, {duplicates} duplicates",
        )
