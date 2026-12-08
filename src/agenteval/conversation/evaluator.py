"""ConversationEvaluator: evaluate multi-turn conversations against metrics."""
from __future__ import annotations

from agenteval.conversation.metrics import (
    ConsistencyMetric,
    ConversationMetric,
    ErrorRecoveryMetric,
    GoalCompletionMetric,
    TopicDriftMetric,
    TurnEfficiencyMetric,
)
from agenteval.conversation.models import ConversationResult, ConversationTestCase


def _default_metrics() -> list[ConversationMetric]:
    return [
        GoalCompletionMetric(),
        TurnEfficiencyMetric(),
        TopicDriftMetric(),
        ErrorRecoveryMetric(),
        ConsistencyMetric(),
    ]


class ConversationEvaluator:
    """Evaluate multi-turn conversations against a set of metrics.

    Args:
        metrics: List of ConversationMetric instances. If None, uses all
                 built-in conversation metrics.
    """

    def __init__(
        self,
        metrics: list[ConversationMetric] | None = None,
    ) -> None:
        self._metrics = metrics if metrics is not None else _default_metrics()

    async def evaluate(self, test_case: ConversationTestCase) -> ConversationResult:
        """Evaluate a single conversation test case."""
        metric_results = {}
        scored_values: list[float] = []

        for metric in self._metrics:
            result = await metric.evaluate(test_case)
            metric_results[metric.name] = result
            if result.score is not None:
                scored_values.append(result.score)

        overall_score = (
            sum(scored_values) / len(scored_values) if scored_values else None
        )

        passed = all(
            mr.passed is not False for mr in metric_results.values()
        )

        return ConversationResult(
            test_case=test_case,
            metric_results=metric_results,
            overall_score=overall_score,
            passed=passed,
        )

    async def evaluate_batch(
        self, test_cases: list[ConversationTestCase]
    ) -> list[ConversationResult]:
        """Evaluate multiple conversation test cases."""
        return [await self.evaluate(tc) for tc in test_cases]
