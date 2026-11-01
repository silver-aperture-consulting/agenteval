"""CompletenessMetric: scores how many expected topics appear in the response."""
from __future__ import annotations

from agenteval.core.models import AgentResponse, MetricResult, TestCase
from agenteval.metrics.base import BaseMetric


class CompletenessMetric(BaseMetric):
    """Evaluates whether the agent response covers all expected topics.

    Each topic in ``test_case.expected_topics`` is checked via case-insensitive
    substring match against ``response.output``. The score is the fraction of
    topics found.

    Skips (returns ``score=None, passed=None``) when ``test_case.expected_topics``
    is empty.
    """

    @property
    def name(self) -> str:
        return "completeness"

    async def evaluate(self, test_case: TestCase, response: AgentResponse) -> MetricResult:
        if not test_case.expected_topics:
            return MetricResult(
                name=self.name,
                score=None,
                passed=None,
                details="no expected_topics defined; skipping",
            )

        output_lower = response.output.lower()
        found = [t for t in test_case.expected_topics if t.lower() in output_lower]
        score = len(found) / len(test_case.expected_topics)
        passed = score == 1.0

        missing = [t for t in test_case.expected_topics if t not in found]
        details = (
            f"found={found}, "
            f"missing={missing}, "
            f"score={score:.4f}"
        )
        return MetricResult(name=self.name, score=score, passed=passed, details=details)
