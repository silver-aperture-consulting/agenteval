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

    Note: Unlike :class:`~agenteval.metrics.accuracy.AccuracyMetric` (which uses
    case-sensitive exact match in ``"exact"`` mode), this metric always performs
    case-insensitive comparisons.
    """

    @property
    def name(self) -> str:
        return "completeness"

    async def evaluate(self, test_case: TestCase, response: AgentResponse) -> MetricResult:
        has_topics = bool(test_case.expected_topics)
        has_contains = test_case.expected_output_contains is not None

        if not has_topics and not has_contains:
            return MetricResult(
                name=self.name,
                score=None,
                passed=None,
                details="no expected_topics or expected_output_contains defined; skipping",
            )

        output_lower = response.output.lower()
        checks_total = 0
        checks_passed = 0
        detail_parts: list[str] = []

        # Check expected_topics
        if has_topics:
            found = [t for t in test_case.expected_topics if t.lower() in output_lower]
            missing = [t for t in test_case.expected_topics if t not in found]
            checks_total += len(test_case.expected_topics)
            checks_passed += len(found)
            detail_parts.append(f"topics_found={found}, topics_missing={missing}")

        # Check expected_output_contains
        if has_contains:
            if test_case.expected_output_contains is None:
                raise ValueError(
                    "expected_output_contains must not be None when has_contains is True"
                )
            contains_match = test_case.expected_output_contains.lower() in output_lower
            checks_total += 1
            checks_passed += 1 if contains_match else 0
            detail_parts.append(
                f"expected_output_contains={test_case.expected_output_contains!r}, "
                f"found={contains_match}"
            )

        score = checks_passed / checks_total if checks_total > 0 else 0.0
        passed = score == 1.0
        detail_parts.append(f"score={score:.4f}")
        details = ", ".join(detail_parts)
        return MetricResult(name=self.name, score=score, passed=passed, details=details)
