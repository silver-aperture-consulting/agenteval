"""BaseMetric abstract class for agenteval metrics."""

from __future__ import annotations

from abc import ABC, abstractmethod

from agenteval.core.models import AgentResponse, MetricResult, TestCase


class BaseMetric(ABC):
    """Abstract base class for all evaluation metrics.

    Subclasses must implement the ``name`` property and the ``evaluate`` coroutine.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique identifier for this metric."""

    @abstractmethod
    async def evaluate(self, test_case: TestCase, response: AgentResponse) -> MetricResult:
        """Evaluate the agent response for the given test case.

        Args:
            test_case: The test case being evaluated.
            response: The agent's response to evaluate.

        Returns:
            A :class:`MetricResult` with the outcome of the evaluation.
        """
