"""Runner engine — orchestrates agent calls and metric evaluation."""
from __future__ import annotations

import asyncio
import inspect
from typing import Awaitable, Callable

from agenteval.core.config import EvalConfig
from agenteval.core.models import (
    AgentResponse,
    EvalResult,
    MetricResult,
    TestCase,
    TestCaseResult,
    TestSuite,
)
from agenteval.metrics.base import BaseMetric


class Runner:
    """Runs a :class:`TestSuite` through an agent and a list of metrics.

    Args:
        agent: A callable that accepts a ``str`` prompt and returns either an
            :class:`AgentResponse` directly or an ``Awaitable[AgentResponse]``.
        suite: The :class:`TestSuite` of test cases to evaluate.
        metrics: List of :class:`~agenteval.metrics.base.BaseMetric` instances.
            Defaults to ``[]`` (no metrics applied) when an explicit empty list is
            provided.  Pass ``None`` to use the default built-in non-LLM metrics
            (not yet implemented; treated as ``[]`` for now).
        config: Optional :class:`EvalConfig`; uses defaults when ``None``.
    """

    def __init__(
        self,
        agent: Callable[[str], AgentResponse] | Callable[[str], Awaitable[AgentResponse]],
        suite: TestSuite,
        metrics: list[BaseMetric] | None = None,
        config: EvalConfig | None = None,
    ) -> None:
        self._agent = agent
        self._suite = suite
        self._metrics: list[BaseMetric] = metrics if metrics is not None else []
        self._config: EvalConfig = config or EvalConfig()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self) -> EvalResult:
        """Synchronous wrapper around :meth:`arun`."""
        return asyncio.run(self.arun())

    async def arun(self) -> EvalResult:
        """Async evaluation loop over all cases in the suite."""
        case_results: list[TestCaseResult] = []

        for test_case in self._suite.cases:
            response = await self._call_agent(test_case.input)
            metric_results = await self._run_metrics(test_case, response)
            case_results.append(
                TestCaseResult(
                    test_case=test_case,
                    agent_response=response,
                    metric_results=metric_results,
                )
            )

        return EvalResult(suite_name=self._suite.name, case_results=case_results)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    async def _call_agent(self, prompt: str) -> AgentResponse:
        """Invoke the agent, normalising sync/async and catching exceptions."""
        try:
            if inspect.iscoroutinefunction(self._agent):
                response = await self._agent(prompt)
            else:
                response = await asyncio.to_thread(self._agent, prompt)
            return response
        except Exception as exc:  # noqa: BLE001
            return AgentResponse(
                output="",
                tool_calls=[],
                latency_ms=0.0,
                raw={"error": str(exc)},
            )

    async def _run_metrics(
        self, test_case: TestCase, response: AgentResponse
    ) -> dict[str, MetricResult]:
        """Run every metric and return a mapping of metric name → result."""
        results: dict[str, MetricResult] = {}
        for metric in self._metrics:
            try:
                result = await metric.evaluate(test_case, response)
            except Exception as exc:  # noqa: BLE001
                result = MetricResult(
                    name=metric.name,
                    score=None,
                    passed=None,
                    details="",
                    error=str(exc),
                )
            results[metric.name] = result
        return results
