"""Runner engine — orchestrates agent calls and metric evaluation."""
from __future__ import annotations

import asyncio
import inspect
import time
from collections.abc import Callable
from typing import Any

from agenteval.core.config import EvalConfig
from agenteval.core.models import (
    AgentResponse,
    EvalResult,
    MetricResult,
    TestCase,
    TestCaseResult,
    TestSuite,
    TokenUsage,
    ToolCall,
)
from agenteval.metrics.base import BaseMetric


def _default_metrics() -> list[BaseMetric]:
    """Return a fresh copy of the DEFAULT_METRICS list.

    Imported lazily to avoid circular imports at module load time.
    """
    from agenteval.metrics import DEFAULT_METRICS

    return list(DEFAULT_METRICS)


def _normalise_response(result: Any, latency_ms: float) -> AgentResponse:
    """Normalise an agent return value into an AgentResponse.

    Supports:
    - ``AgentResponse`` — returned as-is (latency re-measured).
    - ``str`` — wrapped as ``AgentResponse(output=result, ...)``.
    - ``dict`` — keys mapped to AgentResponse fields (same logic as CustomAdapter).
    - Anything else — coerced to ``str``.
    """
    if isinstance(result, AgentResponse):
        return AgentResponse(
            output=result.output,
            tool_calls=result.tool_calls,
            tokens_used=result.tokens_used,
            latency_ms=latency_ms,
            raw=result.raw,
        )

    if isinstance(result, str):
        return AgentResponse(output=result, tool_calls=[], latency_ms=latency_ms, raw=None)

    if isinstance(result, dict):
        output: str = result.get("output", "")
        raw_tc = result.get("tool_calls", [])
        tool_calls: list[ToolCall] = []
        for item in raw_tc or []:
            if isinstance(item, ToolCall):
                tool_calls.append(item)
            elif isinstance(item, dict):
                tool_calls.append(
                    ToolCall(name=item["name"], arguments=item.get("arguments", {}))
                )
        tokens_raw = result.get("tokens_used")
        tokens_used: TokenUsage | None = None
        if isinstance(tokens_raw, TokenUsage):
            tokens_used = tokens_raw
        elif isinstance(tokens_raw, dict):
            tokens_used = TokenUsage(
                prompt_tokens=tokens_raw["prompt_tokens"],
                completion_tokens=tokens_raw["completion_tokens"],
                total_tokens=tokens_raw["total_tokens"],
            )
        return AgentResponse(
            output=output,
            tool_calls=tool_calls,
            tokens_used=tokens_used,
            latency_ms=latency_ms,
            raw=result.get("raw"),
        )

    # Fallback: coerce to string
    return AgentResponse(output=str(result), tool_calls=[], latency_ms=latency_ms, raw=None)


class Runner:
    """Runs a :class:`TestSuite` through an agent and a list of metrics.

    Args:
        agent: A callable that accepts a ``str`` prompt and returns an
            :class:`AgentResponse`, a plain ``str``, a ``dict``, or an
            ``Awaitable`` of any of those types.
        suite: The :class:`TestSuite` of test cases to evaluate.
        metrics: List of :class:`~agenteval.metrics.base.BaseMetric` instances.
            Defaults to an explicit empty list ``[]`` (no metrics applied) when
            provided.  Pass ``None`` to use :data:`~agenteval.metrics.DEFAULT_METRICS`
            (non-LLM metrics: completeness, cost, latency, safety, tool_use).
        config: Optional :class:`EvalConfig`; uses defaults when ``None``.
    """

    def __init__(
        self,
        agent: Callable[..., Any],
        suite: TestSuite,
        metrics: list[BaseMetric] | None = None,
        config: EvalConfig | None = None,
    ) -> None:
        self._agent = agent
        self._suite = suite
        self._metrics: list[BaseMetric] = metrics if metrics is not None else _default_metrics()
        self._config: EvalConfig = config or EvalConfig()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self) -> EvalResult:
        """Synchronous wrapper around :meth:`arun`.

        Safe to call from inside an already-running event loop (e.g. Jupyter,
        FastAPI) — falls back to a thread-based approach when ``asyncio.run()``
        would raise ``RuntimeError``.
        """
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop is not None:
            # Already in an async context — run in a new thread so we get a
            # fresh event loop that won't conflict with the outer one.
            import concurrent.futures

            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                return pool.submit(asyncio.run, self.arun()).result()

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
        """Invoke the agent, normalising sync/async, return types, and catching exceptions."""
        try:
            _is_async = inspect.iscoroutinefunction(self._agent)
            if not _is_async and callable(self._agent):
                # Check if the __call__ method on the class is a coroutine
                call_method = type(self._agent).__dict__.get("__call__")
                if call_method is not None:
                    _is_async = inspect.iscoroutinefunction(call_method)
            start = time.perf_counter()
            if _is_async:
                result = await self._agent(prompt)
            else:
                result = await asyncio.to_thread(self._agent, prompt)
            latency_ms = (time.perf_counter() - start) * 1_000
            return _normalise_response(result, latency_ms)
        except Exception as exc:  # noqa: BLE001 — catch-all for arbitrary user agent callables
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
            except Exception as exc:  # noqa: BLE001 — graceful degradation for any metric failure
                result = MetricResult(
                    name=metric.name,
                    score=None,
                    passed=None,
                    details="",
                    error=str(exc),
                )
            results[metric.name] = result
        return results
