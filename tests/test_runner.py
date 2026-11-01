"""Tests for BaseMetric interface and Runner engine."""
from __future__ import annotations

from typing import Callable

import pytest

from agenteval.core.models import AgentResponse, MetricResult, TestSuite
from agenteval.metrics.base import BaseMetric
from agenteval.core.runner import Runner


def make_echo_agent(text: str = "echo") -> Callable:
    """Agent that echoes back a fixed string."""
    def agent(input: str) -> AgentResponse:
        return AgentResponse(output=text, tool_calls=[], latency_ms=50.0)
    return agent


def test_runner_basic():
    suite = TestSuite(name="basic")
    suite.add(input="hello", expected_output="echo")
    runner = Runner(agent=make_echo_agent(), suite=suite, metrics=[])
    result = runner.run()
    assert result.suite_name == "basic"
    assert len(result.case_results) == 1


def test_runner_empty_suite():
    suite = TestSuite(name="empty")
    runner = Runner(agent=make_echo_agent(), suite=suite, metrics=[])
    result = runner.run()
    assert len(result.case_results) == 0
    assert result.overall_grade == "N/A"


def test_runner_agent_exception():
    def bad_agent(input: str) -> AgentResponse:
        raise RuntimeError("agent crashed")
    suite = TestSuite(name="crash")
    suite.add(input="hello", expected_output="world")
    runner = Runner(agent=bad_agent, suite=suite, metrics=[])
    result = runner.run()
    assert len(result.case_results) == 1
    assert result.case_results[0].agent_response.output == ""  # error placeholder
    assert "agent crashed" in result.case_results[0].agent_response.raw["error"]


def test_runner_with_metric():
    class AlwaysPassMetric(BaseMetric):
        @property
        def name(self) -> str:
            return "always_pass"
        async def evaluate(self, tc, resp) -> MetricResult:
            return MetricResult(name="always_pass", score=1.0, passed=True, details="ok")
    suite = TestSuite(name="m")
    suite.add(input="x", expected_output="y")
    runner = Runner(agent=make_echo_agent(), suite=suite, metrics=[AlwaysPassMetric()])
    result = runner.run()
    assert "always_pass" in result.case_results[0].metric_results
    assert result.case_results[0].metric_results["always_pass"].score == 1.0
