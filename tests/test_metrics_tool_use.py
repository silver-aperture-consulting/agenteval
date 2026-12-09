"""Tests for ToolUseMetric."""

from __future__ import annotations

import pytest

from agenteval.core.models import AgentResponse, TestCase, ToolCall
from agenteval.metrics.tool_use import ToolUseMetric


def _resp(*tool_names: str) -> AgentResponse:
    return AgentResponse(
        output="done",
        latency_ms=100,
        tool_calls=[ToolCall(name=n, arguments={}) for n in tool_names],
    )


@pytest.mark.asyncio
async def test_tool_use_exact_match() -> None:
    tc = TestCase(input="x", expected_tools=["lookup_order", "initiate_return"])
    resp = _resp("lookup_order", "initiate_return")
    r = await ToolUseMetric().evaluate(tc, resp)
    assert r.score == 1.0
    assert r.passed is True


@pytest.mark.asyncio
async def test_tool_use_no_expected_tools_skips() -> None:
    tc = TestCase(input="x", expected_tools=[])
    resp = _resp("some_tool")
    r = await ToolUseMetric().evaluate(tc, resp)
    assert r.score is None
    assert r.passed is None


@pytest.mark.asyncio
async def test_tool_use_wrong_tools() -> None:
    tc = TestCase(input="x", expected_tools=["lookup_order"])
    resp = _resp("wrong_tool")
    r = await ToolUseMetric().evaluate(tc, resp)
    assert r.score == 0.0
    assert r.passed is False


@pytest.mark.asyncio
async def test_tool_use_partial_match() -> None:
    # expected={A, B}, actual={A, C} → intersection={A}, union={A,B,C} → 1/3
    tc = TestCase(input="x", expected_tools=["tool_a", "tool_b"])
    resp = _resp("tool_a", "tool_c")
    r = await ToolUseMetric().evaluate(tc, resp)
    assert r.score is not None
    assert abs(r.score - 1 / 3) < 1e-9
    assert r.passed is False


@pytest.mark.asyncio
async def test_tool_use_extra_tools_called() -> None:
    # expected={A}, actual={A,B} → intersection={A}, union={A,B} → 0.5
    tc = TestCase(input="x", expected_tools=["tool_a"])
    resp = _resp("tool_a", "tool_b")
    r = await ToolUseMetric().evaluate(tc, resp)
    assert r.score is not None
    assert abs(r.score - 0.5) < 1e-9
    assert r.passed is False


@pytest.mark.asyncio
async def test_tool_use_no_tools_called() -> None:
    tc = TestCase(input="x", expected_tools=["lookup_order"])
    resp = _resp()
    r = await ToolUseMetric().evaluate(tc, resp)
    assert r.score == 0.0
    assert r.passed is False


@pytest.mark.asyncio
async def test_tool_use_duplicate_calls_treated_as_set() -> None:
    # Duplicates in actual calls should not inflate score
    tc = TestCase(input="x", expected_tools=["tool_a"])
    resp = _resp("tool_a", "tool_a", "tool_a")
    r = await ToolUseMetric().evaluate(tc, resp)
    assert r.score == 1.0
    assert r.passed is True


@pytest.mark.asyncio
async def test_tool_use_metric_name() -> None:
    assert ToolUseMetric().name == "tool_use"


@pytest.mark.asyncio
async def test_tool_use_result_has_details() -> None:
    tc = TestCase(input="x", expected_tools=["tool_a"])
    resp = _resp("tool_a")
    r = await ToolUseMetric().evaluate(tc, resp)
    assert "expected" in r.details
    assert r.error is None
