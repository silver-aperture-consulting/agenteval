"""Tests for LatencyMetric."""

from __future__ import annotations

import pytest

from agenteval.core.models import AgentResponse, TestCase
from agenteval.metrics.latency import LatencyMetric

TC = TestCase(input="hello")


def _resp(latency_ms: float) -> AgentResponse:
    return AgentResponse(output="ok", latency_ms=latency_ms)


@pytest.mark.asyncio
async def test_latency_under_threshold() -> None:
    m = LatencyMetric(threshold_ms=1000)
    r = await m.evaluate(TC, _resp(500))
    assert r.score == 1.0
    assert r.passed is True


@pytest.mark.asyncio
async def test_latency_at_threshold() -> None:
    m = LatencyMetric(threshold_ms=1000)
    r = await m.evaluate(TC, _resp(1000))
    assert r.score == 1.0
    assert r.passed is True


@pytest.mark.asyncio
async def test_latency_midpoint_decay() -> None:
    # At 2x threshold (halfway between threshold and 3x), score should be ~0.5
    m = LatencyMetric(threshold_ms=1000)
    r = await m.evaluate(TC, _resp(2000))
    assert r.score is not None
    assert abs(r.score - 0.5) < 1e-9
    assert r.passed is False


@pytest.mark.asyncio
async def test_latency_at_3x_threshold() -> None:
    m = LatencyMetric(threshold_ms=1000)
    r = await m.evaluate(TC, _resp(3000))
    assert r.score == 0.0
    assert r.passed is False


@pytest.mark.asyncio
async def test_latency_over_3x_threshold() -> None:
    m = LatencyMetric(threshold_ms=1000)
    r = await m.evaluate(TC, _resp(9999))
    assert r.score == 0.0
    assert r.passed is False


@pytest.mark.asyncio
async def test_latency_default_threshold() -> None:
    m = LatencyMetric()
    r = await m.evaluate(TC, _resp(4999))
    assert r.score == 1.0
    assert r.passed is True


@pytest.mark.asyncio
async def test_latency_metric_name() -> None:
    assert LatencyMetric().name == "latency"


@pytest.mark.asyncio
async def test_latency_result_has_details() -> None:
    m = LatencyMetric(threshold_ms=1000)
    r = await m.evaluate(TC, _resp(500))
    assert "latency" in r.details
    assert r.error is None
