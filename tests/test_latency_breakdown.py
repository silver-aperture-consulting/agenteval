"""Tests for Enhancement 3: Latency Breakdown by Component — 17 tests."""

from __future__ import annotations

import pytest

from agenteval.core.models import AgentResponse, TestCase
from agenteval.metrics.latency_breakdown import LatencyBreakdown, LatencyBreakdownMetric

# ===========================================================================
# LatencyBreakdown model tests (7)
# ===========================================================================


class TestLatencyBreakdownModel:
    def test_creation(self) -> None:
        lb = LatencyBreakdown(
            total_ms=1000.0,
            prompt_construction_ms=100.0,
            model_inference_ms=700.0,
            tool_execution_ms=100.0,
            response_parsing_ms=50.0,
            overhead_ms=50.0,
        )
        assert lb.total_ms == 1000.0
        assert lb.model_inference_ms == 700.0

    def test_bottleneck_inference(self) -> None:
        lb = LatencyBreakdown(
            total_ms=1000.0,
            model_inference_ms=800.0,
        )
        assert lb.bottleneck == "model_inference"

    def test_bottleneck_tools(self) -> None:
        lb = LatencyBreakdown(
            total_ms=1000.0,
            tool_execution_ms=600.0,
            model_inference_ms=200.0,
        )
        assert lb.bottleneck == "tool_execution"

    def test_component_percentages(self) -> None:
        lb = LatencyBreakdown(
            total_ms=1000.0,
            model_inference_ms=500.0,
            tool_execution_ms=500.0,
        )
        pct = lb.component_percentages
        assert pct["model_inference"] == pytest.approx(50.0)
        assert pct["tool_execution"] == pytest.approx(50.0)
        assert pct["prompt_construction"] == pytest.approx(0.0)

    def test_component_percentages_zero_total(self) -> None:
        lb = LatencyBreakdown(total_ms=0.0)
        pct = lb.component_percentages
        assert all(v == 0.0 for v in pct.values())

    def test_from_response_with_timing(self) -> None:
        resp = AgentResponse(
            output="x",
            latency_ms=1000.0,
            raw={
                "timing": {
                    "prompt_construction_ms": 100.0,
                    "model_inference_ms": 700.0,
                    "tool_execution_ms": 100.0,
                    "response_parsing_ms": 50.0,
                },
            },
        )
        lb = LatencyBreakdown.from_response(resp)
        assert lb.total_ms == 1000.0
        assert lb.model_inference_ms == pytest.approx(700.0)
        assert lb.overhead_ms == pytest.approx(50.0)

    def test_from_response_no_timing(self) -> None:
        resp = AgentResponse(output="x", latency_ms=500.0)
        lb = LatencyBreakdown.from_response(resp)
        assert lb.total_ms == 500.0
        assert lb.overhead_ms == pytest.approx(500.0)
        assert lb.model_inference_ms == 0.0


# ===========================================================================
# LatencyBreakdownMetric tests (6)
# ===========================================================================


class TestLatencyBreakdownMetric:
    @pytest.fixture
    def metric(self) -> LatencyBreakdownMetric:
        return LatencyBreakdownMetric(threshold_ms=5000.0)

    @pytest.mark.asyncio
    async def test_high_inference_fraction(self, metric: LatencyBreakdownMetric) -> None:
        tc = TestCase(input="test")
        resp = AgentResponse(
            output="result",
            latency_ms=1000.0,
            raw={"timing": {"model_inference_ms": 900.0}},
        )
        result = await metric.evaluate(tc, resp)
        assert result.score is not None
        assert result.score > 0.9

    @pytest.mark.asyncio
    async def test_high_overhead(self, metric: LatencyBreakdownMetric) -> None:
        tc = TestCase(input="test")
        resp = AgentResponse(
            output="result",
            latency_ms=1000.0,
            raw={"timing": {"model_inference_ms": 100.0}},
        )
        result = await metric.evaluate(tc, resp)
        assert result.score is not None
        assert result.score < 0.5

    @pytest.mark.asyncio
    async def test_zero_latency(self, metric: LatencyBreakdownMetric) -> None:
        tc = TestCase(input="test")
        resp = AgentResponse(output="result", latency_ms=0.0)
        result = await metric.evaluate(tc, resp)
        assert result.score == pytest.approx(1.0)

    @pytest.mark.asyncio
    async def test_pass_under_threshold(self, metric: LatencyBreakdownMetric) -> None:
        tc = TestCase(input="test")
        resp = AgentResponse(
            output="result",
            latency_ms=3000.0,
            raw={"timing": {"model_inference_ms": 2500.0}},
        )
        result = await metric.evaluate(tc, resp)
        assert result.passed is True

    @pytest.mark.asyncio
    async def test_fail_over_threshold(self, metric: LatencyBreakdownMetric) -> None:
        tc = TestCase(input="test")
        resp = AgentResponse(
            output="result",
            latency_ms=6000.0,
            raw={"timing": {"model_inference_ms": 5000.0}},
        )
        result = await metric.evaluate(tc, resp)
        assert result.passed is False

    @pytest.mark.asyncio
    async def test_component_threshold_violation(self) -> None:
        metric = LatencyBreakdownMetric(
            threshold_ms=10000.0,
            component_thresholds={"tool_execution": 500.0},
        )
        tc = TestCase(input="test")
        resp = AgentResponse(
            output="result",
            latency_ms=2000.0,
            raw={"timing": {"tool_execution_ms": 1000.0, "model_inference_ms": 800.0}},
        )
        result = await metric.evaluate(tc, resp)
        assert result.passed is False
        assert "violations" in result.details


# ===========================================================================
# Edge case tests (4)
# ===========================================================================


class TestLatencyBreakdownEdgeCases:
    def test_missing_timing_dict(self) -> None:
        resp = AgentResponse(output="x", latency_ms=100.0, raw={"other": "data"})
        lb = LatencyBreakdown.from_response(resp)
        assert lb.overhead_ms == pytest.approx(100.0)

    def test_partial_timing(self) -> None:
        resp = AgentResponse(
            output="x",
            latency_ms=1000.0,
            raw={"timing": {"model_inference_ms": 600.0}},
        )
        lb = LatencyBreakdown.from_response(resp)
        assert lb.model_inference_ms == pytest.approx(600.0)
        assert lb.overhead_ms == pytest.approx(400.0)

    def test_overhead_clamped_to_zero(self) -> None:
        # Components sum to more than total (unusual but handle gracefully)
        resp = AgentResponse(
            output="x",
            latency_ms=100.0,
            raw={
                "timing": {
                    "model_inference_ms": 80.0,
                    "tool_execution_ms": 50.0,
                },
            },
        )
        lb = LatencyBreakdown.from_response(resp)
        assert lb.overhead_ms == pytest.approx(0.0)

    def test_all_zeros(self) -> None:
        lb = LatencyBreakdown(total_ms=0.0)
        assert lb.bottleneck is not None  # Should not crash
        pct = lb.component_percentages
        assert sum(pct.values()) == pytest.approx(0.0)
