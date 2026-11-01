"""Tests for CostMetric."""
from __future__ import annotations

import pytest

from agenteval.core.models import AgentResponse, TestCase, TokenUsage
from agenteval.metrics.cost import CostMetric, DEFAULT_PRICING

TC = TestCase(input="hello")


def _resp(
    model: str | None = None,
    prompt: int = 1000,
    completion: int = 500,
    via_raw: bool = True,
) -> AgentResponse:
    raw = {"model": model} if (model and via_raw) else None
    metadata = {} if via_raw else ({"model": model} if model else {})
    tc_override = TestCase(input="hello", metadata=metadata)
    return AgentResponse(
        output="ok",
        latency_ms=100,
        tokens_used=TokenUsage(
            prompt_tokens=prompt,
            completion_tokens=completion,
            total_tokens=prompt + completion,
        ),
        raw=raw,
    ), tc_override


@pytest.mark.asyncio
async def test_cost_known_model_gpt4o() -> None:
    resp, tc = _resp(model="gpt-4o", prompt=1000, completion=500)
    r = await CostMetric().evaluate(tc, resp)
    assert r.score is not None
    assert r.score > 0
    assert r.error is None
    # 1000 * 2.5e-6 + 500 * 10e-6 = 0.0025 + 0.005 = 0.0075
    assert abs(r.score - 0.0075) < 1e-9


@pytest.mark.asyncio
async def test_cost_known_model_gpt4o_mini() -> None:
    resp, tc = _resp(model="gpt-4o-mini", prompt=1000, completion=500)
    r = await CostMetric().evaluate(tc, resp)
    assert r.score is not None
    assert r.score > 0
    assert r.error is None


@pytest.mark.asyncio
async def test_cost_known_model_claude_3_5_sonnet() -> None:
    resp, tc = _resp(model="claude-3-5-sonnet", prompt=2000, completion=800)
    r = await CostMetric().evaluate(tc, resp)
    assert r.score is not None
    assert r.score > 0
    assert r.error is None


@pytest.mark.asyncio
async def test_cost_known_model_claude_3_haiku() -> None:
    resp, tc = _resp(model="claude-3-haiku", prompt=500, completion=200)
    r = await CostMetric().evaluate(tc, resp)
    assert r.score is not None
    assert r.score > 0
    assert r.error is None


@pytest.mark.asyncio
async def test_cost_unknown_model() -> None:
    resp, tc = _resp(model="my-custom-llm", prompt=100, completion=50)
    r = await CostMetric().evaluate(tc, resp)
    assert r.score is None
    assert r.error is not None
    assert "unknown" in r.error.lower()


@pytest.mark.asyncio
async def test_cost_no_model_key() -> None:
    resp = AgentResponse(
        output="ok",
        latency_ms=100,
        tokens_used=TokenUsage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
        raw=None,
    )
    r = await CostMetric().evaluate(TC, resp)
    assert r.score is None
    assert r.error is not None
    assert "unknown" in r.error.lower()


@pytest.mark.asyncio
async def test_cost_model_from_metadata() -> None:
    tc = TestCase(input="hello", metadata={"model": "gpt-4o-mini"})
    resp = AgentResponse(
        output="ok",
        latency_ms=100,
        tokens_used=TokenUsage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500),
        raw=None,
    )
    r = await CostMetric().evaluate(tc, resp)
    assert r.score is not None
    assert r.score > 0
    assert r.error is None


@pytest.mark.asyncio
async def test_cost_raw_model_takes_priority_over_metadata() -> None:
    tc = TestCase(input="hello", metadata={"model": "gpt-4o"})
    resp = AgentResponse(
        output="ok",
        latency_ms=100,
        tokens_used=TokenUsage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500),
        raw={"model": "gpt-4o-mini"},
    )
    r = await CostMetric().evaluate(tc, resp)
    assert r.score is not None
    # Should use gpt-4o-mini rates
    expected = 1000 * 0.15e-6 + 500 * 0.60e-6
    assert abs(r.score - expected) < 1e-12


@pytest.mark.asyncio
async def test_cost_no_tokens_used() -> None:
    tc = TestCase(input="hello")
    resp = AgentResponse(
        output="ok",
        latency_ms=100,
        tokens_used=None,
        raw={"model": "gpt-4o"},
    )
    r = await CostMetric().evaluate(tc, resp)
    assert r.score is None
    assert r.error is not None


@pytest.mark.asyncio
async def test_cost_custom_pricing() -> None:
    custom = {"my-model": {"prompt": 1e-6, "completion": 2e-6}}
    resp = AgentResponse(
        output="ok",
        latency_ms=100,
        tokens_used=TokenUsage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500),
        raw={"model": "my-model"},
    )
    r = await CostMetric(pricing=custom).evaluate(TC, resp)
    assert r.score is not None
    expected = 1000 * 1e-6 + 500 * 2e-6
    assert abs(r.score - expected) < 1e-12


@pytest.mark.asyncio
async def test_cost_metric_name() -> None:
    assert CostMetric().name == "cost"


@pytest.mark.asyncio
async def test_default_pricing_has_expected_models() -> None:
    for model in ("gpt-4o", "gpt-4o-mini", "claude-3-5-sonnet", "claude-3-haiku"):
        assert model in DEFAULT_PRICING, f"missing model {model!r} in DEFAULT_PRICING"
