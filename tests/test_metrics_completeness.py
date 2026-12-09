"""Tests for CompletenessMetric."""

from __future__ import annotations

import pytest

from agenteval.core.models import AgentResponse, TestCase
from agenteval.metrics.completeness import CompletenessMetric


def _resp(output: str) -> AgentResponse:
    return AgentResponse(output=output, latency_ms=100)


@pytest.mark.asyncio
async def test_completeness_all_topics() -> None:
    tc = TestCase(input="x", expected_topics=["30 days", "receipt required"])
    resp = _resp("Return within 30 days with receipt required.")
    r = await CompletenessMetric().evaluate(tc, resp)
    assert r.score == 1.0
    assert r.passed is True


@pytest.mark.asyncio
async def test_completeness_no_topics_skips() -> None:
    tc = TestCase(input="x", expected_topics=[])
    resp = _resp("some output")
    r = await CompletenessMetric().evaluate(tc, resp)
    assert r.score is None
    assert r.passed is None


@pytest.mark.asyncio
async def test_completeness_partial_topics() -> None:
    tc = TestCase(input="x", expected_topics=["refund policy", "shipping cost", "warranty"])
    resp = _resp("Our refund policy covers all items. Warranty is one year.")
    r = await CompletenessMetric().evaluate(tc, resp)
    assert r.score is not None
    # 2 of 3 found
    assert abs(r.score - 2 / 3) < 1e-9
    assert r.passed is False


@pytest.mark.asyncio
async def test_completeness_no_topics_found() -> None:
    tc = TestCase(input="x", expected_topics=["refund", "warranty"])
    resp = _resp("The weather is nice today.")
    r = await CompletenessMetric().evaluate(tc, resp)
    assert r.score == 0.0
    assert r.passed is False


@pytest.mark.asyncio
async def test_completeness_case_insensitive() -> None:
    tc = TestCase(input="x", expected_topics=["REFUND POLICY"])
    resp = _resp("Our refund policy applies to all orders.")
    r = await CompletenessMetric().evaluate(tc, resp)
    assert r.score == 1.0
    assert r.passed is True


@pytest.mark.asyncio
async def test_completeness_single_topic_found() -> None:
    tc = TestCase(input="x", expected_topics=["cancellation"])
    resp = _resp("You may request a cancellation within 24 hours.")
    r = await CompletenessMetric().evaluate(tc, resp)
    assert r.score == 1.0
    assert r.passed is True


@pytest.mark.asyncio
async def test_completeness_single_topic_missing() -> None:
    tc = TestCase(input="x", expected_topics=["cancellation"])
    resp = _resp("We do not accept returns.")
    r = await CompletenessMetric().evaluate(tc, resp)
    assert r.score == 0.0
    assert r.passed is False


@pytest.mark.asyncio
async def test_completeness_metric_name() -> None:
    assert CompletenessMetric().name == "completeness"


@pytest.mark.asyncio
async def test_completeness_result_has_details() -> None:
    tc = TestCase(input="x", expected_topics=["topic"])
    resp = _resp("This output covers topic thoroughly.")
    r = await CompletenessMetric().evaluate(tc, resp)
    assert "found" in r.details
    assert r.error is None
