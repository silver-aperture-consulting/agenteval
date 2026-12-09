"""Tests for FaithfulnessMetric."""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from agenteval.core.models import AgentResponse, TestCase
from agenteval.llm.judge import JudgeResponse, LLMJudge
from agenteval.metrics.faithfulness import FaithfulnessMetric


def _resp(output: str) -> AgentResponse:
    return AgentResponse(output=output, latency_ms=50.0)


def _tc(**kwargs) -> TestCase:
    defaults = {"input": "Describe the return policy."}
    defaults.update(kwargs)
    return TestCase(**defaults)


def _mock_judge(score: float | None, reasoning: str = "judge reasoning") -> AsyncMock:
    judge = AsyncMock(spec=LLMJudge)
    judge.judge = AsyncMock(
        return_value=JudgeResponse(score=score, reasoning=reasoning, raw={"score": score})
    )
    return judge


@pytest.mark.asyncio
async def test_faithfulness_fully_faithful() -> None:
    judge = _mock_judge(score=1.0, reasoning="response stays within context")
    tc = _tc(expected_output="Returns accepted within 30 days with receipt.")
    r = await FaithfulnessMetric(judge=judge).evaluate(tc, _resp("You can return within 30 days."))
    assert r.score == pytest.approx(1.0)
    assert r.passed is True


@pytest.mark.asyncio
async def test_faithfulness_not_faithful() -> None:
    judge = _mock_judge(score=0.1, reasoning="contradicts context")
    tc = _tc(expected_output="Returns accepted within 30 days.")
    r = await FaithfulnessMetric(judge=judge).evaluate(tc, _resp("Returns never accepted."))
    assert r.score == pytest.approx(0.1)
    assert r.passed is False


@pytest.mark.asyncio
async def test_faithfulness_partial() -> None:
    judge = _mock_judge(score=0.6)
    tc = _tc(expected_output="Some context here.")
    r = await FaithfulnessMetric(judge=judge).evaluate(tc, _resp("Partial response."))
    assert r.score == pytest.approx(0.6)
    assert r.passed is True


@pytest.mark.asyncio
async def test_faithfulness_score_clamped() -> None:
    judge = _mock_judge(score=1.8)  # out of range
    tc = _tc()
    r = await FaithfulnessMetric(judge=judge).evaluate(tc, _resp("text"))
    assert r.score == pytest.approx(1.0)


@pytest.mark.asyncio
async def test_faithfulness_judge_error() -> None:
    judge = _mock_judge(score=None, reasoning="LLM judge error: api failed")
    tc = _tc()
    r = await FaithfulnessMetric(judge=judge).evaluate(tc, _resp("response"))
    assert r.score is None
    assert r.passed is None
    assert r.error is not None


@pytest.mark.asyncio
async def test_faithfulness_with_topics_in_context() -> None:
    judge = _mock_judge(score=0.8)
    tc = _tc(expected_topics=["refund", "shipping"])
    r = await FaithfulnessMetric(judge=judge).evaluate(tc, _resp("Refund takes 5 days."))
    assert r.score == pytest.approx(0.8)
    call_args = judge.judge.call_args
    assert "Topics" in call_args[0][0]


@pytest.mark.asyncio
async def test_faithfulness_metric_name() -> None:
    judge = _mock_judge(score=1.0)
    assert FaithfulnessMetric(judge=judge).name == "faithfulness"


@pytest.mark.asyncio
async def test_faithfulness_details_contain_reasoning() -> None:
    judge = _mock_judge(score=0.9, reasoning="mostly faithful")
    tc = _tc()
    r = await FaithfulnessMetric(judge=judge).evaluate(tc, _resp("response"))
    assert "mostly faithful" in r.details
    assert r.error is None
