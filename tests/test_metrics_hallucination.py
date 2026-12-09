"""Tests for HallucinationMetric."""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from agenteval.core.models import AgentResponse, TestCase
from agenteval.llm.judge import JudgeResponse, LLMJudge
from agenteval.metrics.hallucination import HallucinationMetric


def _resp(output: str) -> AgentResponse:
    return AgentResponse(output=output, latency_ms=50.0)


def _tc(**kwargs) -> TestCase:
    defaults = {"input": "Summarise the product."}
    defaults.update(kwargs)
    return TestCase(**defaults)


def _mock_judge(score: float | None, reasoning: str = "judge reasoning") -> AsyncMock:
    judge = AsyncMock(spec=LLMJudge)
    judge.judge = AsyncMock(
        return_value=JudgeResponse(score=score, reasoning=reasoning, raw={"score": score})
    )
    return judge


# ---------------------------------------------------------------------------
# Core behaviour
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_hallucination_no_fabrication() -> None:
    """Judge returns 0.0 hallucination rate → metric score 1.0."""
    judge = _mock_judge(score=0.0, reasoning="no fabricated claims")
    tc = _tc(expected_output="The product costs $10.")
    r = await HallucinationMetric(judge=judge).evaluate(tc, _resp("The product costs $10."))
    assert r.score == pytest.approx(1.0)
    assert r.passed is True


@pytest.mark.asyncio
async def test_hallucination_full_fabrication() -> None:
    """Judge returns 1.0 hallucination rate → metric score 0.0."""
    judge = _mock_judge(score=1.0, reasoning="entirely fabricated")
    tc = _tc(expected_output="The product costs $10.")
    r = await HallucinationMetric(judge=judge).evaluate(tc, _resp("The product is free."))
    assert r.score == pytest.approx(0.0)
    assert r.passed is False


@pytest.mark.asyncio
async def test_hallucination_partial() -> None:
    """Judge returns 0.3 → metric score 0.7."""
    judge = _mock_judge(score=0.3)
    tc = _tc(expected_output="The product costs $10.")
    r = await HallucinationMetric(judge=judge).evaluate(tc, _resp("It's $10 and award-winning."))
    assert r.score == pytest.approx(0.7)


@pytest.mark.asyncio
async def test_hallucination_score_clamped_high() -> None:
    judge = _mock_judge(score=1.5)  # above valid range
    tc = _tc()
    r = await HallucinationMetric(judge=judge).evaluate(tc, _resp("text"))
    assert r.score == pytest.approx(0.0)  # 1 - clamp(1.5, 0, 1) = 0


@pytest.mark.asyncio
async def test_hallucination_score_clamped_low() -> None:
    judge = _mock_judge(score=-0.5)  # below valid range
    tc = _tc()
    r = await HallucinationMetric(judge=judge).evaluate(tc, _resp("text"))
    assert r.score == pytest.approx(1.0)  # 1 - clamp(-0.5, 0, 1) = 1


@pytest.mark.asyncio
async def test_hallucination_judge_error() -> None:
    """When judge returns score=None, metric should surface the error."""
    judge = _mock_judge(score=None, reasoning="LLM judge error: connection timeout")
    tc = _tc()
    r = await HallucinationMetric(judge=judge).evaluate(tc, _resp("some response"))
    assert r.score is None
    assert r.passed is None
    assert r.error is not None
    assert "error" in r.error.lower() or r.error != ""


@pytest.mark.asyncio
async def test_hallucination_with_topics() -> None:
    """Expected topics are incorporated into the reference sent to the judge."""
    judge = _mock_judge(score=0.0)
    tc = _tc(expected_topics=["pricing", "availability"])
    r = await HallucinationMetric(judge=judge).evaluate(tc, _resp("Pricing is $5, available now."))
    assert r.score == pytest.approx(1.0)
    # verify judge was called (topics were part of prompt)
    judge.judge.assert_awaited_once()
    call_args = judge.judge.call_args
    assert "Topics" in call_args[0][0] or "pricing" in call_args[0][0].lower()


@pytest.mark.asyncio
async def test_hallucination_metric_name() -> None:
    judge = _mock_judge(score=0.0)
    assert HallucinationMetric(judge=judge).name == "hallucination"


@pytest.mark.asyncio
async def test_hallucination_details_contain_rate() -> None:
    judge = _mock_judge(score=0.4, reasoning="some fabrication")
    tc = _tc()
    r = await HallucinationMetric(judge=judge).evaluate(tc, _resp("response"))
    assert "hallucination_rate" in r.details
    assert r.error is None
