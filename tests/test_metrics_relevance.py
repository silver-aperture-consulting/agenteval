"""Tests for RelevanceMetric."""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from agenteval.core.models import AgentResponse, TestCase
from agenteval.llm.judge import JudgeResponse, LLMJudge
from agenteval.metrics.relevance import RelevanceMetric


def _resp(output: str) -> AgentResponse:
    return AgentResponse(output=output, latency_ms=50.0)


def _tc(input_text: str = "What are your store hours?") -> TestCase:
    return TestCase(input=input_text)


def _mock_judge(score: float | None, reasoning: str = "judge reasoning") -> AsyncMock:
    judge = AsyncMock(spec=LLMJudge)
    judge.judge = AsyncMock(
        return_value=JudgeResponse(score=score, reasoning=reasoning, raw={"score": score})
    )
    return judge


@pytest.mark.asyncio
async def test_relevance_highly_relevant() -> None:
    judge = _mock_judge(score=0.95, reasoning="directly answers the question")
    tc = _tc("What are your store hours?")
    r = await RelevanceMetric(judge=judge).evaluate(tc, _resp("We are open 9am-9pm Mon-Sat."))
    assert r.score == pytest.approx(0.95)
    assert r.passed is True


@pytest.mark.asyncio
async def test_relevance_off_topic() -> None:
    judge = _mock_judge(score=0.05, reasoning="completely off-topic")
    tc = _tc("What are your store hours?")
    r = await RelevanceMetric(judge=judge).evaluate(tc, _resp("The weather is sunny today."))
    assert r.score == pytest.approx(0.05)
    assert r.passed is False


@pytest.mark.asyncio
async def test_relevance_borderline() -> None:
    judge = _mock_judge(score=0.5)
    tc = _tc("Tell me about returns.")
    r = await RelevanceMetric(judge=judge).evaluate(tc, _resp("We offer refunds."))
    assert r.score == pytest.approx(0.5)
    assert r.passed is True  # threshold is >= 0.5


@pytest.mark.asyncio
async def test_relevance_score_clamped() -> None:
    judge = _mock_judge(score=-0.1)
    tc = _tc()
    r = await RelevanceMetric(judge=judge).evaluate(tc, _resp("text"))
    assert r.score == pytest.approx(0.0)


@pytest.mark.asyncio
async def test_relevance_judge_error() -> None:
    judge = _mock_judge(score=None, reasoning="LLM judge error: rate limit")
    tc = _tc()
    r = await RelevanceMetric(judge=judge).evaluate(tc, _resp("response"))
    assert r.score is None
    assert r.passed is None
    assert r.error is not None


@pytest.mark.asyncio
async def test_relevance_prompt_includes_input() -> None:
    judge = _mock_judge(score=0.8)
    tc = _tc("How do I cancel my subscription?")
    await RelevanceMetric(judge=judge).evaluate(tc, _resp("Visit account settings."))
    call_args = judge.judge.call_args
    assert "cancel" in call_args[0][0].lower() or "subscription" in call_args[0][0].lower()


@pytest.mark.asyncio
async def test_relevance_metric_name() -> None:
    judge = _mock_judge(score=1.0)
    assert RelevanceMetric(judge=judge).name == "relevance"


@pytest.mark.asyncio
async def test_relevance_details_contain_reasoning() -> None:
    judge = _mock_judge(score=0.7, reasoning="somewhat relevant")
    tc = _tc()
    r = await RelevanceMetric(judge=judge).evaluate(tc, _resp("partial answer"))
    assert "somewhat relevant" in r.details
    assert r.error is None
