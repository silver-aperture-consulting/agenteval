"""Tests for CoherenceMetric."""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from agenteval.core.models import AgentResponse, TestCase
from agenteval.llm.judge import JudgeResponse, LLMJudge
from agenteval.metrics.coherence import CoherenceMetric


def _resp(output: str) -> AgentResponse:
    return AgentResponse(output=output, latency_ms=50.0)


def _tc(input_text: str = "Explain how compound interest works.") -> TestCase:
    return TestCase(input=input_text)


def _mock_judge(score: float | None, reasoning: str = "judge reasoning") -> AsyncMock:
    judge = AsyncMock(spec=LLMJudge)
    judge.judge = AsyncMock(
        return_value=JudgeResponse(score=score, reasoning=reasoning, raw={"score": score})
    )
    return judge


@pytest.mark.asyncio
async def test_coherence_high_coherence() -> None:
    judge = _mock_judge(score=0.92, reasoning="well-structured logical flow")
    tc = _tc()
    r = await CoherenceMetric(judge=judge).evaluate(
        tc, _resp("Compound interest builds on itself each period, growing exponentially.")
    )
    assert r.score == pytest.approx(0.92)
    assert r.passed is True


@pytest.mark.asyncio
async def test_coherence_incoherent_response() -> None:
    judge = _mock_judge(score=0.1, reasoning="self-contradictory")
    tc = _tc()
    r = await CoherenceMetric(judge=judge).evaluate(
        tc, _resp("Interest grows forever. Interest never grows. Both are true.")
    )
    assert r.score == pytest.approx(0.1)
    assert r.passed is False


@pytest.mark.asyncio
async def test_coherence_moderate() -> None:
    judge = _mock_judge(score=0.65)
    tc = _tc("Describe recursion.")
    r = await CoherenceMetric(judge=judge).evaluate(tc, _resp("Recursion calls itself."))
    assert r.score == pytest.approx(0.65)
    assert r.passed is True  # threshold is >= 0.5


@pytest.mark.asyncio
async def test_coherence_score_clamped_high() -> None:
    judge = _mock_judge(score=2.0)
    tc = _tc()
    r = await CoherenceMetric(judge=judge).evaluate(tc, _resp("text"))
    assert r.score == pytest.approx(1.0)


@pytest.mark.asyncio
async def test_coherence_score_clamped_low() -> None:
    judge = _mock_judge(score=-1.0)
    tc = _tc()
    r = await CoherenceMetric(judge=judge).evaluate(tc, _resp("text"))
    assert r.score == pytest.approx(0.0)


@pytest.mark.asyncio
async def test_coherence_judge_error() -> None:
    judge = _mock_judge(score=None, reasoning="LLM judge error: model unavailable")
    tc = _tc()
    r = await CoherenceMetric(judge=judge).evaluate(tc, _resp("response"))
    assert r.score is None
    assert r.passed is None
    assert r.error is not None


@pytest.mark.asyncio
async def test_coherence_prompt_includes_input_and_response() -> None:
    judge = _mock_judge(score=0.8)
    tc = _tc("What is a black hole?")
    await CoherenceMetric(judge=judge).evaluate(tc, _resp("A region where gravity is extreme."))
    call_args = judge.judge.call_args
    prompt = call_args[0][0]
    assert "black hole" in prompt.lower()
    assert "gravity" in prompt.lower()


@pytest.mark.asyncio
async def test_coherence_metric_name() -> None:
    judge = _mock_judge(score=1.0)
    assert CoherenceMetric(judge=judge).name == "coherence"


@pytest.mark.asyncio
async def test_coherence_details_contain_reasoning() -> None:
    judge = _mock_judge(score=0.85, reasoning="clear and logical")
    tc = _tc()
    r = await CoherenceMetric(judge=judge).evaluate(tc, _resp("A clear response."))
    assert "clear and logical" in r.details
    assert r.error is None
