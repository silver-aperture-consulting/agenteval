"""Tests for AccuracyMetric."""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from agenteval.core.models import AgentResponse, TestCase
from agenteval.llm.judge import JudgeResponse, LLMJudge
from agenteval.metrics.accuracy import AccuracyMetric


def _resp(output: str) -> AgentResponse:
    return AgentResponse(output=output, latency_ms=50.0)


def _tc(expected: str | None = "hello world") -> TestCase:
    return TestCase(input="What is the greeting?", expected_output=expected)


def _mock_judge(score: float | None, reasoning: str = "looks good") -> AsyncMock:
    judge = AsyncMock(spec=LLMJudge)
    judge.judge = AsyncMock(
        return_value=JudgeResponse(score=score, reasoning=reasoning, raw={"score": score})
    )
    return judge


# ---------------------------------------------------------------------------
# Exact mode
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_accuracy_exact_match() -> None:
    m = AccuracyMetric(mode="exact")
    tc = _tc("hello world")
    r = await m.evaluate(tc, _resp("hello world"))
    assert r.score == 1.0
    assert r.passed is True


@pytest.mark.asyncio
async def test_accuracy_exact_no_match() -> None:
    m = AccuracyMetric(mode="exact")
    tc = _tc("hello world")
    r = await m.evaluate(tc, _resp("goodbye"))
    assert r.score == 0.0
    assert r.passed is False


@pytest.mark.asyncio
async def test_accuracy_exact_case_sensitive() -> None:
    m = AccuracyMetric(mode="exact")
    tc = _tc("Hello World")
    r = await m.evaluate(tc, _resp("hello world"))
    assert r.score == 0.0


@pytest.mark.asyncio
async def test_accuracy_exact_no_expected_output_skips() -> None:
    m = AccuracyMetric(mode="exact")
    tc = _tc(None)
    r = await m.evaluate(tc, _resp("anything"))
    assert r.score is None
    assert r.passed is None


# ---------------------------------------------------------------------------
# LLM judge mode
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_accuracy_llm_judge_high_score() -> None:
    judge = _mock_judge(score=0.9)
    m = AccuracyMetric(mode="llm_judge", judge=judge)
    tc = _tc("hello world")
    r = await m.evaluate(tc, _resp("hello world"))
    assert 0.0 <= r.score <= 1.0
    assert r.score == pytest.approx(0.9)
    assert r.passed is True


@pytest.mark.asyncio
async def test_accuracy_llm_judge_low_score() -> None:
    judge = _mock_judge(score=0.2)
    m = AccuracyMetric(mode="llm_judge", judge=judge)
    tc = _tc("hello world")
    r = await m.evaluate(tc, _resp("goodbye forever"))
    assert r.score == pytest.approx(0.2)
    assert r.passed is False


@pytest.mark.asyncio
async def test_accuracy_llm_judge_score_clamped() -> None:
    judge = _mock_judge(score=1.5)  # out-of-range value
    m = AccuracyMetric(mode="llm_judge", judge=judge)
    tc = _tc("hello world")
    r = await m.evaluate(tc, _resp("hello world"))
    assert r.score == pytest.approx(1.0)


@pytest.mark.asyncio
async def test_accuracy_llm_judge_error_returns_none_score() -> None:
    judge = _mock_judge(score=None, reasoning="LLM judge error: timeout")
    m = AccuracyMetric(mode="llm_judge", judge=judge)
    tc = _tc("hello world")
    r = await m.evaluate(tc, _resp("hello world"))
    assert r.score is None
    assert r.error is not None


@pytest.mark.asyncio
async def test_accuracy_llm_judge_no_judge_instance() -> None:
    m = AccuracyMetric(mode="llm_judge", judge=None)
    tc = _tc("hello world")
    r = await m.evaluate(tc, _resp("hello world"))
    assert r.score is None
    assert r.error is not None


@pytest.mark.asyncio
async def test_accuracy_metric_name() -> None:
    assert AccuracyMetric().name == "accuracy"


@pytest.mark.asyncio
async def test_accuracy_result_has_details_exact() -> None:
    m = AccuracyMetric(mode="exact")
    tc = _tc("hello")
    r = await m.evaluate(tc, _resp("hello"))
    assert "exact_match" in r.details
    assert r.error is None


@pytest.mark.asyncio
async def test_accuracy_result_has_details_llm() -> None:
    judge = _mock_judge(score=0.7, reasoning="partial match")
    m = AccuracyMetric(mode="llm_judge", judge=judge)
    tc = _tc("hello world")
    r = await m.evaluate(tc, _resp("hello"))
    assert "partial match" in r.details
