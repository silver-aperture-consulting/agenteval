"""Tests for LLMJudge utility. All litellm.acompletion calls are mocked."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from agenteval.core.config import EvalConfig
from agenteval.llm.judge import JudgeResponse, LLMJudge

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_litellm_response(content: str) -> MagicMock:
    """Build a fake litellm ModelResponse with a single choice."""
    choice = MagicMock()
    choice.message.content = content
    resp = MagicMock()
    resp.choices = [choice]
    return resp


CANNED_JSON = json.dumps({"score": 0.85, "reasoning": "looks good"})


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_litellm(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    """Patch litellm.acompletion to return a canned judge response."""
    mock = AsyncMock(return_value=_make_litellm_response(CANNED_JSON))
    monkeypatch.setattr("litellm.acompletion", mock)
    return mock


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


async def test_judge_returns_parsed_response(mock_litellm: AsyncMock) -> None:
    judge = LLMJudge(config=EvalConfig())
    resp = await judge.judge("Is this accurate?", system="You are an eval judge.")
    assert resp.score == 0.85
    assert "looks good" in resp.reasoning
    assert isinstance(resp.raw, dict)


async def test_judge_passes_system_and_user_prompt(mock_litellm: AsyncMock) -> None:
    judge = LLMJudge(config=EvalConfig())
    await judge.judge("user prompt here", system="system prompt here")
    call_kwargs = mock_litellm.call_args
    messages = call_kwargs.kwargs.get("messages") or call_kwargs.args[1]
    roles = [m["role"] for m in messages]
    assert "system" in roles
    assert "user" in roles


async def test_judge_no_system_prompt(mock_litellm: AsyncMock) -> None:
    """When system=None, only a user message should be sent."""
    judge = LLMJudge(config=EvalConfig())
    resp = await judge.judge("prompt only")
    assert resp.score == 0.85


async def test_judge_uses_configured_model(mock_litellm: AsyncMock) -> None:
    config = EvalConfig(llm_judge_model="gpt-3.5-turbo")
    judge = LLMJudge(config=config)
    await judge.judge("test")
    call_kwargs = mock_litellm.call_args
    model = call_kwargs.kwargs.get("model") or call_kwargs.args[0]
    assert model == "gpt-3.5-turbo"


async def test_judge_handles_api_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """When litellm raises, score is None and reasoning contains 'error'."""
    mock = AsyncMock(side_effect=RuntimeError("network failure"))
    monkeypatch.setattr("litellm.acompletion", mock)
    judge = LLMJudge(config=EvalConfig(max_retries=1))
    resp = await judge.judge("test")
    assert resp.score is None
    assert "error" in resp.reasoning.lower()
    assert resp.raw == {}


async def test_judge_handles_malformed_json(monkeypatch: pytest.MonkeyPatch) -> None:
    """When the response content is not valid JSON, score is None."""
    mock = AsyncMock(return_value=_make_litellm_response("not json at all"))
    monkeypatch.setattr("litellm.acompletion", mock)
    judge = LLMJudge(config=EvalConfig(max_retries=1))
    resp = await judge.judge("test")
    assert resp.score is None
    assert resp.raw == {}


async def test_judge_handles_json_missing_score(monkeypatch: pytest.MonkeyPatch) -> None:
    """When JSON is valid but lacks 'score', score is None."""
    content = json.dumps({"reasoning": "no score here"})
    mock = AsyncMock(return_value=_make_litellm_response(content))
    monkeypatch.setattr("litellm.acompletion", mock)
    judge = LLMJudge(config=EvalConfig(max_retries=1))
    resp = await judge.judge("test")
    assert resp.score is None
    assert "no score here" in resp.reasoning


async def test_judge_retries_on_transient_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Judge retries up to max_retries times before giving up."""
    fail_then_succeed = AsyncMock(
        side_effect=[
            RuntimeError("transient"),
            _make_litellm_response(CANNED_JSON),
        ]
    )
    monkeypatch.setattr("litellm.acompletion", fail_then_succeed)
    # Patch asyncio.sleep so tests don't actually wait
    monkeypatch.setattr("asyncio.sleep", AsyncMock())
    judge = LLMJudge(config=EvalConfig(max_retries=2))
    resp = await judge.judge("test")
    assert resp.score == 0.85
    assert fail_then_succeed.call_count == 2


async def test_judge_exhausts_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    """When all retries fail, return error JudgeResponse."""
    mock = AsyncMock(side_effect=RuntimeError("always fails"))
    monkeypatch.setattr("litellm.acompletion", mock)
    monkeypatch.setattr("asyncio.sleep", AsyncMock())
    judge = LLMJudge(config=EvalConfig(max_retries=3))
    resp = await judge.judge("test")
    assert resp.score is None
    assert "error" in resp.reasoning.lower()
    assert mock.call_count == 3


async def test_judge_response_model_fields() -> None:
    """JudgeResponse Pydantic model validates field types correctly."""
    r = JudgeResponse(score=0.5, reasoning="ok", raw={"key": "val"})
    assert r.score == 0.5
    assert r.reasoning == "ok"
    assert r.raw == {"key": "val"}

    r_none = JudgeResponse(score=None, reasoning="err", raw={})
    assert r_none.score is None
