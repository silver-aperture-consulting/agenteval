"""LLM Judge: calls an LLM via litellm to score agent outputs."""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel

from agenteval.core.config import EvalConfig

logger = logging.getLogger(__name__)


@runtime_checkable
class JudgeProtocol(Protocol):
    """Protocol for any object that can act as an LLM judge."""

    async def judge(self, prompt: str, system: str | None = None) -> JudgeResponse: ...


class JudgeResponse(BaseModel):
    """Result from a single LLM judge invocation."""

    score: float | None
    reasoning: str
    raw: dict[str, Any]


class LLMJudge:
    """Calls an LLM (via litellm) to evaluate agent responses.

    litellm is an optional dependency; install via ``pip install ai-agent-eval[llm]``.
    """

    def __init__(self, config: EvalConfig) -> None:
        self._config = config

    async def judge(self, prompt: str, system: str | None = None) -> JudgeResponse:
        """Send *prompt* (and optional *system* message) to the configured LLM.

        Returns a :class:`JudgeResponse` with parsed ``score`` and ``reasoning``.
        On any failure (API error or JSON parse error) ``score`` is ``None``.
        Retries up to ``config.max_retries`` times with exponential back-off.
        """
        try:
            import litellm
        except ImportError as exc:
            return JudgeResponse(
                score=None,
                reasoning=f"LLM judge error: litellm not installed — {exc}",
                raw={},
            )

        messages: list[dict[str, str]] = []
        if system is not None:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        last_exc: Exception | None = None
        for attempt in range(self._config.max_retries):
            try:
                response = await litellm.acompletion(
                    model=self._config.llm_judge_model,
                    messages=messages,
                )
                content: str = response.choices[0].message.content or ""
                return self._parse_response(content)
            except Exception as exc:  # noqa: BLE001 — catch-all for LLM API errors including vendor-specific exceptions
                last_exc = exc
                if attempt < self._config.max_retries - 1:
                    backoff = 2**attempt  # 1s, 2s, 4s …
                    logger.warning(
                        "LLM judge attempt %d/%d failed: %s — retrying in %ds",
                        attempt + 1,
                        self._config.max_retries,
                        exc,
                        backoff,
                    )
                    await asyncio.sleep(backoff)

        return JudgeResponse(
            score=None,
            reasoning=f"LLM judge error: {last_exc}",
            raw={},
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_response(content: str) -> JudgeResponse:
        """Parse JSON from the LLM response content.

        Expected JSON shape: ``{"score": <float>, "reasoning": "<str>"}``.
        Returns a ``JudgeResponse`` with ``score=None`` on any parse failure.
        """
        try:
            data: dict[str, Any] = json.loads(content)
        except (json.JSONDecodeError, ValueError) as exc:
            return JudgeResponse(
                score=None,
                reasoning=f"LLM judge error: could not parse JSON — {exc}",
                raw={},
            )

        score_raw = data.get("score")
        score: float | None = float(score_raw) if score_raw is not None else None
        reasoning: str = str(data.get("reasoning", ""))

        return JudgeResponse(score=score, reasoning=reasoning, raw=data)
