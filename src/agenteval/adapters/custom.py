"""CustomAdapter — wraps any callable and normalises its return value."""

from __future__ import annotations

import inspect
import time
from collections.abc import Callable
from typing import Any

from agenteval.adapters.base import BaseAdapter
from agenteval.core.models import AgentResponse, TokenUsage, ToolCall


class CustomAdapter(BaseAdapter):
    """Wrap any callable so it can be evaluated by the agenteval runner.

    The wrapped callable may return:
    - a plain ``str`` — used directly as *output*
    - a ``dict`` with at least an ``"output"`` key — keys are mapped to
      :class:`~agenteval.core.models.AgentResponse` fields
    - an :class:`~agenteval.core.models.AgentResponse` — latency is
      re-measured but all other fields are preserved

    Latency is measured with :func:`time.perf_counter` and stored in
    milliseconds.
    """

    def __init__(self, fn: Callable[..., Any]) -> None:
        self._fn = fn

    async def __call__(self, prompt: str) -> AgentResponse:
        start = time.perf_counter()
        if inspect.iscoroutinefunction(self._fn):
            result = await self._fn(prompt)
        else:
            result = self._fn(prompt)
        latency_ms = (time.perf_counter() - start) * 1_000

        return self._normalise(result, latency_ms)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _normalise(self, result: Any, latency_ms: float) -> AgentResponse:
        if isinstance(result, AgentResponse):
            # Re-wrap with fresh latency; preserve all other fields.
            return AgentResponse(
                output=result.output,
                tool_calls=result.tool_calls,
                tokens_used=result.tokens_used,
                latency_ms=latency_ms,
                raw=result.raw,
            )

        if isinstance(result, str):
            return AgentResponse(output=result, latency_ms=latency_ms)

        if isinstance(result, dict):
            output: str = result.get("output", "")
            tool_calls = self._parse_tool_calls(result.get("tool_calls", []))
            tokens_used = self._parse_tokens(result.get("tokens_used"))
            raw = result.get("raw")
            return AgentResponse(
                output=output,
                tool_calls=tool_calls,
                tokens_used=tokens_used,
                latency_ms=latency_ms,
                raw=raw,
            )

        # Fallback: coerce to string
        return AgentResponse(output=str(result), latency_ms=latency_ms)

    @staticmethod
    def _parse_tool_calls(raw: Any) -> list[ToolCall]:
        if not raw:
            return []
        result: list[ToolCall] = []
        for item in raw:
            if isinstance(item, ToolCall):
                result.append(item)
            elif isinstance(item, dict):
                result.append(
                    ToolCall(
                        name=item["name"],
                        arguments=item.get("arguments", {}),
                    )
                )
        return result

    @staticmethod
    def _parse_tokens(raw: Any) -> TokenUsage | None:
        if raw is None:
            return None
        if isinstance(raw, TokenUsage):
            return raw
        if isinstance(raw, dict):
            return TokenUsage(
                prompt_tokens=raw["prompt_tokens"],
                completion_tokens=raw["completion_tokens"],
                total_tokens=raw["total_tokens"],
            )
        return None
