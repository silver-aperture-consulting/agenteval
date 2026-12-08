"""AnthropicToolsAdapter — wraps an Anthropic Messages API client."""
from __future__ import annotations

import time
from typing import Any

try:
    import anthropic  # noqa: F401
except ImportError:
    raise ImportError(
        "AnthropicToolsAdapter requires the anthropic package. pip install anthropic"
    )

from agenteval.adapters.base import BaseAdapter
from agenteval.core.models import AgentResponse, TokenUsage, ToolCall

_DEFAULT_MAX_TOKENS = 4096


class AnthropicToolsAdapter(BaseAdapter):
    """Adapter for the Anthropic Messages API with tool use.

    Calls ``client.messages.create`` with the provided model, tools, and a
    single user message. Extracts:
    - text content blocks → ``output``
    - ``tool_use`` content blocks → ``tool_calls``
    - ``usage`` → ``tokens_used`` (input_tokens + output_tokens)
    """

    def __init__(
        self,
        client: Any,
        model: str,
        tools: list[Any],
        max_tokens: int = _DEFAULT_MAX_TOKENS,
    ) -> None:
        self._client = client
        self._model = model
        self._tools = tools
        self._max_tokens = max_tokens

    async def __call__(self, prompt: str) -> AgentResponse:
        start = time.perf_counter()
        response = self._client.messages.create(
            model=self._model,
            max_tokens=self._max_tokens,
            tools=self._tools,
            messages=[{"role": "user", "content": prompt}],
        )
        latency_ms = (time.perf_counter() - start) * 1_000

        output = ""
        tool_calls: list[ToolCall] = []

        for block in response.content:
            if block.type == "text":
                output += block.text
            elif block.type == "tool_use":
                arguments: dict[str, Any] = (
                    block.input if isinstance(block.input, dict) else {}
                )
                tool_calls.append(ToolCall(name=block.name, arguments=arguments))

        tokens_used = self._extract_tokens(response.usage)

        return AgentResponse(
            output=output,
            tool_calls=tool_calls,
            tokens_used=tokens_used,
            latency_ms=latency_ms,
            raw=response,
        )

    @staticmethod
    def _extract_tokens(usage: Any) -> TokenUsage | None:
        if usage is None:
            return None
        try:
            prompt = usage.input_tokens
            completion = usage.output_tokens
            return TokenUsage(
                prompt_tokens=prompt,
                completion_tokens=completion,
                total_tokens=prompt + completion,
            )
        except AttributeError:
            return None
