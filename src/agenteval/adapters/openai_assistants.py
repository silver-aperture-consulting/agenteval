"""OpenAIAssistantsAdapter — wraps an OpenAI Assistants API client."""
from __future__ import annotations

import json
import time
from typing import Any

try:
    import openai  # noqa: F401
except ImportError:
    raise ImportError(
        "OpenAIAssistantsAdapter requires the openai package. pip install openai"
    )

from agenteval.adapters.base import BaseAdapter
from agenteval.core.models import AgentResponse, TokenUsage, ToolCall

_POLL_TERMINAL = {"completed", "failed", "cancelled", "expired"}
_POLL_INTERVAL = 0.5  # seconds


class OpenAIAssistantsAdapter(BaseAdapter):
    """Adapter for the OpenAI Assistants API.

    Creates a thread, adds the user message, starts a run, polls until
    completion, then retrieves the assistant reply and any tool calls from
    the run steps.
    """

    def __init__(self, client: Any, assistant_id: str) -> None:
        self._client = client
        self._assistant_id = assistant_id

    async def __call__(self, prompt: str) -> AgentResponse:
        import asyncio

        client = self._client
        start = time.perf_counter()

        # Create thread and run
        thread = client.beta.threads.create()
        run = client.beta.threads.runs.create(
            thread_id=thread.id,
            assistant_id=self._assistant_id,
            additional_messages=[{"role": "user", "content": prompt}],
        )

        # Poll for completion
        while run.status not in _POLL_TERMINAL:
            await asyncio.sleep(_POLL_INTERVAL)
            run = client.beta.threads.runs.retrieve(
                thread_id=thread.id, run_id=run.id
            )

        latency_ms = (time.perf_counter() - start) * 1_000

        # Extract output from messages
        messages = client.beta.threads.messages.list(thread_id=thread.id)
        output = self._extract_output(messages.data)

        # Extract tool calls from run steps
        steps = client.beta.threads.runs.steps.list(
            thread_id=thread.id, run_id=run.id
        )
        tool_calls = self._extract_tool_calls(steps.data)

        # Token usage
        tokens_used = self._extract_tokens(run.usage)

        return AgentResponse(
            output=output,
            tool_calls=tool_calls,
            tokens_used=tokens_used,
            latency_ms=latency_ms,
            raw=run,
        )

    @staticmethod
    def _extract_output(messages: list[Any]) -> str:
        for msg in messages:
            if msg.role == "assistant":
                for block in msg.content:
                    if block.type == "text":
                        return block.text.value
        return ""

    @staticmethod
    def _extract_tool_calls(steps: list[Any]) -> list[ToolCall]:
        tool_calls: list[ToolCall] = []
        for step in steps:
            if step.type != "tool_calls":
                continue
            for tc in step.step_details.tool_calls:
                if tc.type != "function":
                    continue
                try:
                    arguments: dict[str, Any] = json.loads(tc.function.arguments)
                except (json.JSONDecodeError, TypeError):
                    arguments = {"raw": tc.function.arguments}
                tool_calls.append(ToolCall(name=tc.function.name, arguments=arguments))
        return tool_calls

    @staticmethod
    def _extract_tokens(usage: Any) -> TokenUsage | None:
        if usage is None:
            return None
        try:
            return TokenUsage(
                prompt_tokens=usage.prompt_tokens,
                completion_tokens=usage.completion_tokens,
                total_tokens=usage.total_tokens,
            )
        except AttributeError:
            return None
