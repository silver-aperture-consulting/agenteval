"""LangChainAdapter — wraps a LangChain agent executor."""
from __future__ import annotations

import time
from typing import Any

try:
    import langchain  # noqa: F401
except ImportError:
    raise ImportError(
        "LangChainAdapter requires LangChain. pip install langchain"
    )

from agenteval.adapters.base import BaseAdapter
from agenteval.core.models import AgentResponse, ToolCall


class LangChainAdapter(BaseAdapter):
    """Adapter for LangChain agent executors.

    Calls ``agent.invoke({"input": input})`` and extracts:
    - ``output`` from the ``"output"`` key of the result dict
    - tool calls from ``"intermediate_steps"`` (list of ``(AgentAction, observation)`` tuples)
    """

    def __init__(self, agent: Any, tools: list[Any] | None = None) -> None:
        self._agent = agent
        self._tools = tools or []

    async def __call__(self, prompt: str) -> AgentResponse:
        start = time.perf_counter()
        result: dict[str, Any] = self._agent.invoke({"input": prompt})
        latency_ms = (time.perf_counter() - start) * 1_000

        output: str = result.get("output", "")
        tool_calls = self._extract_tool_calls(result.get("intermediate_steps", []))

        return AgentResponse(
            output=output,
            tool_calls=tool_calls,
            latency_ms=latency_ms,
            raw=result,
        )

    @staticmethod
    def _extract_tool_calls(steps: list[Any]) -> list[ToolCall]:
        tool_calls: list[ToolCall] = []
        for action, _observation in steps:
            tool_input = action.tool_input
            if isinstance(tool_input, str):
                arguments: dict[str, Any] = {"input": tool_input}
            elif isinstance(tool_input, dict):
                arguments = tool_input
            else:
                arguments = {"input": str(tool_input)}
            tool_calls.append(ToolCall(name=action.tool, arguments=arguments))
        return tool_calls
