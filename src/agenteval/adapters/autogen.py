"""AutoGenAdapter — wraps a Microsoft AutoGen agent."""
from __future__ import annotations

import time
from typing import Any

try:
    import autogen  # noqa: F401
except ImportError:
    raise ImportError(
        "AutoGenAdapter requires the pyautogen package. pip install pyautogen"
    )

from agenteval.adapters.base import BaseAdapter
from agenteval.core.models import AgentResponse


class AutoGenAdapter(BaseAdapter):
    """Adapter for Microsoft AutoGen agents.

    Calls ``agent.generate_reply(messages=[{"role": "user", "content": input}])``
    and wraps the result as an :class:`AgentResponse`.
    """

    def __init__(self, agent: Any) -> None:
        self._agent = agent

    async def __call__(self, prompt: str) -> AgentResponse:
        start = time.perf_counter()
        messages = [{"role": "user", "content": prompt}]
        reply = self._agent.generate_reply(messages=messages)
        latency_ms = (time.perf_counter() - start) * 1_000

        if isinstance(reply, str):
            output = reply
        elif isinstance(reply, dict):
            output = reply.get("content", str(reply))
        else:
            output = str(reply)

        return AgentResponse(
            output=output,
            tool_calls=[],
            latency_ms=latency_ms,
            raw=reply,
        )
