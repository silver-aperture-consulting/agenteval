"""CrewAIAdapter — wraps a CrewAI Crew instance."""
from __future__ import annotations

import time
from typing import Any

try:
    import crewai  # noqa: F401
except ImportError:
    raise ImportError(
        "CrewAIAdapter requires the crewai package. pip install crewai"
    )

from agenteval.adapters.base import BaseAdapter
from agenteval.core.models import AgentResponse


class CrewAIAdapter(BaseAdapter):
    """Adapter for CrewAI ``Crew`` instances.

    Calls ``crew.kickoff(inputs={"input": input})`` and extracts the text
    output from the result.
    """

    def __init__(self, crew: Any) -> None:
        self._crew = crew

    async def __call__(self, prompt: str) -> AgentResponse:
        start = time.perf_counter()
        result = self._crew.kickoff(inputs={"input": prompt})
        latency_ms = (time.perf_counter() - start) * 1_000

        # CrewAI results expose a .raw or str() representation
        if hasattr(result, "raw"):
            output = str(result.raw)
        else:
            output = str(result)

        return AgentResponse(
            output=output,
            tool_calls=[],
            latency_ms=latency_ms,
            raw=result,
        )
