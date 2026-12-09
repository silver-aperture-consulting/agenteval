"""Base adapter abstract class for agenteval."""

from __future__ import annotations

from abc import ABC, abstractmethod

from agenteval.core.models import AgentResponse


class BaseAdapter(ABC):
    """Abstract base class for all agent adapters.

    Subclasses must implement ``__call__`` to accept a string input and
    return an :class:`~agenteval.core.models.AgentResponse`.
    """

    @abstractmethod
    async def __call__(self, prompt: str) -> AgentResponse:
        """Run the agent on *prompt* and return a normalised AgentResponse."""
        ...
