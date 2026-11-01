"""agenteval.adapters — agent adapter classes.

Optional adapters (LangChainAdapter, OpenAIAssistantsAdapter,
AnthropicToolsAdapter) require their respective third-party packages.
Import them directly; a helpful ImportError is raised if the extra is missing.
"""
from agenteval.adapters.base import BaseAdapter
from agenteval.adapters.custom import CustomAdapter

__all__ = [
    "BaseAdapter",
    "CustomAdapter",
    "LangChainAdapter",
    "OpenAIAssistantsAdapter",
    "AnthropicToolsAdapter",
    "CrewAIAdapter",
    "AutoGenAdapter",
]


def __getattr__(name: str) -> object:
    if name == "LangChainAdapter":
        from agenteval.adapters.langchain import LangChainAdapter  # noqa: PLC0415

        return LangChainAdapter
    if name == "OpenAIAssistantsAdapter":
        from agenteval.adapters.openai_assistants import OpenAIAssistantsAdapter  # noqa: PLC0415

        return OpenAIAssistantsAdapter
    if name == "AnthropicToolsAdapter":
        from agenteval.adapters.anthropic_tools import AnthropicToolsAdapter  # noqa: PLC0415

        return AnthropicToolsAdapter
    if name == "CrewAIAdapter":
        from agenteval.adapters.crewai import CrewAIAdapter  # noqa: PLC0415

        return CrewAIAdapter
    if name == "AutoGenAdapter":
        from agenteval.adapters.autogen import AutoGenAdapter  # noqa: PLC0415

        return AutoGenAdapter
    raise AttributeError(f"module 'agenteval.adapters' has no attribute {name!r}")
