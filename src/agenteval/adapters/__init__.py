"""agenteval.adapters — agent adapter classes.

Optional adapters (LangChainAdapter, OpenAIAssistantsAdapter,
AnthropicToolsAdapter) require their respective third-party packages.
Import them directly; a helpful ImportError is raised if the extra is missing.
"""

from agenteval.adapters.base import BaseAdapter
from agenteval.adapters.custom import CustomAdapter

__all__ = [
    "AnthropicToolsAdapter",
    "AutoGenAdapter",
    "BaseAdapter",
    "CrewAIAdapter",
    "CustomAdapter",
    "LangChainAdapter",
    "OpenAIAssistantsAdapter",
]


def __getattr__(name: str) -> object:
    if name == "LangChainAdapter":
        from agenteval.adapters.langchain import LangChainAdapter

        return LangChainAdapter
    if name == "OpenAIAssistantsAdapter":
        from agenteval.adapters.openai_assistants import OpenAIAssistantsAdapter

        return OpenAIAssistantsAdapter
    if name == "AnthropicToolsAdapter":
        from agenteval.adapters.anthropic_tools import AnthropicToolsAdapter

        return AnthropicToolsAdapter
    if name == "CrewAIAdapter":
        from agenteval.adapters.crewai import CrewAIAdapter

        return CrewAIAdapter
    if name == "AutoGenAdapter":
        from agenteval.adapters.autogen import AutoGenAdapter

        return AutoGenAdapter
    raise AttributeError(f"module 'agenteval.adapters' has no attribute {name!r}")
