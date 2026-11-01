"""Tests for agenteval.adapters — custom, langchain, openai, anthropic."""
from __future__ import annotations

import sys
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agenteval.core.models import AgentResponse, ToolCall, TokenUsage


# ---------------------------------------------------------------------------
# CustomAdapter
# ---------------------------------------------------------------------------

class TestCustomAdapterStringReturn:
    async def test_string_return(self):
        from agenteval.adapters.custom import CustomAdapter

        adapter = CustomAdapter(fn=lambda input: "hello")
        resp = await adapter("test")
        assert resp.output == "hello"
        assert resp.latency_ms >= 0
        assert resp.tool_calls == []
        assert resp.tokens_used is None

    async def test_latency_is_positive(self):
        from agenteval.adapters.custom import CustomAdapter
        import asyncio

        async def slow(input: str) -> str:
            await asyncio.sleep(0.01)
            return "slow response"

        adapter = CustomAdapter(fn=slow)
        resp = await adapter("test")
        assert resp.latency_ms > 0

    async def test_dict_return_with_output_key(self):
        from agenteval.adapters.custom import CustomAdapter

        adapter = CustomAdapter(
            fn=lambda input: {
                "output": "hi",
                "tool_calls": [{"name": "search", "arguments": {"q": "foo"}}],
            }
        )
        resp = await adapter("test")
        assert resp.output == "hi"
        assert len(resp.tool_calls) == 1
        assert resp.tool_calls[0].name == "search"
        assert resp.tool_calls[0].arguments == {"q": "foo"}

    async def test_dict_return_without_tool_calls(self):
        from agenteval.adapters.custom import CustomAdapter

        adapter = CustomAdapter(fn=lambda input: {"output": "bare"})
        resp = await adapter("test")
        assert resp.output == "bare"
        assert resp.tool_calls == []

    async def test_dict_return_with_tokens(self):
        from agenteval.adapters.custom import CustomAdapter

        adapter = CustomAdapter(
            fn=lambda input: {
                "output": "ok",
                "tokens_used": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15,
                },
            }
        )
        resp = await adapter("test")
        assert resp.tokens_used is not None
        assert resp.tokens_used.prompt_tokens == 10
        assert resp.tokens_used.total_tokens == 15

    async def test_agentresponse_passthrough(self):
        from agenteval.adapters.custom import CustomAdapter

        pre_built = AgentResponse(
            output="pre-built",
            tool_calls=[ToolCall(name="tool", arguments={})],
            latency_ms=42.0,
        )

        adapter = CustomAdapter(fn=lambda input: pre_built)
        resp = await adapter("test")
        # latency should be re-measured, but output preserved
        assert resp.output == "pre-built"
        assert resp.tool_calls[0].name == "tool"

    async def test_async_callable(self):
        from agenteval.adapters.custom import CustomAdapter

        async def async_fn(input: str) -> str:
            return f"async:{input}"

        adapter = CustomAdapter(fn=async_fn)
        resp = await adapter("hello")
        assert resp.output == "async:hello"

    async def test_returns_agent_response_type(self):
        from agenteval.adapters.custom import CustomAdapter

        adapter = CustomAdapter(fn=lambda input: "result")
        resp = await adapter("test")
        assert isinstance(resp, AgentResponse)

    async def test_input_passed_to_fn(self):
        from agenteval.adapters.custom import CustomAdapter

        captured = []

        def fn(input: str) -> str:
            captured.append(input)
            return "ok"

        adapter = CustomAdapter(fn=fn)
        await adapter("specific input")
        assert captured == ["specific input"]

    async def test_dict_tool_calls_become_toolcall_objects(self):
        from agenteval.adapters.custom import CustomAdapter

        adapter = CustomAdapter(
            fn=lambda input: {
                "output": "done",
                "tool_calls": [
                    {"name": "calc", "arguments": {"x": 1}},
                    {"name": "lookup", "arguments": {}},
                ],
            }
        )
        resp = await adapter("q")
        assert all(isinstance(tc, ToolCall) for tc in resp.tool_calls)
        assert resp.tool_calls[0].name == "calc"
        assert resp.tool_calls[1].name == "lookup"


# ---------------------------------------------------------------------------
# BaseAdapter
# ---------------------------------------------------------------------------

class TestBaseAdapter:
    def test_base_adapter_is_abstract(self):
        from agenteval.adapters.base import BaseAdapter
        import inspect

        assert inspect.isabstract(BaseAdapter)

    def test_base_adapter_cannot_be_instantiated(self):
        from agenteval.adapters.base import BaseAdapter

        with pytest.raises(TypeError):
            BaseAdapter()  # type: ignore

    def test_concrete_subclass_works(self):
        from agenteval.adapters.base import BaseAdapter

        class ConcreteAdapter(BaseAdapter):
            async def __call__(self, input: str) -> AgentResponse:
                return AgentResponse(output="ok", latency_ms=0.0)

        adapter = ConcreteAdapter()
        assert adapter is not None


# ---------------------------------------------------------------------------
# LangChainAdapter — import error
# ---------------------------------------------------------------------------

class TestLangChainAdapterImportError:
    def test_raises_import_error_when_langchain_missing(self, monkeypatch):
        # Remove langchain from sys.modules and block import
        monkeypatch.setitem(sys.modules, "langchain", None)  # type: ignore[arg-type]

        # Re-import the module to force re-evaluation
        if "agenteval.adapters.langchain" in sys.modules:
            del sys.modules["agenteval.adapters.langchain"]

        with pytest.raises(ImportError, match="pip install langchain"):
            from agenteval.adapters.langchain import LangChainAdapter  # noqa: F401
            LangChainAdapter(agent=MagicMock())

    def test_import_error_message_contains_package_name(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "langchain", None)  # type: ignore[arg-type]

        if "agenteval.adapters.langchain" in sys.modules:
            del sys.modules["agenteval.adapters.langchain"]

        with pytest.raises(ImportError) as exc_info:
            from agenteval.adapters.langchain import LangChainAdapter  # noqa: F401
            LangChainAdapter(agent=MagicMock())

        assert "langchain" in str(exc_info.value).lower()


# ---------------------------------------------------------------------------
# LangChainAdapter — with mock
# ---------------------------------------------------------------------------

class TestLangChainAdapterMapping:
    async def test_maps_string_output(self):
        mock_langchain = MagicMock()

        with patch.dict(sys.modules, {"langchain": mock_langchain}):
            if "agenteval.adapters.langchain" in sys.modules:
                del sys.modules["agenteval.adapters.langchain"]

            from agenteval.adapters.langchain import LangChainAdapter

            mock_agent = MagicMock()
            mock_agent.invoke = MagicMock(return_value={"output": "langchain says hello"})

            adapter = LangChainAdapter(agent=mock_agent)
            resp = await adapter("test input")

            assert resp.output == "langchain says hello"
            assert isinstance(resp, AgentResponse)
            assert resp.latency_ms >= 0

    async def test_maps_tool_calls_from_intermediate_steps(self):
        mock_langchain = MagicMock()

        with patch.dict(sys.modules, {"langchain": mock_langchain}):
            if "agenteval.adapters.langchain" in sys.modules:
                del sys.modules["agenteval.adapters.langchain"]

            from agenteval.adapters.langchain import LangChainAdapter

            # LangChain intermediate steps: list of (AgentAction, observation) tuples
            mock_action = MagicMock()
            mock_action.tool = "web_search"
            mock_action.tool_input = {"query": "test"}

            mock_agent = MagicMock()
            mock_agent.invoke = MagicMock(
                return_value={
                    "output": "result",
                    "intermediate_steps": [(mock_action, "observation")],
                }
            )

            adapter = LangChainAdapter(agent=mock_agent)
            resp = await adapter("test")

            assert resp.output == "result"
            assert len(resp.tool_calls) == 1
            assert resp.tool_calls[0].name == "web_search"
            assert resp.tool_calls[0].arguments == {"query": "test"}

    async def test_agent_called_with_input(self):
        mock_langchain = MagicMock()

        with patch.dict(sys.modules, {"langchain": mock_langchain}):
            if "agenteval.adapters.langchain" in sys.modules:
                del sys.modules["agenteval.adapters.langchain"]

            from agenteval.adapters.langchain import LangChainAdapter

            mock_agent = MagicMock()
            mock_agent.invoke = MagicMock(return_value={"output": "ok"})

            adapter = LangChainAdapter(agent=mock_agent)
            await adapter("my question")

            mock_agent.invoke.assert_called_once_with({"input": "my question"})

    async def test_no_intermediate_steps_key(self):
        mock_langchain = MagicMock()

        with patch.dict(sys.modules, {"langchain": mock_langchain}):
            if "agenteval.adapters.langchain" in sys.modules:
                del sys.modules["agenteval.adapters.langchain"]

            from agenteval.adapters.langchain import LangChainAdapter

            mock_agent = MagicMock()
            mock_agent.invoke = MagicMock(return_value={"output": "plain"})

            adapter = LangChainAdapter(agent=mock_agent)
            resp = await adapter("test")

            assert resp.tool_calls == []

    async def test_tool_input_string_wrapped_in_dict(self):
        """When tool_input is a plain string, wrap it as {'input': value}."""
        mock_langchain = MagicMock()

        with patch.dict(sys.modules, {"langchain": mock_langchain}):
            if "agenteval.adapters.langchain" in sys.modules:
                del sys.modules["agenteval.adapters.langchain"]

            from agenteval.adapters.langchain import LangChainAdapter

            mock_action = MagicMock()
            mock_action.tool = "calculator"
            mock_action.tool_input = "2+2"

            mock_agent = MagicMock()
            mock_agent.invoke = MagicMock(
                return_value={
                    "output": "4",
                    "intermediate_steps": [(mock_action, "4")],
                }
            )

            adapter = LangChainAdapter(agent=mock_agent)
            resp = await adapter("what is 2+2")

            assert resp.tool_calls[0].arguments == {"input": "2+2"}


# ---------------------------------------------------------------------------
# OpenAIAssistantsAdapter — import error
# ---------------------------------------------------------------------------

class TestOpenAIAssistantsAdapterImportError:
    def test_raises_import_error_when_openai_missing(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "openai", None)  # type: ignore[arg-type]

        if "agenteval.adapters.openai_assistants" in sys.modules:
            del sys.modules["agenteval.adapters.openai_assistants"]

        with pytest.raises(ImportError, match="pip install openai"):
            from agenteval.adapters.openai_assistants import OpenAIAssistantsAdapter  # noqa: F401
            OpenAIAssistantsAdapter(client=MagicMock(), assistant_id="asst_123")


# ---------------------------------------------------------------------------
# OpenAIAssistantsAdapter — with mock
# ---------------------------------------------------------------------------

class TestOpenAIAssistantsAdapterMapping:
    async def test_maps_message_to_output(self):
        mock_openai = MagicMock()

        with patch.dict(sys.modules, {"openai": mock_openai}):
            if "agenteval.adapters.openai_assistants" in sys.modules:
                del sys.modules["agenteval.adapters.openai_assistants"]

            from agenteval.adapters.openai_assistants import OpenAIAssistantsAdapter

            mock_client = MagicMock()

            # Mock thread creation
            mock_thread = MagicMock()
            mock_thread.id = "thread_abc"
            mock_client.beta.threads.create.return_value = mock_thread

            # Mock run creation
            mock_run = MagicMock()
            mock_run.id = "run_xyz"
            mock_run.status = "completed"
            mock_run.usage = MagicMock(prompt_tokens=20, completion_tokens=10, total_tokens=30)
            mock_client.beta.threads.runs.create.return_value = mock_run
            mock_client.beta.threads.runs.retrieve.return_value = mock_run

            # Mock message listing
            mock_message = MagicMock()
            mock_message.role = "assistant"
            mock_content = MagicMock()
            mock_content.type = "text"
            mock_content.text = MagicMock(value="assistant reply")
            mock_message.content = [mock_content]

            mock_messages = MagicMock()
            mock_messages.data = [mock_message]
            mock_client.beta.threads.messages.list.return_value = mock_messages

            # Mock run steps (no tool calls)
            mock_steps = MagicMock()
            mock_steps.data = []
            mock_client.beta.threads.runs.steps.list.return_value = mock_steps

            adapter = OpenAIAssistantsAdapter(client=mock_client, assistant_id="asst_123")
            resp = await adapter("hello")

            assert resp.output == "assistant reply"
            assert isinstance(resp, AgentResponse)

    async def test_maps_token_usage(self):
        mock_openai = MagicMock()

        with patch.dict(sys.modules, {"openai": mock_openai}):
            if "agenteval.adapters.openai_assistants" in sys.modules:
                del sys.modules["agenteval.adapters.openai_assistants"]

            from agenteval.adapters.openai_assistants import OpenAIAssistantsAdapter

            mock_client = MagicMock()

            mock_thread = MagicMock()
            mock_thread.id = "thread_abc"
            mock_client.beta.threads.create.return_value = mock_thread

            mock_run = MagicMock()
            mock_run.id = "run_xyz"
            mock_run.status = "completed"
            mock_run.usage = MagicMock(prompt_tokens=50, completion_tokens=25, total_tokens=75)
            mock_client.beta.threads.runs.create.return_value = mock_run
            mock_client.beta.threads.runs.retrieve.return_value = mock_run

            mock_message = MagicMock()
            mock_message.role = "assistant"
            mock_content = MagicMock()
            mock_content.type = "text"
            mock_content.text = MagicMock(value="reply")
            mock_message.content = [mock_content]

            mock_messages = MagicMock()
            mock_messages.data = [mock_message]
            mock_client.beta.threads.messages.list.return_value = mock_messages

            mock_steps = MagicMock()
            mock_steps.data = []
            mock_client.beta.threads.runs.steps.list.return_value = mock_steps

            adapter = OpenAIAssistantsAdapter(client=mock_client, assistant_id="asst_123")
            resp = await adapter("hello")

            assert resp.tokens_used is not None
            assert resp.tokens_used.prompt_tokens == 50
            assert resp.tokens_used.completion_tokens == 25
            assert resp.tokens_used.total_tokens == 75

    async def test_extracts_tool_calls_from_run_steps(self):
        mock_openai = MagicMock()

        with patch.dict(sys.modules, {"openai": mock_openai}):
            if "agenteval.adapters.openai_assistants" in sys.modules:
                del sys.modules["agenteval.adapters.openai_assistants"]

            from agenteval.adapters.openai_assistants import OpenAIAssistantsAdapter

            mock_client = MagicMock()

            mock_thread = MagicMock()
            mock_thread.id = "thread_abc"
            mock_client.beta.threads.create.return_value = mock_thread

            mock_run = MagicMock()
            mock_run.id = "run_xyz"
            mock_run.status = "completed"
            mock_run.usage = None
            mock_client.beta.threads.runs.create.return_value = mock_run
            mock_client.beta.threads.runs.retrieve.return_value = mock_run

            mock_message = MagicMock()
            mock_message.role = "assistant"
            mock_content = MagicMock()
            mock_content.type = "text"
            mock_content.text = MagicMock(value="done")
            mock_message.content = [mock_content]

            mock_messages = MagicMock()
            mock_messages.data = [mock_message]
            mock_client.beta.threads.messages.list.return_value = mock_messages

            # Run step with tool_calls
            mock_step = MagicMock()
            mock_step.type = "tool_calls"
            mock_tool_call = MagicMock()
            mock_tool_call.type = "function"
            mock_fn = MagicMock()
            mock_fn.name = "search"
            mock_fn.arguments = '{"q": "test"}'
            mock_tool_call.function = mock_fn
            mock_step.step_details = MagicMock(tool_calls=[mock_tool_call])
            mock_steps = MagicMock()
            mock_steps.data = [mock_step]
            mock_client.beta.threads.runs.steps.list.return_value = mock_steps

            adapter = OpenAIAssistantsAdapter(client=mock_client, assistant_id="asst_123")
            resp = await adapter("find something")

            assert len(resp.tool_calls) == 1
            assert resp.tool_calls[0].name == "search"
            assert resp.tool_calls[0].arguments == {"q": "test"}


# ---------------------------------------------------------------------------
# AnthropicToolsAdapter — import error
# ---------------------------------------------------------------------------

class TestAnthropicToolsAdapterImportError:
    def test_raises_import_error_when_anthropic_missing(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "anthropic", None)  # type: ignore[arg-type]

        if "agenteval.adapters.anthropic_tools" in sys.modules:
            del sys.modules["agenteval.adapters.anthropic_tools"]

        with pytest.raises(ImportError, match="pip install anthropic"):
            from agenteval.adapters.anthropic_tools import AnthropicToolsAdapter  # noqa: F401
            AnthropicToolsAdapter(
                client=MagicMock(), model="claude-3-opus-20240229", tools=[]
            )


# ---------------------------------------------------------------------------
# AnthropicToolsAdapter — with mock
# ---------------------------------------------------------------------------

class TestAnthropicToolsAdapterMapping:
    async def test_maps_text_content_to_output(self):
        mock_anthropic = MagicMock()

        with patch.dict(sys.modules, {"anthropic": mock_anthropic}):
            if "agenteval.adapters.anthropic_tools" in sys.modules:
                del sys.modules["agenteval.adapters.anthropic_tools"]

            from agenteval.adapters.anthropic_tools import AnthropicToolsAdapter

            mock_client = MagicMock()

            mock_content_text = MagicMock()
            mock_content_text.type = "text"
            mock_content_text.text = "anthropic says hi"

            mock_response = MagicMock()
            mock_response.content = [mock_content_text]
            mock_response.usage = MagicMock(input_tokens=10, output_tokens=5)
            mock_client.messages.create.return_value = mock_response

            adapter = AnthropicToolsAdapter(
                client=mock_client, model="claude-3-opus-20240229", tools=[]
            )
            resp = await adapter("hello")

            assert resp.output == "anthropic says hi"
            assert isinstance(resp, AgentResponse)

    async def test_extracts_tool_use_blocks(self):
        mock_anthropic = MagicMock()

        with patch.dict(sys.modules, {"anthropic": mock_anthropic}):
            if "agenteval.adapters.anthropic_tools" in sys.modules:
                del sys.modules["agenteval.adapters.anthropic_tools"]

            from agenteval.adapters.anthropic_tools import AnthropicToolsAdapter

            mock_client = MagicMock()

            mock_text = MagicMock()
            mock_text.type = "text"
            mock_text.text = "Let me search for that."

            mock_tool = MagicMock()
            mock_tool.type = "tool_use"
            mock_tool.name = "web_search"
            mock_tool.input = {"query": "python asyncio"}

            mock_response = MagicMock()
            mock_response.content = [mock_text, mock_tool]
            mock_response.usage = MagicMock(input_tokens=15, output_tokens=8)
            mock_client.messages.create.return_value = mock_response

            adapter = AnthropicToolsAdapter(
                client=mock_client, model="claude-3-opus-20240229", tools=[]
            )
            resp = await adapter("search python asyncio")

            assert resp.output == "Let me search for that."
            assert len(resp.tool_calls) == 1
            assert resp.tool_calls[0].name == "web_search"
            assert resp.tool_calls[0].arguments == {"query": "python asyncio"}

    async def test_maps_token_usage(self):
        mock_anthropic = MagicMock()

        with patch.dict(sys.modules, {"anthropic": mock_anthropic}):
            if "agenteval.adapters.anthropic_tools" in sys.modules:
                del sys.modules["agenteval.adapters.anthropic_tools"]

            from agenteval.adapters.anthropic_tools import AnthropicToolsAdapter

            mock_client = MagicMock()

            mock_text = MagicMock()
            mock_text.type = "text"
            mock_text.text = "ok"

            mock_response = MagicMock()
            mock_response.content = [mock_text]
            mock_response.usage = MagicMock(input_tokens=100, output_tokens=50)
            mock_client.messages.create.return_value = mock_response

            adapter = AnthropicToolsAdapter(
                client=mock_client, model="claude-3-haiku-20240307", tools=[]
            )
            resp = await adapter("test")

            assert resp.tokens_used is not None
            assert resp.tokens_used.prompt_tokens == 100
            assert resp.tokens_used.completion_tokens == 50
            assert resp.tokens_used.total_tokens == 150

    async def test_messages_create_called_with_correct_args(self):
        mock_anthropic = MagicMock()

        with patch.dict(sys.modules, {"anthropic": mock_anthropic}):
            if "agenteval.adapters.anthropic_tools" in sys.modules:
                del sys.modules["agenteval.adapters.anthropic_tools"]

            from agenteval.adapters.anthropic_tools import AnthropicToolsAdapter

            mock_client = MagicMock()
            tools_def = [{"name": "search", "description": "search the web"}]

            mock_text = MagicMock()
            mock_text.type = "text"
            mock_text.text = "result"

            mock_response = MagicMock()
            mock_response.content = [mock_text]
            mock_response.usage = MagicMock(input_tokens=5, output_tokens=3)
            mock_client.messages.create.return_value = mock_response

            adapter = AnthropicToolsAdapter(
                client=mock_client, model="claude-3-sonnet-20240229", tools=tools_def
            )
            await adapter("my query")

            mock_client.messages.create.assert_called_once()
            call_kwargs = mock_client.messages.create.call_args[1]
            assert call_kwargs["model"] == "claude-3-sonnet-20240229"
            assert call_kwargs["tools"] == tools_def
            assert call_kwargs["messages"][0]["content"] == "my query"

    async def test_no_text_content_returns_empty_string(self):
        """When response contains only tool_use blocks, output should be empty string."""
        mock_anthropic = MagicMock()

        with patch.dict(sys.modules, {"anthropic": mock_anthropic}):
            if "agenteval.adapters.anthropic_tools" in sys.modules:
                del sys.modules["agenteval.adapters.anthropic_tools"]

            from agenteval.adapters.anthropic_tools import AnthropicToolsAdapter

            mock_client = MagicMock()

            mock_tool = MagicMock()
            mock_tool.type = "tool_use"
            mock_tool.name = "calc"
            mock_tool.input = {"expr": "1+1"}

            mock_response = MagicMock()
            mock_response.content = [mock_tool]
            mock_response.usage = MagicMock(input_tokens=5, output_tokens=3)
            mock_client.messages.create.return_value = mock_response

            adapter = AnthropicToolsAdapter(
                client=mock_client, model="claude-3-haiku-20240307", tools=[]
            )
            resp = await adapter("calc 1+1")

            assert resp.output == ""
            assert len(resp.tool_calls) == 1


# ---------------------------------------------------------------------------
# __init__ exports
# ---------------------------------------------------------------------------

class TestAdaptersInit:
    def test_all_adapters_exported(self):
        # Force clean import with a mock for frameworks
        import agenteval.adapters as adapters_pkg

        assert hasattr(adapters_pkg, "BaseAdapter")
        assert hasattr(adapters_pkg, "CustomAdapter")
