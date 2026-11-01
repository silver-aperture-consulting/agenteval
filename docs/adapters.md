# Framework Adapters

agenteval provides adapters for popular agent frameworks. Each adapter normalises the framework's output into an `AgentResponse`.

## Custom callable (any agent)

The simplest approach -- pass any function directly to `Runner`:

```python
def my_agent(prompt: str) -> str:
    return "Hello!"

result = Runner(agent=my_agent, suite=suite).run()
```

Or wrap with `CustomAdapter` for explicit control:

```python
from agenteval.adapters import CustomAdapter
adapter = CustomAdapter(my_function)
```

## LangChain

```python
from agenteval.adapters import LangChainAdapter
adapter = LangChainAdapter(langchain_agent_executor)
```

## OpenAI Assistants API

```python
from agenteval.adapters import OpenAIAssistantsAdapter
adapter = OpenAIAssistantsAdapter(client=openai_client, assistant_id="asst_...")
```

## Anthropic Tool Use

```python
from agenteval.adapters import AnthropicToolsAdapter
adapter = AnthropicToolsAdapter(client=anthropic_client, model="claude-3-5-sonnet-20241022", tools=[])
```

## CrewAI

```python
from agenteval.adapters import CrewAIAdapter
adapter = CrewAIAdapter(crew=my_crew)
```

## AutoGen

```python
from agenteval.adapters import AutoGenAdapter
adapter = AutoGenAdapter(agent=my_autogen_agent)
```
