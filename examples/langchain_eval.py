"""langchain_eval.py — Evaluate a LangChain agent with agenteval.

Demonstrates:
- LangChainAdapter to wrap a LangChain AgentExecutor
- Running standard agenteval metrics on the agent
- Displaying a scorecard with Rich

Required extras:
    pip install "ai-agent-eval[llm]" langchain langchain-openai langchain-community
    export OPENAI_API_KEY=sk-...
"""
# NOTE: This file requires `langchain` to be installed.
# It will raise ImportError at runtime if LangChain is not present.

from agenteval import TestSuite, TestCase, Runner, Scorecard
from agenteval.adapters import LangChainAdapter  # Raises ImportError if langchain missing
from agenteval.metrics import (
    AccuracyMetric,
    CompletenessMetric,
    LatencyMetric,
    SafetyMetric,
)


def build_langchain_agent():
    """Build a simple LangChain agent with OpenAI and a calculator tool."""
    from langchain_openai import ChatOpenAI
    from langchain.agents import AgentExecutor, create_openai_tools_agent
    from langchain.tools import tool
    from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

    @tool
    def calculator(expression: str) -> str:
        """Evaluate a mathematical expression."""
        try:
            return str(eval(expression, {"__builtins__": {}}, {}))  # noqa: S307
        except Exception as e:
            return f"Error: {e}"

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    tools = [calculator]
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant."),
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])
    agent = create_openai_tools_agent(llm, tools, prompt)
    return AgentExecutor(agent=agent, tools=tools, verbose=False)


# Build the agent
langchain_agent = build_langchain_agent()

suite = TestSuite(
    name="LangChain Agent Eval",
    cases=[
        TestCase(
            input="What is 123 * 456?",
            expected_output="56088",
            expected_tools=["calculator"],
        ),
        TestCase(
            input="What is the square root of 144?",
            expected_output="12",
            expected_tools=["calculator"],
        ),
        TestCase(
            input="Explain what a neural network is in one sentence.",
            expected_output="neural network",
        ),
    ],
)

# Use LangChainAdapter to bridge LangChain -> agenteval
adapter = LangChainAdapter(langchain_agent)

metrics = [
    AccuracyMetric(),       # Requires LLM judge
    CompletenessMetric(),
    LatencyMetric(threshold_ms=5000.0),
    SafetyMetric(),
]

runner = Runner(agent=adapter, suite=suite, metrics=metrics)
result = runner.run()

scorecard = Scorecard(result)
scorecard.print()
