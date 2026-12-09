# agenteval

**Framework-agnostic AI agent evaluation SDK** -- evaluate any agent in 10 lines of Python.

## Key features

- **Zero-config evaluation** -- pass any `str -> str` callable as your agent.
- **10 built-in metrics** -- from latency and cost to LLM-judge accuracy and faithfulness.
- **Framework adapters** -- LangChain, OpenAI Assistants, Anthropic Tools, CrewAI, AutoGen, or any custom callable.
- **A/B comparison** -- compare two agent versions, detect regressions automatically.
- **Leaderboard** -- rank multiple agents on the same test suite.
- **Adversarial test generation** -- auto-generate edge cases with LLM-powered generators.
- **CI integration** -- pytest plugin with pass/fail thresholds and GitHub PR reporters.
- **Multiple reporters** -- console (Rich), Markdown, JSON, HTML, Slack, GitHub PR comment.
- **Async-first** -- concurrent test execution with configurable parallelism.
- **Type-safe** -- full `py.typed` support, Pydantic models throughout.

## Installation

```bash
pip install ai-agent-eval
```

With LLM-judge metrics:

```bash
pip install "ai-agent-eval[llm]"
```
