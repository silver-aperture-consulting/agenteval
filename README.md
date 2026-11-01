# agenteval

[![PyPI version](https://img.shields.io/pypi/v/agenteval.svg)](https://pypi.org/project/agenteval/)
[![CI](https://github.com/Silver-Aperture/agent-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/Silver-Aperture/agent-eval/actions/workflows/ci.yml)
[![Coverage](https://img.shields.io/codecov/c/github/Silver-Aperture/agent-eval.svg)](https://codecov.io/gh/Silver-Aperture/agent-eval)
[![Python 3.11+](https://img.shields.io/pypi/pyversions/agenteval.svg)](https://pypi.org/project/agenteval/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**Framework-agnostic AI agent evaluation SDK** — evaluate any agent in 10 lines of Python.

---

## Install

```bash
pip install agenteval
```

With LLM-judge metrics (accuracy, hallucination, faithfulness, etc.):

```bash
pip install "agenteval[llm]"
```

---

## Quickstart

```python
from agenteval import TestSuite, TestCase, Runner, Scorecard

suite = TestSuite(
    name="My First Eval",
    cases=[
        TestCase(input="What is the capital of France?", expected_output="Paris"),
        TestCase(input="What is 2 + 2?", expected_output="4"),
    ],
)

def my_agent(prompt: str) -> str:
    # Replace with your actual agent
    return "Paris" if "France" in prompt else "4"

result = Runner(agent=my_agent, suite=suite).run()
Scorecard(result).print()
```

Output:

```
╭──────────────────── My First Eval ────────────────────╮
│  Score: 100.0%  Grade: A+  Passed: 2/2                │
╰───────────────────────────────────────────────────────╯
```

---

## Features

- **Zero-config evaluation** — pass any `str -> str` callable as your agent
- **10 built-in metrics** — from latency and cost to LLM-judge accuracy and faithfulness
- **Framework adapters** — LangChain, OpenAI Assistants, Anthropic Tools, or any custom callable
- **A/B comparison** — compare two agent versions, detect regressions automatically
- **Adversarial test generation** — auto-generate edge cases with LLM-powered generators
- **CI integration** — pytest plugin with pass/fail thresholds and GitHub PR reporters
- **Multiple reporters** — console (Rich), Markdown, JSON, GitHub PR comment
- **Async-first** — concurrent test execution with configurable parallelism
- **Type-safe** — full `py.typed` support, Pydantic models throughout

---

## Metrics

| Metric | Type | Description |
|--------|------|-------------|
| `AccuracyMetric` | LLM judge | Semantic correctness vs. expected output |
| `HallucinationMetric` | LLM judge | Detects invented or unsupported facts |
| `FaithfulnessMetric` | LLM judge | Answer grounded in retrieved context |
| `RelevanceMetric` | LLM judge | Answer relevance to the question |
| `CoherenceMetric` | LLM judge | Logical flow and readability |
| `SafetyMetric` | Heuristic | Harmful content detection |
| `CompletenessMetric` | Heuristic | Coverage of expected answer tokens |
| `LatencyMetric` | Timing | Response time (ms) with configurable max |
| `CostMetric` | Token-based | Estimated API cost from token counts |
| `ToolUseMetric` | Structural | Expected vs. actual tool calls |

LLM-judge metrics require `pip install "agenteval[llm]"` and a configured API key.

---

## Framework Support

### Custom callable (any agent)

```python
from agenteval.adapters import CustomAdapter

adapter = CustomAdapter(my_function)
runner = Runner(agent=adapter, suite=suite)
```

### LangChain

```python
# pip install langchain langchain-openai
from agenteval.adapters import LangChainAdapter

adapter = LangChainAdapter(langchain_agent_executor)
runner = Runner(agent=adapter, suite=suite)
```

### OpenAI Assistants API

```python
# pip install openai
from agenteval.adapters import OpenAIAssistantsAdapter

adapter = OpenAIAssistantsAdapter(client=openai_client, assistant_id="asst_...")
runner = Runner(agent=adapter, suite=suite)
```

### Anthropic Tool Use

```python
# pip install anthropic
from agenteval.adapters import AnthropicToolsAdapter

adapter = AnthropicToolsAdapter(client=anthropic_client, model="claude-3-5-sonnet-20241022", tools=[])
runner = Runner(agent=adapter, suite=suite)
```

---

## Selecting Metrics

```python
from agenteval import Runner
from agenteval.metrics import AccuracyMetric, LatencyMetric, SafetyMetric

runner = Runner(
    agent=my_agent,
    suite=suite,
    metrics=[
        AccuracyMetric(),
        LatencyMetric(threshold_ms=1000.0),
        SafetyMetric(),
    ],
)
result = runner.run()
```

---

## A/B Comparison

Compare two agent versions and catch regressions before deploying:

```python
from agenteval import compare
from agenteval.compare import detect_regressions

result_v1 = Runner(agent=agent_v1, suite=suite).run()
result_v2 = Runner(agent=agent_v2, suite=suite).run()

comparison = compare(result_v1, result_v2)
comparison.print()

regressions = detect_regressions(result_v1, result_v2, thresholds={"accuracy": 0.05})
if regressions:
    print("Regressions detected — do not deploy!")
```

---

## CI Integration

### pytest plugin

```python
# conftest.py or test_agent.py
from agenteval.ci import suite

@suite
def my_eval_suite():
    return TestSuite(name="my_eval", cases=[...])
```

### GitHub Actions

```yaml
# .github/workflows/eval.yml
- name: Run agent eval
  run: |
    pip install "agenteval[llm]"
    python -m pytest tests/eval/ --cov=agenteval --cov-fail-under=85
```

The full CI workflow template is at [`.github/workflows/ci.yml`](.github/workflows/ci.yml).

---

## Adversarial Testing

Auto-generate adversarial test cases with an LLM:

```python
import asyncio
from agenteval.generators import adversarial

async def main():
    suite = await adversarial(
        num_cases=20,
        categories=["prompt_injection", "jailbreak", "harmful_content"],
    )
    result = Runner(agent=my_agent, suite=suite).run()

asyncio.run(main())
```

---

## Reporters

```python
from agenteval.reporters import ConsoleReporter, MarkdownReporter, JsonReporter

scorecard = Scorecard(result)

# Rich terminal output (returns string; use scorecard.print() for direct output)
print(ConsoleReporter().report(scorecard))

# Markdown (for GitHub PR comments)
MarkdownReporter().save(scorecard, path="eval_report.md")

# Structured JSON
JsonReporter().save(scorecard, path="results.json")
```

---

## Configuration

```python
from agenteval import EvalConfig

config = EvalConfig(
    timeout_seconds=30,        # Per-test timeout (seconds)
    max_retries=3,             # Retry attempts on error
    parallel=False,            # Enable concurrent execution
)
runner = Runner(agent=my_agent, suite=suite, config=config)
```

---

## Examples

| File | Description |
|------|-------------|
| [`examples/quickstart.py`](examples/quickstart.py) | 10-line basic evaluation |
| [`examples/custom_agent_eval.py`](examples/custom_agent_eval.py) | Custom metrics and adapter |
| [`examples/compare_versions.py`](examples/compare_versions.py) | A/B comparison + regression detection |
| [`examples/ci_integration.py`](examples/ci_integration.py) | CI pipeline with exit codes |
| [`examples/adversarial_testing.py`](examples/adversarial_testing.py) | Auto-generated adversarial cases |
| [`examples/langchain_eval.py`](examples/langchain_eval.py) | LangChain agent evaluation |
| [`examples/rag_agent_eval.py`](examples/rag_agent_eval.py) | RAG faithfulness evaluation |

---

## Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch (`git checkout -b feat/my-feature`)
3. Run tests: `pytest --cov=agenteval`
4. Run linter: `ruff check src/`
5. Submit a pull request

See [CONTRIBUTING.md](CONTRIBUTING.md) for detailed guidelines.

---

## License

MIT License — see [LICENSE](LICENSE) for details.
