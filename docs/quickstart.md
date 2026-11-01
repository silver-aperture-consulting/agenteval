# Getting Started

## Minimal example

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
    return "Paris" if "France" in prompt else "4"

result = Runner(agent=my_agent, suite=suite).run()
Scorecard(result).print()
```

The `Runner` accepts any callable that takes a `str` and returns a `str`, `dict`, or `AgentResponse`. Latency is measured automatically.

## Selecting metrics

By default `Runner` uses non-LLM metrics (completeness, cost, latency, safety, tool_use). Pass a list to pick specific metrics:

```python
from agenteval.metrics import AccuracyMetric, LatencyMetric, SafetyMetric

runner = Runner(
    agent=my_agent,
    suite=suite,
    metrics=[AccuracyMetric(), LatencyMetric(threshold_ms=1000.0), SafetyMetric()],
)
```

## Saving reports

```python
scorecard = Scorecard(result)
scorecard.save("report.json")   # JSON
scorecard.save("report.md")     # Markdown
scorecard.save("report.html")   # Standalone HTML
```
