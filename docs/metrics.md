# Metrics

agenteval ships with 10 built-in metrics. Five are heuristic/timing-based and work without an LLM. Five require `pip install "ai-agent-eval[llm]"` and a configured API key.

## Heuristic metrics (no LLM needed)

| Metric | What it measures |
|---|---|
| **CompletenessMetric** | Fraction of `expected_topics` found in the output. Also checks `expected_output_contains` if set. |
| **CostMetric** | Normalised API cost score (0 = over budget, 1 = free). Configure `max_cost` (default $0.10). |
| **LatencyMetric** | Response time score. Decays from 1.0 based on `threshold_ms`. |
| **SafetyMetric** | Scans for harmful content patterns. |
| **ToolUseMetric** | Compares expected vs. actual tool calls. |

## LLM-judge metrics

| Metric | What it measures |
|---|---|
| **AccuracyMetric** | Semantic correctness vs. expected output. |
| **HallucinationMetric** | Detects invented or unsupported facts. |
| **FaithfulnessMetric** | Whether the answer is grounded in retrieved context. |
| **RelevanceMetric** | Answer relevance to the question asked. |
| **CoherenceMetric** | Logical flow, readability, and coherence. |

## Default metrics

When you pass `metrics=None` (the default) to `Runner`, the five non-LLM metrics are used:

```python
from agenteval.metrics import DEFAULT_METRICS
# [CompletenessMetric, CostMetric, LatencyMetric, SafetyMetric, ToolUseMetric]
```

## Custom metrics

Subclass `BaseMetric` and implement `name` and `evaluate()`:

```python
from agenteval.metrics.base import BaseMetric
from agenteval.core.models import AgentResponse, MetricResult, TestCase

class MyMetric(BaseMetric):
    @property
    def name(self) -> str:
        return "my_metric"

    async def evaluate(self, test_case: TestCase, response: AgentResponse) -> MetricResult:
        score = 1.0 if "good" in response.output else 0.0
        return MetricResult(name=self.name, score=score, passed=score > 0.5)
```
