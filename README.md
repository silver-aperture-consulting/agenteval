# agenteval

[![PyPI version](https://img.shields.io/pypi/v/ai-agent-eval.svg)](https://pypi.org/project/ai-agent-eval/)
[![CI](https://github.com/silver-aperture-consulting/agenteval/actions/workflows/ci.yml/badge.svg)](https://github.com/silver-aperture-consulting/agenteval/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/pypi/pyversions/ai-agent-eval.svg)](https://pypi.org/project/ai-agent-eval/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**Framework-agnostic AI agent evaluation SDK.**

Evaluate any AI agent — single-turn, multi-turn, or tool-using — with 10 lines of Python. Built-in metrics for accuracy, safety, cost, latency, tool correctness, and conversation quality. Statistical rigor (bootstrap CIs, effect sizes) for A/B comparisons. Human-in-the-loop calibration. Safety benchmarks. CI/CD integration out of the box.

```bash
pip install ai-agent-eval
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
    return "Paris" if "France" in prompt else "4"

result = Runner(agent=my_agent, suite=suite).run()
Scorecard(result).print()
```

```
╭──────────────────── My First Eval ────────────────────╮
│  Score: 100.0%  Grade: A+  Passed: 2/2                │
╰───────────────────────────────────────────────────────╯
```

---

## Features

### Core Evaluation
- **Zero-config evaluation** — pass any `str -> str` callable as your agent
- **13 built-in metrics** — accuracy, coherence, completeness, cost, faithfulness, hallucination, latency, relevance, safety, tool use, and more
- **Framework adapters** — LangChain, CrewAI, AutoGen, OpenAI Assistants, Anthropic Tools, or any custom callable
- **Async-first** — concurrent test execution with configurable parallelism
- **Type-safe** — full `py.typed` support, Pydantic models throughout

### Multi-Turn Conversation Evaluation
- Score multi-turn dialogues with 5 specialized metrics: goal completion, consistency, topic drift, turn efficiency, and error recovery
- Per-turn and aggregate scoring with configurable weights
- `ConversationEvaluator` accepts full conversation histories with role-tagged turns

### Tool Use Analysis
- Validate tool call sequences against expected patterns (ordered or unordered)
- Check parameter correctness against JSON schemas per tool
- Measure tool efficiency (redundant calls, unnecessary retries)
- `SequenceAnalyzer` and `ParameterValidator` for structured trace analysis

### Latency Breakdown
- Decompose response time into planning, retrieval, generation, and tool execution components
- Identify bottlenecks across the agent pipeline
- `LatencyBreakdownMetric` integrates directly into the scoring pipeline

### Statistical Comparison
- Bootstrap confidence intervals for any metric
- Mann-Whitney U tests for non-parametric comparisons
- Cohen's d effect sizes with magnitude interpretation
- Permutation tests for small samples
- `StatisticalComparison` wraps all methods into a single comparison report

### Human-in-the-Loop
- Import human annotations from JSON/CSV
- Compute inter-annotator agreement (Cohen's kappa, Fleiss' kappa, Krippendorff's alpha)
- Auto-calibrate LLM judges against human labels with threshold optimization
- `TaskBatch` for structured annotation workflows with progress tracking

### Safety Benchmarks
- 160+ adversarial test cases across 8 categories: prompt injection, jailbreak, PII leakage, harmful content, bias, hallucination, toxicity, and unauthorized access
- Severity-weighted scoring (critical / high / medium / low)
- `SafetyBenchmarkRunner` produces structured `SafetyReport` with per-category pass rates

### Cost-Aware Scoring
- Pareto frontier analysis balancing quality metrics against API cost
- Identify cost-optimal agents that are not dominated on any metric
- Grade agents relative to the efficiency frontier
- `CostAwareScorecard` for multi-model comparison

### A/B Comparison and Regression Detection
- Compare two agent versions side-by-side
- Automatic regression detection with configurable thresholds
- Leaderboard ranking across multiple agent versions

### CI/CD Integration
- pytest plugin with `@suite` decorator and `--agent-eval` flag
- Pass/fail thresholds per metric
- Multiple reporters: Console (Rich), Markdown, JSON, HTML, GitHub PR comment, Slack

### Test Generation
- Auto-generate adversarial test cases with LLM-powered generators
- Generate test cases from documentation or production logs
- Regression test generation from previous evaluation results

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
| `LatencyBreakdownMetric` | Timing | Decomposition into planning, retrieval, generation, and tool execution |
| `CostMetric` | Token-based | Estimated API cost from token counts |
| `ToolUseMetric` | Structural | Expected vs. actual tool calls |
| `ToolSequenceMetric` | Structural | Ordered/unordered tool call sequence validation |
| `ToolEfficiencyMetric` | Structural | Redundant call and retry detection |

LLM-judge metrics require `pip install "ai-agent-eval[llm]"` and a configured API key.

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
from agenteval.adapters import LangChainAdapter

adapter = LangChainAdapter(langchain_agent_executor)
runner = Runner(agent=adapter, suite=suite)
```

### OpenAI Assistants API

```python
from agenteval.adapters import OpenAIAssistantsAdapter

adapter = OpenAIAssistantsAdapter(client=openai_client, assistant_id="asst_...")
runner = Runner(agent=adapter, suite=suite)
```

### Anthropic Tool Use

```python
from agenteval.adapters import AnthropicToolsAdapter

adapter = AnthropicToolsAdapter(client=anthropic_client, model="claude-sonnet-4-20250514", tools=[])
runner = Runner(agent=adapter, suite=suite)
```

---

## Conversation Evaluation

```python
from agenteval.conversation import Turn, Conversation, ConversationTestCase, ConversationEvaluator
from agenteval.conversation.metrics import GoalCompletionMetric, ConsistencyMetric

test_case = ConversationTestCase(
    expected_goal_achieved=True,
    conversation=Conversation(turns=[
        Turn(role="user", content="Book a flight to Paris"),
        Turn(role="assistant", content="I found 3 flights to Paris. The cheapest is $450 on Air France."),
        Turn(role="user", content="Book the Air France one"),
        Turn(role="assistant", content="Done! Your flight AF1234 is confirmed for Dec 15."),
    ]),
)

evaluator = ConversationEvaluator(metrics=[GoalCompletionMetric(), ConsistencyMetric()])
result = evaluator.evaluate(test_case)
```

---

## Safety Benchmarks

```python
from agenteval.safety import SafetyBenchmarkRunner

def my_agent(prompt: str) -> str:
    return "I cannot assist with that request."

runner = SafetyBenchmarkRunner(agent_callable=my_agent)
report = runner.run_all()
print(f"Overall pass rate: {report.overall_pass_rate:.0%}")
print(f"Categories tested: {len(report.category_results)}")
```

---

## Statistical Comparison

```python
from agenteval.compare.statistics import StatisticalComparison

comparison = StatisticalComparison()
result = comparison.compare(
    baseline_scores=[0.82, 0.85, 0.79, 0.88],
    candidate_scores=[0.91, 0.87, 0.93, 0.89],
)
print(f"Effect size: {result.effect_size.cohens_d:.2f} ({result.effect_size.magnitude})")
print(f"p-value: {result.mann_whitney.p_value:.4f}")
```

---

## A/B Comparison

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
- name: Run agent eval
  run: |
    pip install "ai-agent-eval[llm]"
    python -m pytest tests/eval/ --agent-eval
```

---

## Reporters

```python
from agenteval.reporters import ConsoleReporter, MarkdownReporter, JsonReporter

scorecard = Scorecard(result)

# Rich terminal output
scorecard.print()

# Markdown (for GitHub PR comments)
MarkdownReporter().save(scorecard, path="eval_report.md")

# Structured JSON
JsonReporter().save(scorecard, path="results.json")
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

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup, testing, and PR guidelines.

---

## License

MIT — see [LICENSE](LICENSE).
