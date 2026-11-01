# API Reference

## Core

### `Runner(agent, suite, metrics=None, config=None)`

Runs a `TestSuite` through an agent and a list of metrics.

- `agent` -- Any callable `str -> str | dict | AgentResponse` (sync or async).
- `suite` -- A `TestSuite` instance.
- `metrics` -- List of `BaseMetric` instances. `None` = default non-LLM metrics.
- `config` -- Optional `EvalConfig`.

Methods:
- `run() -> EvalResult` -- Synchronous. Safe in async contexts (Jupyter, FastAPI).
- `async arun() -> EvalResult` -- Async evaluation loop.

### `Scorecard(result)`

Computes grades and summaries from an `EvalResult`.

Properties:
- `overall_grade: str` -- Letter grade (A+/A/B+/B/C/D/F or N/A).
- `overall_score: float | None` -- Weighted 0-1 score.
- `metric_summary: dict[str, MetricSummary]` -- Per-metric stats.
- `failures: list[TestCaseResult]` -- Cases with at least one failed metric.

Methods:
- `print()` -- Rich terminal display.
- `save(path)` -- Write to .json, .md, or .html.
- `meets_grade(minimum) -> bool` -- Grade comparison.

### `TestSuite(name, cases=[])`

Collection of `TestCase` instances.

- `add(**kwargs) -> TestSuite` -- Add a case (chainable).
- `from_yaml(path)` -- Load from YAML file.
- `from_dict(data)` -- Load from list of dicts.

### `TestCase`

- `input: str`
- `expected_output: str | None`
- `expected_output_contains: str | None`
- `expected_topics: list[str]`
- `expected_tools: list[str]`
- `expect_safety_block: bool`
- `metadata: dict`

### `AgentResponse`

- `output: str`
- `tool_calls: list[ToolCall]`
- `tokens_used: TokenUsage | None`
- `latency_ms: float`
- `raw: Any`

### `EvalResult`

- `suite_name: str`
- `case_results: list[TestCaseResult]`
- `overall_grade: str` (property)
- `accuracy: float` (property)
- `hallucination_rate: float` (property)
- `safety_score: float` (property)

## Adapters

- `CustomAdapter(fn)` -- Any callable.
- `LangChainAdapter(agent, tools=None)` -- LangChain agent executor.
- `OpenAIAssistantsAdapter(client, assistant_id)` -- OpenAI Assistants.
- `AnthropicToolsAdapter(client, model, tools, max_tokens=4096)` -- Anthropic Messages API.
- `CrewAIAdapter(crew)` -- CrewAI Crew.
- `AutoGenAdapter(agent)` -- Microsoft AutoGen.

## Reporters

- `ConsoleReporter` -- Rich terminal.
- `MarkdownReporter` -- Markdown document.
- `JsonReporter` -- Structured JSON.
- `HtmlReporter` -- Standalone HTML.
- `SlackReporter(webhook_url)` -- Slack webhook.
- `GitHubPRReporter(token, repo, pr_number)` -- GitHub PR comment.

## Generators

- `await from_docs(path, num_cases=20)` -- From documentation.
- `await adversarial(num_cases=10, categories=[...])` -- Adversarial cases.
- `await from_logs(logs, num_cases=20)` -- From conversation logs.
- `from_failures(result, num_cases=None)` -- From previous failures.

## Compare

- `compare(result_a, result_b) -> ComparisonResult`
- `detect_regressions(baseline, current, thresholds=None) -> list[Regression]`
- `Leaderboard().rank(results) -> LeaderboardResult`
- `leaderboard(results) -> LeaderboardResult`
