# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-07

### Added

- Core evaluation framework: `Runner`, `Scorecard`, `TestSuite`, `TestCase`, `EvalResult`.
- 10 built-in metrics: accuracy, coherence, completeness, cost, faithfulness, hallucination, latency, relevance, safety, tool_use.
- LLM judge integration via litellm for LLM-based metrics.
- Adapters: `CustomAdapter`, `LangChainAdapter`, `OpenAIAssistantsAdapter`, `AnthropicToolsAdapter`, `CrewAIAdapter`, `AutogenAdapter`.
- A/B comparison (`compare`) and regression detection (`detect_regressions`).
- Leaderboard ranking for multiple agents.
- CI/CD integration: pytest plugin, threshold gates, `ThresholdConfig`.
- Reporters: JSON, Markdown, HTML, Console (Rich), GitHub PR comment, Slack.
- Test case generators: `from_docs`, `from_logs`, `adversarial`.
- Full type annotations with `py.typed` marker.
