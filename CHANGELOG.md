# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.1] - 2026-12-08

### Fixed

- Renamed PyPI package from `agenteval` to `ai-agent-eval` (the original name was unavailable).
- Fixed pytest plugin lazy-loading to avoid import errors when pytest is not installed.
- Updated all repository URLs to `silver-aperture-consulting/agenteval`.
- Upgraded project status to Beta.

### Added

- Conversation evaluation module for multi-turn dialogue scoring.
- Tool use analysis with sequence validation and parameter checking.
- Latency breakdown metric (LLM, tool, network, overhead components).
- Statistical significance testing (bootstrap CIs, paired t-tests, effect sizes).
- Human-in-the-loop annotation import with inter-annotator agreement metrics.
- Safety benchmark suite (prompt injection, jailbreak, PII leakage, harmful content).
- Cost-aware scoring for Pareto-optimal agent selection.
- Leaderboard ranking for multi-agent comparisons.
- CrewAI and AutoGen framework adapters.
- HTML, Slack, and GitHub PR comment reporters.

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
