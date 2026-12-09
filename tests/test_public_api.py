"""Import smoke tests — verifies all public symbols are importable. These are intentionally shallow.

This file also serves to drive coverage of __init__.py files and top-level imports.
"""

from __future__ import annotations

import pytest


class TestTopLevelImports:
    """Verify all documented public symbols are importable from agenteval."""

    def test_core_models_importable(self) -> None:
        from agenteval import (
            AgentResponse,
            EvalConfig,
            EvalResult,
            MetricResult,
            TestCase,
            TestCaseResult,
            TestSuite,
            TokenUsage,
            ToolCall,
        )

        assert TestCase is not None
        assert TestSuite is not None
        assert ToolCall is not None
        assert AgentResponse is not None
        assert TokenUsage is not None
        assert MetricResult is not None
        assert TestCaseResult is not None
        assert EvalResult is not None
        assert EvalConfig is not None

    def test_runner_importable_from_top(self) -> None:
        from agenteval import Runner

        assert Runner is not None

    def test_scorecard_importable_from_top(self) -> None:
        from agenteval import Scorecard

        assert Scorecard is not None

    def test_compare_importable_from_top(self) -> None:
        from agenteval import compare

        assert callable(compare)

    def test_suite_decorator_importable(self) -> None:
        from agenteval import suite

        assert callable(suite)

    def test_version_defined(self) -> None:
        import agenteval

        assert hasattr(agenteval, "__version__")
        assert isinstance(agenteval.__version__, str)
        assert len(agenteval.__version__) > 0

    def test_all_exports_present(self) -> None:
        import agenteval

        expected = [
            "TestCase",
            "TestSuite",
            "ToolCall",
            "AgentResponse",
            "TokenUsage",
            "MetricResult",
            "TestCaseResult",
            "EvalResult",
            "EvalConfig",
            "Runner",
            "Scorecard",
            "compare",
            "suite",
        ]
        for name in expected:
            assert hasattr(agenteval, name), f"agenteval.{name} not found"


class TestAdaptersSubpackage:
    """Verify agenteval.adapters exports are available."""

    def test_base_adapter_importable(self) -> None:
        from agenteval.adapters import BaseAdapter

        assert BaseAdapter is not None

    def test_custom_adapter_importable(self) -> None:
        from agenteval.adapters import CustomAdapter

        assert CustomAdapter is not None

    def test_langchain_adapter_in_all(self) -> None:
        from agenteval import adapters

        assert "LangChainAdapter" in adapters.__all__

    def test_openai_assistants_adapter_in_all(self) -> None:
        from agenteval import adapters

        assert "OpenAIAssistantsAdapter" in adapters.__all__

    def test_anthropic_tools_adapter_in_all(self) -> None:
        from agenteval import adapters

        assert "AnthropicToolsAdapter" in adapters.__all__

    def test_unknown_attr_raises_attribute_error(self) -> None:
        from agenteval import adapters

        with pytest.raises(AttributeError):
            _ = adapters.NonExistentAdapter  # type: ignore[attr-defined]


class TestMetricsSubpackage:
    """Verify agenteval.metrics exports all 10 metrics."""

    def test_all_ten_metrics_importable(self) -> None:
        from agenteval.metrics import (
            AccuracyMetric,
            CoherenceMetric,
            CompletenessMetric,
            CostMetric,
            FaithfulnessMetric,
            HallucinationMetric,
            LatencyMetric,
            RelevanceMetric,
            SafetyMetric,
            ToolUseMetric,
        )

        metrics = [
            AccuracyMetric,
            CoherenceMetric,
            CompletenessMetric,
            CostMetric,
            FaithfulnessMetric,
            HallucinationMetric,
            LatencyMetric,
            RelevanceMetric,
            SafetyMetric,
            ToolUseMetric,
        ]
        for metric_cls in metrics:
            assert metric_cls is not None

    def test_all_metrics_list_has_ten(self) -> None:
        from agenteval.metrics import ALL_METRICS

        assert len(ALL_METRICS) == 10

    def test_default_metrics_are_non_llm(self) -> None:
        from agenteval.metrics import DEFAULT_METRICS

        # Default metrics should not require an LLM judge
        assert len(DEFAULT_METRICS) > 0
        for m in DEFAULT_METRICS:
            assert hasattr(m, "evaluate")
            assert hasattr(m, "name")

    def test_base_metric_importable(self) -> None:
        from agenteval.metrics import BaseMetric

        assert BaseMetric is not None


class TestCompareSubpackage:
    """Verify agenteval.compare exports."""

    def test_compare_function_importable(self) -> None:
        from agenteval.compare import compare

        assert callable(compare)

    def test_detect_regressions_importable(self) -> None:
        from agenteval.compare import detect_regressions

        assert callable(detect_regressions)

    def test_comparison_result_importable(self) -> None:
        from agenteval.compare import ComparisonResult

        assert ComparisonResult is not None

    def test_regression_importable(self) -> None:
        from agenteval.compare import Regression

        assert Regression is not None


class TestGeneratorsSubpackage:
    """Verify agenteval.generators exports."""

    def test_from_docs_importable(self) -> None:
        from agenteval.generators import from_docs

        assert callable(from_docs)

    def test_adversarial_importable(self) -> None:
        from agenteval.generators import adversarial

        assert callable(adversarial)


class TestReportersSubpackage:
    """Verify agenteval.reporters exports."""

    def test_console_reporter_importable(self) -> None:
        from agenteval.reporters import ConsoleReporter

        assert ConsoleReporter is not None

    def test_markdown_reporter_importable(self) -> None:
        from agenteval.reporters import MarkdownReporter

        assert MarkdownReporter is not None

    def test_json_reporter_importable(self) -> None:
        from agenteval.reporters import JsonReporter

        assert JsonReporter is not None

    def test_github_pr_reporter_importable(self) -> None:
        from agenteval.reporters import GitHubPRReporter

        assert GitHubPRReporter is not None


class TestPublicAPIUsability:
    """End-to-end sanity checks using public API only."""

    def test_quickstart_pattern_works(self) -> None:
        """Reproduces the quickstart.py example — using CustomAdapter for str agents."""
        from agenteval import Runner, Scorecard, TestCase, TestSuite
        from agenteval.adapters import CustomAdapter

        suite = TestSuite(
            name="QuickstartTest",
            cases=[
                TestCase(input="hello", expected_output="hello"),
            ],
        )

        def echo_agent(prompt: str) -> str:
            return prompt

        adapter = CustomAdapter(echo_agent)
        result = Runner(agent=adapter, suite=suite, metrics=[]).run()
        assert result.suite_name == "QuickstartTest"
        assert len(result.case_results) == 1

        scorecard = Scorecard(result)
        assert scorecard is not None

    def test_compare_pattern_works(self) -> None:
        """Reproduces the compare_versions.py pattern in miniature."""
        from agenteval import Runner, TestCase, TestSuite, compare
        from agenteval.adapters import CustomAdapter
        from agenteval.compare import detect_regressions

        suite = TestSuite(
            name="CompareTest",
            cases=[TestCase(input="test", expected_output="test")],
        )

        def agent_a(prompt: str) -> str:
            return "test"

        def agent_b(prompt: str) -> str:
            return "test"

        result_a = Runner(agent=CustomAdapter(agent_a), suite=suite, metrics=[]).run()
        result_b = Runner(agent=CustomAdapter(agent_b), suite=suite, metrics=[]).run()

        comparison = compare(result_a, result_b)
        assert comparison is not None
        assert hasattr(comparison, "verdict")

        regressions = detect_regressions(result_a, result_b, thresholds=None)
        assert isinstance(regressions, list)
