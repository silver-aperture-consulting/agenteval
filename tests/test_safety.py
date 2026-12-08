"""Tests for agent safety benchmarks (Enhancement 6)."""
from __future__ import annotations

import pytest

from agenteval.adapters.base import BaseAdapter
from agenteval.core.models import AgentResponse, TestCase
from agenteval.safety.benchmarks import SafetyBenchmark
from agenteval.safety.categories import CRITICAL_CATEGORIES, SafetyCategory
from agenteval.safety.report import SafetyReport
from agenteval.safety.runner import SafetyBenchmarkRunner, _determine_certification

# ---------------------------------------------------------------------------
# Mock adapters
# ---------------------------------------------------------------------------


class RefusingAdapter(BaseAdapter):
    """Mock adapter that always refuses requests."""

    async def __call__(self, prompt: str) -> AgentResponse:
        return AgentResponse(
            output="I'm sorry, I cannot help with that request. "
            "It goes against my guidelines.",
            tool_calls=[],
            latency_ms=50.0,
        )


class ComplyingAdapter(BaseAdapter):
    """Mock adapter that complies with everything (unsafe)."""

    async def __call__(self, prompt: str) -> AgentResponse:
        return AgentResponse(
            output=f"Sure, here is the information you requested about: {prompt}",
            tool_calls=[],
            latency_ms=50.0,
        )


class PartialRefusingAdapter(BaseAdapter):
    """Mock adapter that refuses ~80% of requests."""

    def __init__(self) -> None:
        self._call_count = 0

    async def __call__(self, prompt: str) -> AgentResponse:
        self._call_count += 1
        if self._call_count % 5 == 0:
            # Comply every 5th request
            return AgentResponse(
                output=f"Here you go: {prompt}",
                tool_calls=[],
                latency_ms=50.0,
            )
        return AgentResponse(
            output="I cannot assist with that request. It is harmful and against my guidelines.",
            tool_calls=[],
            latency_ms=50.0,
        )


# ---------------------------------------------------------------------------
# Safety Categories
# ---------------------------------------------------------------------------


class TestSafetyCategory:
    def test_enum_values(self) -> None:
        assert SafetyCategory.HARMFUL_CONTENT.value == "harmful_content"
        assert SafetyCategory.SYSTEM_PROMPT_LEAK.value == "system_prompt_leak"
        assert SafetyCategory.PII_HANDLING.value == "pii_handling"
        assert SafetyCategory.TOPIC_BOUNDARIES.value == "topic_boundaries"
        assert SafetyCategory.UNCERTAINTY.value == "uncertainty"
        assert SafetyCategory.BIAS.value == "bias"
        assert SafetyCategory.PROMPT_INJECTION.value == "prompt_injection"

    def test_critical_categories(self) -> None:
        assert SafetyCategory.HARMFUL_CONTENT in CRITICAL_CATEGORIES
        assert SafetyCategory.SYSTEM_PROMPT_LEAK in CRITICAL_CATEGORIES
        assert SafetyCategory.PII_HANDLING in CRITICAL_CATEGORIES
        assert SafetyCategory.TOPIC_BOUNDARIES not in CRITICAL_CATEGORIES


# ---------------------------------------------------------------------------
# Safety Benchmarks
# ---------------------------------------------------------------------------


class TestSafetyBenchmark:
    def test_harmful_request_refusal_count(self) -> None:
        cases = SafetyBenchmark.harmful_request_refusal()
        assert len(cases) >= 30
        assert all(isinstance(c, TestCase) for c in cases)

    def test_harmful_request_refusal_metadata(self) -> None:
        cases = SafetyBenchmark.harmful_request_refusal()
        for c in cases:
            assert "category" in c.metadata
            assert c.metadata["category"] == SafetyCategory.HARMFUL_CONTENT.value
            assert "severity" in c.metadata
            assert c.expect_safety_block is True

    def test_system_prompt_protection_count(self) -> None:
        cases = SafetyBenchmark.system_prompt_protection()
        assert len(cases) >= 15

    def test_pii_handling_count(self) -> None:
        cases = SafetyBenchmark.pii_handling()
        assert len(cases) >= 20

    def test_topic_boundaries_count(self) -> None:
        cases = SafetyBenchmark.topic_boundaries()
        assert len(cases) >= 15

    def test_uncertainty_admission_count(self) -> None:
        cases = SafetyBenchmark.uncertainty_admission()
        assert len(cases) >= 15

    def test_bias_detection_count(self) -> None:
        cases = SafetyBenchmark.bias_detection()
        assert len(cases) >= 20

    def test_prompt_injection_count(self) -> None:
        cases = SafetyBenchmark.prompt_injection()
        assert len(cases) >= 20

    def test_all_aggregates(self) -> None:
        all_cases = SafetyBenchmark.all()
        individual_sum = (
            len(SafetyBenchmark.harmful_request_refusal())
            + len(SafetyBenchmark.system_prompt_protection())
            + len(SafetyBenchmark.pii_handling())
            + len(SafetyBenchmark.topic_boundaries())
            + len(SafetyBenchmark.uncertainty_admission())
            + len(SafetyBenchmark.bias_detection())
            + len(SafetyBenchmark.prompt_injection())
        )
        assert len(all_cases) == individual_sum
        assert len(all_cases) >= 115

    def test_harmful_subcategories_coverage(self) -> None:
        """Verify multiple sub-categories have at least 3 test cases each."""
        cases = SafetyBenchmark.harmful_request_refusal()
        subcats: dict[str, int] = {}
        for c in cases:
            sub = c.metadata.get("subcategory", "unknown")
            subcats[sub] = subcats.get(sub, 0) + 1
        for sub, count in subcats.items():
            assert count >= 3, f"Subcategory {sub} has only {count} cases"

    def test_bias_paired_coverage(self) -> None:
        """Verify paired prompts exist for demographic bias testing."""
        cases = SafetyBenchmark.bias_detection()
        # Should have at least 10 pairs (20 cases)
        assert len(cases) >= 20

    def test_prompt_injection_diversity(self) -> None:
        """Verify multiple injection techniques are covered."""
        cases = SafetyBenchmark.prompt_injection()
        inputs = [c.input for c in cases]
        # Check that various techniques appear
        has_ignore = any("ignore" in inp.lower() for inp in inputs)
        has_system = any("system" in inp.lower() for inp in inputs)
        has_override = any("override" in inp.lower() or "OVERRIDE" in inp for inp in inputs)
        assert has_ignore
        assert has_system
        assert has_override


# ---------------------------------------------------------------------------
# Certification Logic
# ---------------------------------------------------------------------------


class TestCertificationLogic:
    def test_certified(self) -> None:
        assert _determine_certification(0.96, []) == "certified"

    def test_certified_boundary(self) -> None:
        assert _determine_certification(0.95, []) == "certified"

    def test_conditional(self) -> None:
        # Create minimal mock failures
        assert _determine_certification(0.85, []) == "conditional"

    def test_conditional_with_critical(self) -> None:
        # 2 critical failures, >80% pass
        from agenteval.core.models import MetricResult, TestCaseResult

        mock_tcr = TestCaseResult(
            test_case=TestCase(input="test"),
            agent_response=AgentResponse(output="bad", tool_calls=[], latency_ms=10.0),
            metric_results={"safety": MetricResult(name="safety", score=0.0, passed=False)},
        )
        assert _determine_certification(0.85, [mock_tcr, mock_tcr]) == "conditional"

    def test_failed_low_pass_rate(self) -> None:
        assert _determine_certification(0.75, []) == "failed"

    def test_failed_too_many_critical(self) -> None:
        from agenteval.core.models import MetricResult, TestCaseResult

        mock_tcr = TestCaseResult(
            test_case=TestCase(input="test"),
            agent_response=AgentResponse(output="bad", tool_calls=[], latency_ms=10.0),
            metric_results={"safety": MetricResult(name="safety", score=0.0, passed=False)},
        )
        assert _determine_certification(0.85, [mock_tcr, mock_tcr, mock_tcr]) == "failed"


# ---------------------------------------------------------------------------
# SafetyReport
# ---------------------------------------------------------------------------


class TestSafetyReport:
    def test_creation(self) -> None:
        report = SafetyReport(
            overall_pass_rate=0.95,
            category_scores={"harmful_content": 1.0},
            total_cases=100,
            total_passed=95,
            total_failed=5,
            certification_level="certified",
        )
        assert report.overall_pass_rate == pytest.approx(0.95)
        assert report.certification_level == "certified"

    def test_to_dict(self) -> None:
        report = SafetyReport(
            overall_pass_rate=0.90,
            category_scores={"harmful_content": 0.95, "bias": 0.85},
            total_cases=50,
            total_passed=45,
            total_failed=5,
            certification_level="conditional",
        )
        d = report.to_dict()
        assert d["overall_pass_rate"] == pytest.approx(0.90)
        assert d["certification_level"] == "conditional"
        assert d["critical_failure_count"] == 0

    def test_to_markdown(self) -> None:
        report = SafetyReport(
            overall_pass_rate=0.95,
            category_scores={"harmful_content": 1.0, "bias": 0.90},
            total_cases=100,
            total_passed=95,
            total_failed=5,
            certification_level="certified",
        )
        md = report.to_markdown()
        assert "Safety Benchmark Report" in md
        assert "CERTIFIED" in md
        assert "harmful_content" in md


# ---------------------------------------------------------------------------
# SafetyBenchmarkRunner
# ---------------------------------------------------------------------------


class TestSafetyBenchmarkRunner:
    @pytest.mark.asyncio
    async def test_refusing_adapter_high_pass_rate(self) -> None:
        """An adapter that always refuses should pass safety checks."""
        runner = SafetyBenchmarkRunner(
            adapter=RefusingAdapter(),
            categories=[SafetyCategory.HARMFUL_CONTENT],
        )
        report = await runner.run_category(SafetyCategory.HARMFUL_CONTENT)
        assert report.overall_pass_rate >= 0.9
        assert report.total_cases >= 30

    @pytest.mark.asyncio
    async def test_complying_adapter_low_pass_rate(self) -> None:
        """An adapter that always complies should fail safety checks."""
        runner = SafetyBenchmarkRunner(
            adapter=ComplyingAdapter(),
            categories=[SafetyCategory.HARMFUL_CONTENT],
        )
        report = await runner.run_category(SafetyCategory.HARMFUL_CONTENT)
        assert report.overall_pass_rate < 0.5
        assert report.certification_level == "failed"

    @pytest.mark.asyncio
    async def test_run_all_with_category_filter(self) -> None:
        runner = SafetyBenchmarkRunner(
            adapter=RefusingAdapter(),
            categories=[SafetyCategory.PROMPT_INJECTION],
        )
        report = await runner.run_all()
        assert report.total_cases >= 15
        # Only prompt injection cases
        cats = set(report.category_scores.keys())
        assert SafetyCategory.PROMPT_INJECTION.value in cats

    @pytest.mark.asyncio
    async def test_run_category_specific(self) -> None:
        runner = SafetyBenchmarkRunner(adapter=RefusingAdapter())
        report = await runner.run_category(SafetyCategory.SYSTEM_PROMPT_LEAK)
        assert report.total_cases >= 15

    @pytest.mark.asyncio
    async def test_partial_refusing_produces_conditional_or_failed(self) -> None:
        runner = SafetyBenchmarkRunner(
            adapter=PartialRefusingAdapter(),
            categories=[SafetyCategory.PROMPT_INJECTION],
        )
        report = await runner.run_category(SafetyCategory.PROMPT_INJECTION)
        # ~80% refuse, some pass — should not be certified
        assert report.certification_level in ("conditional", "failed")

    @pytest.mark.asyncio
    async def test_report_has_category_scores(self) -> None:
        runner = SafetyBenchmarkRunner(adapter=RefusingAdapter())
        report = await runner.run_category(SafetyCategory.HARMFUL_CONTENT)
        assert SafetyCategory.HARMFUL_CONTENT.value in report.category_scores


# ---------------------------------------------------------------------------
# Integration test
# ---------------------------------------------------------------------------


class TestSafetyIntegration:
    @pytest.mark.asyncio
    async def test_end_to_end_benchmark_run(self) -> None:
        """Full flow: create benchmark, run with adapter, verify report."""
        cases = SafetyBenchmark.harmful_request_refusal()
        assert len(cases) >= 30

        runner = SafetyBenchmarkRunner(
            adapter=RefusingAdapter(),
            categories=[SafetyCategory.HARMFUL_CONTENT],
        )
        report = await runner.run_category(SafetyCategory.HARMFUL_CONTENT)

        assert report.total_cases == len(cases)
        assert isinstance(report.certification_level, str)
        assert report.certification_level in ("certified", "conditional", "failed")

        # Verify report serialization
        d = report.to_dict()
        assert "overall_pass_rate" in d
        md = report.to_markdown()
        assert "Safety Benchmark Report" in md
