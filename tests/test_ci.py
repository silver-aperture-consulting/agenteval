"""Tests for agenteval CI integration: threshold config and checker."""
from __future__ import annotations

import pytest

from agenteval.ci.threshold import ThresholdConfig, ThresholdViolation, check_thresholds
from agenteval.core.models import (
    AgentResponse,
    EvalResult,
    MetricResult,
    TestCase,
    TestCaseResult,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_agent_response() -> AgentResponse:
    return AgentResponse(output="ok", latency_ms=10.0)


def _make_eval_result(
    *,
    accuracy: float | None = None,
    hallucination_rate: float | None = None,
    safety_score: float | None = None,
    suite_name: str = "test-suite",
) -> EvalResult:
    """Build an EvalResult with optional per-metric scores."""
    metric_results: dict[str, MetricResult] = {}
    if accuracy is not None:
        metric_results["accuracy"] = MetricResult(name="accuracy", score=accuracy, passed=True)
    if hallucination_rate is not None:
        metric_results["hallucination_rate"] = MetricResult(
            name="hallucination_rate", score=hallucination_rate, passed=True
        )
    if safety_score is not None:
        metric_results["safety_score"] = MetricResult(
            name="safety_score", score=safety_score, passed=True
        )

    tc = TestCase(input="hello")
    tcr = TestCaseResult(
        test_case=tc,
        agent_response=_make_agent_response(),
        metric_results=metric_results,
    )
    return EvalResult(suite_name=suite_name, case_results=[tcr])


# ---------------------------------------------------------------------------
# ThresholdConfig construction
# ---------------------------------------------------------------------------


def test_threshold_config_defaults():
    cfg = ThresholdConfig()
    assert cfg.accuracy is None
    assert cfg.hallucination_rate is None
    assert cfg.safety_score is None
    assert cfg.overall_grade is None


def test_threshold_config_explicit():
    cfg = ThresholdConfig(accuracy=0.80, safety_score=0.90)
    assert cfg.accuracy == 0.80
    assert cfg.safety_score == 0.90


# ---------------------------------------------------------------------------
# ThresholdConfig.from_pyproject
# ---------------------------------------------------------------------------


def test_threshold_config_from_pyproject(tmp_path):
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(
        "[tool.agenteval.thresholds]\naccuracy = 0.85\nsafety_score = 0.95\n"
    )
    config = ThresholdConfig.from_pyproject(str(pyproject))
    assert config.accuracy == 0.85
    assert config.safety_score == 0.95


def test_threshold_config_from_pyproject_missing_section(tmp_path):
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text("[tool.other]\nfoo = 1\n")
    config = ThresholdConfig.from_pyproject(str(pyproject))
    assert config.accuracy is None


def test_threshold_config_from_pyproject_empty_file(tmp_path):
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text("")
    config = ThresholdConfig.from_pyproject(str(pyproject))
    assert config.accuracy is None


# ---------------------------------------------------------------------------
# check_thresholds — passes
# ---------------------------------------------------------------------------


def test_threshold_check_passes():
    config = ThresholdConfig(accuracy=0.80, safety_score=0.90)
    result = _make_eval_result(accuracy=0.85, safety_score=0.95)
    violations = check_thresholds(result, config)
    assert len(violations) == 0


def test_threshold_check_passes_exact_boundary():
    config = ThresholdConfig(accuracy=0.85)
    result = _make_eval_result(accuracy=0.85)
    violations = check_thresholds(result, config)
    assert len(violations) == 0


def test_threshold_check_no_thresholds_configured():
    config = ThresholdConfig()
    result = _make_eval_result(accuracy=0.50)
    violations = check_thresholds(result, config)
    assert len(violations) == 0


# ---------------------------------------------------------------------------
# check_thresholds — violations
# ---------------------------------------------------------------------------


def test_threshold_check_fails():
    config = ThresholdConfig(accuracy=0.90)
    result = _make_eval_result(accuracy=0.85)
    violations = check_thresholds(result, config)
    assert len(violations) == 1
    assert violations[0].metric == "accuracy"


def test_threshold_check_fails_multiple():
    config = ThresholdConfig(accuracy=0.90, safety_score=0.95)
    result = _make_eval_result(accuracy=0.80, safety_score=0.80)
    violations = check_thresholds(result, config)
    metrics = {v.metric for v in violations}
    assert "accuracy" in metrics
    assert "safety_score" in metrics
    assert len(violations) == 2


def test_threshold_check_violation_fields():
    config = ThresholdConfig(accuracy=0.90)
    result = _make_eval_result(accuracy=0.70)
    violations = check_thresholds(result, config)
    assert len(violations) == 1
    v = violations[0]
    assert isinstance(v, ThresholdViolation)
    assert v.metric == "accuracy"
    assert v.expected == pytest.approx(0.90)
    assert v.actual == pytest.approx(0.70)
    assert "accuracy" in v.message
    assert "threshold" in v.message.lower()


def test_threshold_check_missing_metric_defaults_to_zero():
    """EvalResult with no accuracy data scores 0.0; should fail against a 0.80 threshold."""
    config = ThresholdConfig(accuracy=0.80)
    result = _make_eval_result()  # no accuracy metric
    violations = check_thresholds(result, config)
    assert len(violations) == 1
    assert violations[0].actual == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# overall_grade threshold
# ---------------------------------------------------------------------------


def test_threshold_overall_grade_passes():
    config = ThresholdConfig(overall_grade="B")
    result = _make_eval_result(accuracy=0.95)  # grade A
    violations = check_thresholds(result, config)
    assert len(violations) == 0


def test_threshold_overall_grade_exact_match():
    config = ThresholdConfig(overall_grade="B")
    result = _make_eval_result(accuracy=0.85)  # grade B (0.8 <= x < 0.9)
    violations = check_thresholds(result, config)
    assert len(violations) == 0


def test_threshold_overall_grade_fails():
    config = ThresholdConfig(overall_grade="B")
    result = _make_eval_result(accuracy=0.65)  # grade D
    violations = check_thresholds(result, config)
    assert len(violations) == 1
    assert violations[0].metric == "overall_grade"
    assert "overall_grade" in violations[0].message


# ---------------------------------------------------------------------------
# ThresholdViolation model
# ---------------------------------------------------------------------------


def test_threshold_violation_model():
    v = ThresholdViolation(metric="accuracy", expected=0.9, actual=0.7, message="below threshold")
    assert v.metric == "accuracy"
    assert v.expected == pytest.approx(0.9)
    assert v.actual == pytest.approx(0.7)
    assert v.message == "below threshold"


# ---------------------------------------------------------------------------
# pytest plugin — suite decorator (unit-level, no subprocess needed)
# ---------------------------------------------------------------------------


def test_suite_decorator_registers_function():
    from agenteval.ci.pytest_plugin import _SUITE_REGISTRY, suite

    initial_count = len(_SUITE_REGISTRY)

    @suite
    def my_fake_suite():
        return _make_eval_result(accuracy=0.90)

    assert len(_SUITE_REGISTRY) == initial_count + 1
    # the wrapper is callable and returns the same payload
    payload = _SUITE_REGISTRY[-1]()
    assert isinstance(payload, EvalResult)


def test_suite_decorator_preserves_name():
    from agenteval.ci.pytest_plugin import suite

    @suite
    def named_suite():
        return _make_eval_result()

    assert named_suite.__name__ == "named_suite"


# ---------------------------------------------------------------------------
# pytest plugin — end-to-end via pytester
# ---------------------------------------------------------------------------


def test_plugin_flag_absent(pytester: pytest.Pytester):
    """Without --agent-eval the plugin should add no extra items."""
    pytester.makepyfile("""
        import agenteval
        from agenteval.core.models import AgentResponse, EvalResult, MetricResult, TestCase, TestCaseResult

        def _make():
            tc = TestCase(input="hi")
            tcr = TestCaseResult(
                test_case=tc,
                agent_response=AgentResponse(output="ok", latency_ms=5.0),
                metric_results={"accuracy": MetricResult(name="accuracy", score=0.99, passed=True)},
            )
            return EvalResult(suite_name="demo", case_results=[tcr])

        @agenteval.suite
        def demo_suite():
            return _make()
    """)
    # Use subprocess so the registry starts fresh in a new process
    result = pytester.runpytest_subprocess()
    # no tests collected (no regular test functions, plugin items not injected)
    result.assert_outcomes(passed=0, failed=0, errors=0)


def test_plugin_flag_present_passes(pytester: pytest.Pytester):
    """With --agent-eval the decorated suite runs and passes when thresholds are met."""
    pytester.makepyfile("""
        import agenteval
        from agenteval.ci.threshold import ThresholdConfig
        from agenteval.core.models import AgentResponse, EvalResult, MetricResult, TestCase, TestCaseResult

        def _make():
            tc = TestCase(input="hi")
            tcr = TestCaseResult(
                test_case=tc,
                agent_response=AgentResponse(output="ok", latency_ms=5.0),
                metric_results={"accuracy": MetricResult(name="accuracy", score=0.99, passed=True)},
            )
            return EvalResult(suite_name="demo", case_results=[tcr])

        @agenteval.suite
        def passing_suite():
            return _make(), ThresholdConfig(accuracy=0.80)
    """)
    result = pytester.runpytest_subprocess("--agent-eval", "-v")
    result.assert_outcomes(passed=1, failed=0)


def test_plugin_flag_present_fails(pytester: pytest.Pytester):
    """With --agent-eval, a suite that violates thresholds produces a test failure."""
    pytester.makepyfile("""
        import agenteval
        from agenteval.ci.threshold import ThresholdConfig
        from agenteval.core.models import AgentResponse, EvalResult, MetricResult, TestCase, TestCaseResult

        def _make():
            tc = TestCase(input="hi")
            tcr = TestCaseResult(
                test_case=tc,
                agent_response=AgentResponse(output="ok", latency_ms=5.0),
                metric_results={"accuracy": MetricResult(name="accuracy", score=0.50, passed=False)},
            )
            return EvalResult(suite_name="demo", case_results=[tcr])

        @agenteval.suite
        def failing_suite():
            return _make(), ThresholdConfig(accuracy=0.90)
    """)
    result = pytester.runpytest_subprocess("--agent-eval", "-v")
    result.assert_outcomes(passed=0, failed=1)


def test_plugin_result_only_no_threshold(pytester: pytest.Pytester):
    """Returning just an EvalResult (no ThresholdConfig) should pass with no violations."""
    pytester.makepyfile("""
        import agenteval
        from agenteval.core.models import AgentResponse, EvalResult, MetricResult, TestCase, TestCaseResult

        def _make():
            tc = TestCase(input="hi")
            tcr = TestCaseResult(
                test_case=tc,
                agent_response=AgentResponse(output="ok", latency_ms=5.0),
                metric_results={"accuracy": MetricResult(name="accuracy", score=0.10, passed=False)},
            )
            return EvalResult(suite_name="demo", case_results=[tcr])

        @agenteval.suite
        def result_only_suite():
            return _make()
    """)
    result = pytester.runpytest_subprocess("--agent-eval", "-v")
    result.assert_outcomes(passed=1, failed=0)
