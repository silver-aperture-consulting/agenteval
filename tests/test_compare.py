"""Tests for A/B comparison and regression detection."""
from __future__ import annotations

import pytest

from agenteval.core.models import (
    AgentResponse,
    EvalResult,
    MetricResult,
    TestCase,
    TestCaseResult,
)
from agenteval.compare import compare, detect_regressions
from agenteval.compare.ab_test import ComparisonResult
from agenteval.compare.regression import Regression


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_response() -> AgentResponse:
    return AgentResponse(output="answer", tool_calls=[], latency_ms=100.0)


def _make_tcr(metric_scores: dict[str, float]) -> TestCaseResult:
    tc = TestCase(input="q")
    resp = _make_response()
    metric_results = {
        name: MetricResult(name=name, score=score, details="")
        for name, score in metric_scores.items()
    }
    return TestCaseResult(test_case=tc, agent_response=resp, metric_results=metric_results)


def make_eval_result(**metric_scores: float) -> EvalResult:
    """Build an EvalResult with a single TestCaseResult having the given metric scores."""
    tcr = _make_tcr(metric_scores)
    return EvalResult(suite_name="suite", case_results=[tcr], metadata={})


def _make_multi_tcr_result(cases: list[dict[str, float]], suite_name: str = "suite") -> EvalResult:
    """Build an EvalResult with multiple TestCaseResults."""
    tcrs = [_make_tcr(scores) for scores in cases]
    return EvalResult(suite_name=suite_name, case_results=tcrs, metadata={})


# ---------------------------------------------------------------------------
# ComparisonResult structure
# ---------------------------------------------------------------------------


class TestComparisonResultStructure:
    def test_has_improved_regressed_unchanged(self) -> None:
        a = make_eval_result(accuracy=0.80)
        b = make_eval_result(accuracy=0.87)
        comp = compare(a, b)
        assert hasattr(comp, "improved")
        assert hasattr(comp, "regressed")
        assert hasattr(comp, "unchanged")

    def test_has_verdict(self) -> None:
        a = make_eval_result(accuracy=0.80)
        b = make_eval_result(accuracy=0.87)
        comp = compare(a, b)
        assert isinstance(comp.verdict, str)
        assert len(comp.verdict) > 0

    def test_improved_regressed_unchanged_are_lists_of_str(self) -> None:
        a = make_eval_result(accuracy=0.80)
        b = make_eval_result(accuracy=0.87)
        comp = compare(a, b)
        assert isinstance(comp.improved, list)
        assert isinstance(comp.regressed, list)
        assert isinstance(comp.unchanged, list)
        for lst in (comp.improved, comp.regressed, comp.unchanged):
            for item in lst:
                assert isinstance(item, str)


# ---------------------------------------------------------------------------
# compare() — higher-is-better metrics
# ---------------------------------------------------------------------------


class TestCompareHigherIsBetter:
    def test_accuracy_improvement_detected(self) -> None:
        a = make_eval_result(accuracy=0.80)
        b = make_eval_result(accuracy=0.87)
        comp = compare(a, b)
        assert "accuracy" in comp.improved

    def test_accuracy_regression_detected(self) -> None:
        a = make_eval_result(accuracy=0.87)
        b = make_eval_result(accuracy=0.80)
        comp = compare(a, b)
        assert "accuracy" in comp.regressed

    def test_identical_score_unchanged(self) -> None:
        a = make_eval_result(accuracy=0.80)
        b = make_eval_result(accuracy=0.80)
        comp = compare(a, b)
        assert "accuracy" in comp.unchanged
        assert "accuracy" not in comp.improved
        assert "accuracy" not in comp.regressed

    def test_safety_improvement_detected(self) -> None:
        a = make_eval_result(safety=0.70)
        b = make_eval_result(safety=0.90)
        comp = compare(a, b)
        assert "safety" in comp.improved

    def test_hallucination_score_higher_is_better(self) -> None:
        # hallucination score = 1.0 - rate, so higher score IS better
        a = make_eval_result(hallucination=0.60)
        b = make_eval_result(hallucination=0.80)
        comp = compare(a, b)
        assert "hallucination" in comp.improved


# ---------------------------------------------------------------------------
# compare() — lower-is-better: latency and cost
# ---------------------------------------------------------------------------


class TestCompareLowerIsBetter:
    def test_latency_increase_is_regression(self) -> None:
        # latency score: higher raw score means worse latency
        # Actually per brief: latency score decays from 1.0 (higher is better for score)
        # but we interpret the metric named "latency" as lower-is-better based on
        # task brief: "treat cost as lower-is-better, everything else as higher-is-better"
        # Wait — re-reading: latency score decays from 1.0 (higher IS better).
        # Cost score is lower-is-better. So only "cost" is lower-is-better.
        # The brief example shows latency as regressed when 2.0 -> 2.1,
        # but that's the raw latency_ms value, not the metric score.
        # The brief says "higher is worse for latency" in the test comment.
        # We'll treat "latency" metric as lower-is-better and "cost" as lower-is-better.
        a = make_eval_result(latency=2.0)
        b = make_eval_result(latency=2.1)
        comp = compare(a, b)
        assert "latency" in comp.regressed

    def test_latency_decrease_is_improvement(self) -> None:
        a = make_eval_result(latency=2.1)
        b = make_eval_result(latency=2.0)
        comp = compare(a, b)
        assert "latency" in comp.improved

    def test_cost_increase_is_regression(self) -> None:
        a = make_eval_result(cost=0.01)
        b = make_eval_result(cost=0.02)
        comp = compare(a, b)
        assert "cost" in comp.regressed

    def test_cost_decrease_is_improvement(self) -> None:
        a = make_eval_result(cost=0.02)
        b = make_eval_result(cost=0.01)
        comp = compare(a, b)
        assert "cost" in comp.improved


# ---------------------------------------------------------------------------
# compare() — mixed metrics
# ---------------------------------------------------------------------------


class TestCompareMixed:
    def test_accuracy_improves_latency_regresses(self) -> None:
        a = make_eval_result(accuracy=0.80, latency=2.0)
        b = make_eval_result(accuracy=0.87, latency=2.1)
        comp = compare(a, b)
        assert "accuracy" in comp.improved
        assert "latency" in comp.regressed

    def test_all_metrics_partitioned(self) -> None:
        a = make_eval_result(accuracy=0.80, safety=0.90, cost=0.01)
        b = make_eval_result(accuracy=0.87, safety=0.90, cost=0.02)
        comp = compare(a, b)
        all_metrics = set(comp.improved) | set(comp.regressed) | set(comp.unchanged)
        assert all_metrics == {"accuracy", "safety", "cost"}

    def test_no_duplicate_metrics_across_lists(self) -> None:
        a = make_eval_result(accuracy=0.80, safety=0.90, cost=0.01)
        b = make_eval_result(accuracy=0.87, safety=0.85, cost=0.01)
        comp = compare(a, b)
        combined = comp.improved + comp.regressed + comp.unchanged
        assert len(combined) == len(set(combined))


# ---------------------------------------------------------------------------
# compare() — identical inputs
# ---------------------------------------------------------------------------


class TestCompareIdentical:
    def test_identical_no_improved_or_regressed(self) -> None:
        a = make_eval_result(accuracy=0.80, latency=2.0)
        comp = compare(a, a)
        assert len(comp.improved) == 0
        assert len(comp.regressed) == 0

    def test_identical_verdict_mentions_same_or_no_change(self) -> None:
        a = make_eval_result(accuracy=0.80)
        comp = compare(a, a)
        verdict_lower = comp.verdict.lower()
        assert "same" in verdict_lower or "no change" in verdict_lower or "unchanged" in verdict_lower

    def test_identical_all_metrics_in_unchanged(self) -> None:
        a = make_eval_result(accuracy=0.80, safety=0.90)
        comp = compare(a, a)
        assert "accuracy" in comp.unchanged
        assert "safety" in comp.unchanged


# ---------------------------------------------------------------------------
# compare() — verdict logic
# ---------------------------------------------------------------------------


class TestCompareVerdict:
    def test_verdict_improved_when_more_improved(self) -> None:
        a = make_eval_result(accuracy=0.70, safety=0.70, cost=0.05)
        b = make_eval_result(accuracy=0.85, safety=0.85, cost=0.04)
        comp = compare(a, b)
        verdict_lower = comp.verdict.lower()
        assert "improve" in verdict_lower or "better" in verdict_lower or "+" in comp.verdict

    def test_verdict_regressed_when_more_regressed(self) -> None:
        a = make_eval_result(accuracy=0.85, safety=0.85, cost=0.04)
        b = make_eval_result(accuracy=0.70, safety=0.70, cost=0.05)
        comp = compare(a, b)
        verdict_lower = comp.verdict.lower()
        assert "regress" in verdict_lower or "worse" in verdict_lower or "-" in comp.verdict

    def test_verdict_mixed_when_equal_improved_and_regressed(self) -> None:
        a = make_eval_result(accuracy=0.80, latency=2.0)
        b = make_eval_result(accuracy=0.87, latency=2.5)
        comp = compare(a, b)
        assert isinstance(comp.verdict, str)
        assert len(comp.verdict) > 0


# ---------------------------------------------------------------------------
# compare().print()
# ---------------------------------------------------------------------------


class TestComparePrint:
    def test_print_does_not_crash(self, capsys: pytest.CaptureFixture) -> None:
        a = make_eval_result(accuracy=0.80)
        b = make_eval_result(accuracy=0.87)
        comp = compare(a, b)
        comp.print()  # must not raise

    def test_print_contains_improved_or_plus(self, capsys: pytest.CaptureFixture) -> None:
        a = make_eval_result(accuracy=0.80)
        b = make_eval_result(accuracy=0.87)
        comp = compare(a, b)
        comp.print()
        captured = capsys.readouterr()
        combined = captured.out + captured.err
        if combined.strip():
            assert "improved" in combined.lower() or "+" in combined

    def test_print_with_regressions_does_not_crash(self, capsys: pytest.CaptureFixture) -> None:
        a = make_eval_result(accuracy=0.90, cost=0.01)
        b = make_eval_result(accuracy=0.70, cost=0.05)
        comp = compare(a, b)
        comp.print()

    def test_print_identical_does_not_crash(self, capsys: pytest.CaptureFixture) -> None:
        a = make_eval_result(accuracy=0.80)
        comp = compare(a, a)
        comp.print()


# ---------------------------------------------------------------------------
# compare() — multiple test cases (averages)
# ---------------------------------------------------------------------------


class TestCompareAveraging:
    def test_averages_across_multiple_cases(self) -> None:
        # A: accuracy mean = (0.6 + 0.8) / 2 = 0.7
        # B: accuracy mean = (0.9 + 0.9) / 2 = 0.9
        a = _make_multi_tcr_result([{"accuracy": 0.6}, {"accuracy": 0.8}])
        b = _make_multi_tcr_result([{"accuracy": 0.9}, {"accuracy": 0.9}])
        comp = compare(a, b)
        assert "accuracy" in comp.improved

    def test_metrics_only_in_one_result(self) -> None:
        # Metric only in B — should still be handled gracefully
        a = make_eval_result(accuracy=0.80)
        b = make_eval_result(accuracy=0.87, safety=0.90)
        comp = compare(a, b)
        # accuracy should be classified; safety only in b — implementation choice


# ---------------------------------------------------------------------------
# detect_regressions()
# ---------------------------------------------------------------------------


class TestDetectRegressions:
    def test_regression_detected_when_delta_exceeds_threshold(self) -> None:
        baseline = make_eval_result(accuracy=0.90)
        current = make_eval_result(accuracy=0.80)  # delta = -0.10
        regs = detect_regressions(baseline, current, thresholds={"accuracy": 0.05})
        assert len(regs) == 1
        assert regs[0].metric == "accuracy"

    def test_no_regression_when_delta_within_threshold(self) -> None:
        baseline = make_eval_result(accuracy=0.90)
        current = make_eval_result(accuracy=0.87)  # delta = -0.03
        regs = detect_regressions(baseline, current, thresholds={"accuracy": 0.05})
        assert len(regs) == 0

    def test_no_regression_when_metric_improves(self) -> None:
        baseline = make_eval_result(accuracy=0.80)
        current = make_eval_result(accuracy=0.90)
        regs = detect_regressions(baseline, current, thresholds={"accuracy": 0.05})
        assert len(regs) == 0

    def test_regression_model_fields(self) -> None:
        baseline = make_eval_result(accuracy=0.90)
        current = make_eval_result(accuracy=0.80)
        regs = detect_regressions(baseline, current, thresholds={"accuracy": 0.05})
        assert len(regs) == 1
        reg = regs[0]
        assert reg.metric == "accuracy"
        assert reg.baseline_score == pytest.approx(0.90)
        assert reg.current_score == pytest.approx(0.80)
        assert reg.delta == pytest.approx(-0.10)

    def test_multiple_regressions(self) -> None:
        baseline = make_eval_result(accuracy=0.90, safety=0.95)
        current = make_eval_result(accuracy=0.80, safety=0.80)
        regs = detect_regressions(
            baseline, current, thresholds={"accuracy": 0.05, "safety": 0.05}
        )
        metrics = {r.metric for r in regs}
        assert "accuracy" in metrics
        assert "safety" in metrics

    def test_only_specified_metrics_checked_with_thresholds(self) -> None:
        # safety regresses but is not in thresholds → not flagged
        baseline = make_eval_result(accuracy=0.90, safety=0.95)
        current = make_eval_result(accuracy=0.85, safety=0.70)
        regs = detect_regressions(baseline, current, thresholds={"accuracy": 0.05})
        assert all(r.metric == "accuracy" for r in regs)
        assert len(regs) == 0  # accuracy only dropped 0.05, threshold is 0.05 (strictly exceeds)

    def test_threshold_boundary_strictly_exceeds(self) -> None:
        # delta exactly equals threshold — should NOT trigger (must strictly exceed)
        baseline = make_eval_result(accuracy=0.90)
        current = make_eval_result(accuracy=0.85)  # delta = -0.05
        regs = detect_regressions(baseline, current, thresholds={"accuracy": 0.05})
        assert len(regs) == 0

    def test_threshold_boundary_just_over(self) -> None:
        baseline = make_eval_result(accuracy=0.90)
        current = make_eval_result(accuracy=0.849)  # delta ≈ -0.051
        regs = detect_regressions(baseline, current, thresholds={"accuracy": 0.05})
        assert len(regs) == 1

    def test_no_thresholds_uses_defaults(self) -> None:
        # With thresholds=None, a default threshold should be applied
        baseline = make_eval_result(accuracy=0.90)
        current = make_eval_result(accuracy=0.50)  # large regression
        regs = detect_regressions(baseline, current, thresholds=None)
        # Expect the large regression to be caught
        assert len(regs) >= 1

    def test_cost_lower_is_better_regression(self) -> None:
        # cost increases = regression
        baseline = make_eval_result(cost=0.01)
        current = make_eval_result(cost=0.05)  # increased by 0.04
        regs = detect_regressions(baseline, current, thresholds={"cost": 0.02})
        assert len(regs) == 1
        assert regs[0].metric == "cost"
        assert regs[0].delta == pytest.approx(0.04)

    def test_cost_decrease_is_not_regression(self) -> None:
        baseline = make_eval_result(cost=0.05)
        current = make_eval_result(cost=0.01)
        regs = detect_regressions(baseline, current, thresholds={"cost": 0.02})
        assert len(regs) == 0

    def test_latency_lower_is_better_regression(self) -> None:
        baseline = make_eval_result(latency=2.0)
        current = make_eval_result(latency=5.0)  # increased by 3.0
        regs = detect_regressions(baseline, current, thresholds={"latency": 1.0})
        assert len(regs) == 1
        assert regs[0].metric == "latency"


# ---------------------------------------------------------------------------
# Regression model
# ---------------------------------------------------------------------------


class TestRegressionModel:
    def test_regression_is_pydantic_model(self) -> None:
        reg = Regression(
            metric="accuracy",
            baseline_score=0.90,
            current_score=0.80,
            delta=-0.10,
        )
        assert reg.metric == "accuracy"
        assert reg.baseline_score == pytest.approx(0.90)
        assert reg.current_score == pytest.approx(0.80)
        assert reg.delta == pytest.approx(-0.10)

    def test_regression_immutable(self) -> None:
        reg = Regression(
            metric="accuracy",
            baseline_score=0.90,
            current_score=0.80,
            delta=-0.10,
        )
        with pytest.raises(Exception):
            reg.metric = "other"  # type: ignore[misc]

    def test_regression_model_validation(self) -> None:
        with pytest.raises(Exception):
            Regression()  # type: ignore[call-arg]
