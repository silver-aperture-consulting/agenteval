"""Tests for Enhancement 4: Statistical Regression Detection — 30 tests."""
from __future__ import annotations

import pytest

from agenteval.compare.statistics import (
    StatisticalComparison,
)

# ===========================================================================
# Bootstrap CI tests (7)
# ===========================================================================

class TestBootstrapCI:
    @pytest.fixture
    def comp(self) -> StatisticalComparison:
        return StatisticalComparison(seed=42)

    def test_identical_distributions(self, comp: StatisticalComparison) -> None:
        a = [0.5] * 50
        b = [0.5] * 50
        result = comp.bootstrap_ci(a, b)
        assert result.mean_diff == pytest.approx(0.0, abs=0.01)
        assert result.ci_lower <= 0 <= result.ci_upper

    def test_clearly_different(self, comp: StatisticalComparison) -> None:
        a = [0.3] * 100
        b = [0.8] * 100
        result = comp.bootstrap_ci(a, b)
        assert result.mean_diff == pytest.approx(0.5, abs=0.01)
        assert result.ci_lower > 0
        assert result.significant is True

    def test_known_difference(self, comp: StatisticalComparison) -> None:
        a = [1.0, 2.0, 3.0, 4.0, 5.0] * 20
        b = [3.0, 4.0, 5.0, 6.0, 7.0] * 20
        result = comp.bootstrap_ci(a, b)
        assert result.mean_diff == pytest.approx(2.0, abs=0.3)

    def test_single_element(self, comp: StatisticalComparison) -> None:
        result = comp.bootstrap_ci([1.0], [2.0])
        assert result.mean_diff == pytest.approx(1.0)

    def test_empty_raises(self, comp: StatisticalComparison) -> None:
        with pytest.raises(ValueError):
            comp.bootstrap_ci([], [1.0])
        with pytest.raises(ValueError):
            comp.bootstrap_ci([1.0], [])

    def test_reproducibility_with_seed(self) -> None:
        a = [0.1, 0.2, 0.3, 0.4, 0.5] * 10
        b = [0.3, 0.4, 0.5, 0.6, 0.7] * 10
        r1 = StatisticalComparison(seed=99).bootstrap_ci(a, b, n_bootstrap=1000)
        r2 = StatisticalComparison(seed=99).bootstrap_ci(a, b, n_bootstrap=1000)
        assert r1.mean_diff == pytest.approx(r2.mean_diff)
        assert r1.ci_lower == pytest.approx(r2.ci_lower)

    def test_ci_level(self, comp: StatisticalComparison) -> None:
        a = [0.5] * 50
        b = [0.6] * 50
        result = comp.bootstrap_ci(a, b, ci=0.99)
        assert result.ci_level == 0.99


# ===========================================================================
# Mann-Whitney U tests (6)
# ===========================================================================

class TestMannWhitney:
    @pytest.fixture
    def comp(self) -> StatisticalComparison:
        return StatisticalComparison(seed=42)

    def test_identical_distributions(self, comp: StatisticalComparison) -> None:
        a = [1.0, 2.0, 3.0, 4.0, 5.0]
        b = [1.0, 2.0, 3.0, 4.0, 5.0]
        result = comp.mann_whitney(a, b)
        assert result.p_value > 0.05
        assert result.significant is False

    def test_clearly_different(self, comp: StatisticalComparison) -> None:
        a = list(range(1, 51))
        b = list(range(51, 101))
        result = comp.mann_whitney(a, b)
        assert result.p_value < 0.05
        assert result.significant is True

    def test_small_samples(self, comp: StatisticalComparison) -> None:
        a = [1.0, 2.0, 3.0]
        b = [4.0, 5.0, 6.0]
        result = comp.mann_whitney(a, b)
        assert isinstance(result.u_statistic, float)
        assert 0 <= result.p_value <= 1

    def test_large_samples(self, comp: StatisticalComparison) -> None:
        a = [float(i) for i in range(100)]
        b = [float(i + 50) for i in range(100)]
        result = comp.mann_whitney(a, b)
        assert result.significant is True

    def test_empty_raises(self, comp: StatisticalComparison) -> None:
        with pytest.raises(ValueError):
            comp.mann_whitney([], [1.0])

    def test_alpha_parameter(self, comp: StatisticalComparison) -> None:
        a = [1.0, 2.0, 3.0]
        b = [2.0, 3.0, 4.0]
        result = comp.mann_whitney(a, b, alpha=0.01)
        assert result.alpha == 0.01


# ===========================================================================
# Effect size tests (6)
# ===========================================================================

class TestEffectSize:
    @pytest.fixture
    def comp(self) -> StatisticalComparison:
        return StatisticalComparison(seed=42)

    def test_negligible(self, comp: StatisticalComparison) -> None:
        a = [5.0, 5.1, 4.9, 5.0, 5.05] * 10
        b = [5.0, 5.1, 4.9, 5.0, 5.05] * 10
        result = comp.effect_size(a, b)
        assert result.magnitude == "negligible"
        assert abs(result.cohens_d) < 0.2

    def test_small(self, comp: StatisticalComparison) -> None:
        a = [5.0] * 50
        b = [5.3] * 50
        # With identical values, sd approaches 0, so create slight variance
        a = [4.5 + i * 0.02 for i in range(50)]
        b = [4.8 + i * 0.02 for i in range(50)]
        result = comp.effect_size(a, b)
        assert abs(result.cohens_d) >= 0.2

    def test_large(self, comp: StatisticalComparison) -> None:
        a = [1.0, 1.5, 2.0, 2.5, 3.0] * 10
        b = [5.0, 5.5, 6.0, 6.5, 7.0] * 10
        result = comp.effect_size(a, b)
        assert result.magnitude == "large"
        assert abs(result.cohens_d) >= 0.8

    def test_identical_returns_zero(self, comp: StatisticalComparison) -> None:
        a = [1.0, 2.0, 3.0]
        result = comp.effect_size(a, a.copy())
        assert result.cohens_d == pytest.approx(0.0)
        assert result.magnitude == "negligible"

    def test_zero_variance(self, comp: StatisticalComparison) -> None:
        a = [5.0, 5.0, 5.0]
        b = [5.0, 5.0, 5.0]
        result = comp.effect_size(a, b)
        assert result.cohens_d == pytest.approx(0.0)

    def test_too_few_elements_raises(self, comp: StatisticalComparison) -> None:
        with pytest.raises(ValueError):
            comp.effect_size([1.0], [2.0])


# ===========================================================================
# is_regression tests (6)
# ===========================================================================

class TestIsRegression:
    @pytest.fixture
    def comp(self) -> StatisticalComparison:
        return StatisticalComparison(seed=42)

    def test_clear_regression(self, comp: StatisticalComparison) -> None:
        a = [0.9, 0.85, 0.88, 0.92, 0.87] * 20
        b = [0.5, 0.45, 0.48, 0.52, 0.47] * 20
        result = comp.is_regression(a, b)
        assert result.is_regression is True
        assert result.recommendation == "reject"
        assert result.mean_b < result.mean_a

    def test_clear_improvement(self, comp: StatisticalComparison) -> None:
        a = [0.5, 0.45, 0.48, 0.52, 0.47] * 20
        b = [0.9, 0.85, 0.88, 0.92, 0.87] * 20
        result = comp.is_regression(a, b)
        assert result.is_regression is False
        assert result.recommendation == "deploy"

    def test_identical_scores(self, comp: StatisticalComparison) -> None:
        a = [0.7, 0.7, 0.7, 0.7, 0.7] * 20
        b = [0.7, 0.7, 0.7, 0.7, 0.7] * 20
        result = comp.is_regression(a, b)
        assert result.is_regression is False
        assert result.recommendation == "deploy"

    def test_different_sample_sizes(self, comp: StatisticalComparison) -> None:
        a = [0.8] * 50
        b = [0.3] * 10
        result = comp.is_regression(a, b)
        assert result.n_a == 50
        assert result.n_b == 10

    def test_borderline_no_regression(self, comp: StatisticalComparison) -> None:
        a = [0.5, 0.6, 0.55, 0.52, 0.58] * 10
        b = [0.49, 0.59, 0.54, 0.51, 0.57] * 10
        result = comp.is_regression(a, b)
        # Tiny difference — should not flag as regression
        assert result.is_regression is False

    def test_details_string(self, comp: StatisticalComparison) -> None:
        a = [0.8] * 20
        b = [0.3] * 20
        result = comp.is_regression(a, b)
        assert "mean_a" in result.details
        assert "Cohen's d" in result.details


# ===========================================================================
# compare_multiple_metrics tests (5)
# ===========================================================================

class TestCompareMultipleMetrics:
    @pytest.fixture
    def comp(self) -> StatisticalComparison:
        return StatisticalComparison(seed=42)

    def test_single_metric(self, comp: StatisticalComparison) -> None:
        metrics_a = {"accuracy": [0.9] * 50}
        metrics_b = {"accuracy": [0.4] * 50}
        results = comp.compare_multiple_metrics(metrics_a, metrics_b)
        assert "accuracy" in results

    def test_multiple_bonferroni(self, comp: StatisticalComparison) -> None:
        metrics_a = {
            "accuracy": [0.9] * 50,
            "safety": [0.95] * 50,
        }
        metrics_b = {
            "accuracy": [0.4] * 50,
            "safety": [0.4] * 50,
        }
        results = comp.compare_multiple_metrics(
            metrics_a, metrics_b, correction="bonferroni"
        )
        assert len(results) == 2

    def test_multiple_holm(self, comp: StatisticalComparison) -> None:
        metrics_a = {
            "accuracy": [0.9] * 50,
            "safety": [0.95] * 50,
        }
        metrics_b = {
            "accuracy": [0.4] * 50,
            "safety": [0.4] * 50,
        }
        results = comp.compare_multiple_metrics(
            metrics_a, metrics_b, correction="holm"
        )
        assert len(results) == 2

    def test_no_common_metrics(self, comp: StatisticalComparison) -> None:
        metrics_a = {"accuracy": [0.9] * 10}
        metrics_b = {"safety": [0.9] * 10}
        results = comp.compare_multiple_metrics(metrics_a, metrics_b)
        assert results == {}

    def test_all_pass(self, comp: StatisticalComparison) -> None:
        metrics_a = {"accuracy": [0.7] * 50}
        metrics_b = {"accuracy": [0.75] * 50}
        results = comp.compare_multiple_metrics(
            metrics_a, metrics_b, correction="none"
        )
        assert results["accuracy"].is_regression is False
