"""Statistical regression detection: bootstrap CI, Mann-Whitney U, Cohen's d."""

from __future__ import annotations

import math
import random
from typing import Literal

from pydantic import BaseModel, ConfigDict


class BootstrapResult(BaseModel):
    """Result of bootstrap confidence interval estimation."""

    model_config = ConfigDict(frozen=True)

    mean_diff: float
    ci_lower: float
    ci_upper: float
    ci_level: float
    n_bootstrap: int
    p_value: float
    significant: bool


class MannWhitneyResult(BaseModel):
    """Result of Mann-Whitney U test."""

    model_config = ConfigDict(frozen=True)

    u_statistic: float
    p_value: float
    significant: bool
    alpha: float


class EffectSizeResult(BaseModel):
    """Cohen's d effect size with magnitude classification."""

    model_config = ConfigDict(frozen=True)

    cohens_d: float
    magnitude: Literal["negligible", "small", "medium", "large"]


class RegressionResult(BaseModel):
    """Combined regression detection result with statistical evidence."""

    model_config = ConfigDict(frozen=True)

    is_regression: bool
    p_value: float
    effect_size: float
    effect_magnitude: Literal["negligible", "small", "medium", "large"]
    ci_lower: float
    ci_upper: float
    mean_a: float
    mean_b: float
    n_a: int
    n_b: int
    recommendation: Literal["deploy", "investigate", "reject"]
    details: str


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs)


def _variance(xs: list[float], mean_val: float) -> float:
    return sum((x - mean_val) ** 2 for x in xs) / (len(xs) - 1)


class StatisticalComparison:
    """Rigorous statistical comparison between model runs.

    All methods are pure functions operating on score lists.
    No external dependencies beyond the Python standard library.
    """

    def __init__(self, seed: int | None = None) -> None:
        self._rng = random.Random(seed)

    def bootstrap_ci(
        self,
        scores_a: list[float],
        scores_b: list[float],
        n_bootstrap: int = 10_000,
        ci: float = 0.95,
    ) -> BootstrapResult:
        """Compute bootstrap confidence interval for the difference in means."""
        if not scores_a or not scores_b:
            raise ValueError("Both score lists must be non-empty")

        n_a = len(scores_a)
        n_b = len(scores_b)
        diffs: list[float] = []

        for _ in range(n_bootstrap):
            sample_a = [scores_a[self._rng.randint(0, n_a - 1)] for _ in range(n_a)]
            sample_b = [scores_b[self._rng.randint(0, n_b - 1)] for _ in range(n_b)]
            diffs.append(_mean(sample_b) - _mean(sample_a))

        diffs.sort()
        alpha = 1.0 - ci
        lower_idx = math.floor(alpha / 2 * n_bootstrap)
        upper_idx = math.ceil((1.0 - alpha / 2) * n_bootstrap) - 1
        lower_idx = max(0, min(lower_idx, n_bootstrap - 1))
        upper_idx = max(0, min(upper_idx, n_bootstrap - 1))

        ci_lower = diffs[lower_idx]
        ci_upper = diffs[upper_idx]
        mean_diff = _mean(diffs)

        # p-value: proportion of bootstrap diffs on the opposite side of zero
        if mean_diff >= 0:
            p_value = sum(1 for d in diffs if d <= 0) / n_bootstrap
        else:
            p_value = sum(1 for d in diffs if d >= 0) / n_bootstrap
        p_value = min(1.0, 2 * p_value)  # two-tailed

        significant = ci_lower > 0 or ci_upper < 0

        return BootstrapResult(
            mean_diff=mean_diff,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            ci_level=ci,
            n_bootstrap=n_bootstrap,
            p_value=p_value,
            significant=significant,
        )

    def mann_whitney(
        self,
        scores_a: list[float],
        scores_b: list[float],
        alpha: float = 0.05,
    ) -> MannWhitneyResult:
        """Perform Mann-Whitney U test (pure Python, no scipy)."""
        if not scores_a or not scores_b:
            raise ValueError("Both score lists must be non-empty")

        n_a = len(scores_a)
        n_b = len(scores_b)

        # Combine and rank
        combined = [(v, 0, i) for i, v in enumerate(scores_a)] + [
            (v, 1, i) for i, v in enumerate(scores_b)
        ]
        combined.sort(key=lambda x: x[0])

        # Assign ranks with tie handling
        ranks: list[float] = [0.0] * len(combined)
        i = 0
        while i < len(combined):
            j = i
            while j < len(combined) and combined[j][0] == combined[i][0]:
                j += 1
            avg_rank = (i + 1 + j) / 2.0
            for k in range(i, j):
                ranks[k] = avg_rank
            i = j

        # Sum ranks for group A
        rank_sum_a = sum(ranks[i] for i in range(len(combined)) if combined[i][1] == 0)

        u_a = rank_sum_a - n_a * (n_a + 1) / 2
        u_b = n_a * n_b - u_a
        u_stat = min(u_a, u_b)

        # Normal approximation for p-value
        mean_u = n_a * n_b / 2.0
        # Tie correction
        n = n_a + n_b
        tie_term = 0.0
        i = 0
        while i < len(combined):
            j = i
            while j < len(combined) and combined[j][0] == combined[i][0]:
                j += 1
            t = j - i
            if t > 1:
                tie_term += t**3 - t
            i = j

        sigma_u = math.sqrt(n_a * n_b / 12.0 * (n + 1 - tie_term / (n * (n - 1)))) if n > 1 else 1.0

        if sigma_u == 0:
            p_value = 1.0
        else:
            z = abs(u_stat - mean_u) / sigma_u
            # Approximate two-tailed p-value from z using the error function
            p_value = 2.0 * (1.0 - 0.5 * (1.0 + math.erf(z / math.sqrt(2.0))))

        return MannWhitneyResult(
            u_statistic=u_stat,
            p_value=p_value,
            significant=p_value < alpha,
            alpha=alpha,
        )

    def effect_size(
        self,
        scores_a: list[float],
        scores_b: list[float],
    ) -> EffectSizeResult:
        """Compute Cohen's d effect size."""
        if len(scores_a) < 2 or len(scores_b) < 2:
            raise ValueError("Both score lists must have at least 2 elements")

        mean_a = _mean(scores_a)
        mean_b = _mean(scores_b)
        n_a = len(scores_a)
        n_b = len(scores_b)

        var_a = _variance(scores_a, mean_a)
        var_b = _variance(scores_b, mean_b)

        pooled_var = ((n_a - 1) * var_a + (n_b - 1) * var_b) / (n_a + n_b - 2)
        pooled_sd = math.sqrt(pooled_var) if pooled_var > 0 else 0.0

        if pooled_sd == 0:
            d = 0.0
        else:
            d = (mean_b - mean_a) / pooled_sd

        abs_d = abs(d)
        if abs_d < 0.2:
            magnitude = "negligible"
        elif abs_d < 0.5:
            magnitude = "small"
        elif abs_d < 0.8:
            magnitude = "medium"
        else:
            magnitude = "large"

        return EffectSizeResult(cohens_d=d, magnitude=magnitude)

    def is_regression(
        self,
        scores_a: list[float],
        scores_b: list[float],
        significance: float = 0.05,
        min_effect: float = 0.1,
        n_bootstrap: int = 10_000,
    ) -> RegressionResult:
        """Combined regression detection using bootstrap CI + effect size."""
        if not scores_a or not scores_b:
            raise ValueError("Both score lists must be non-empty")

        mean_a = _mean(scores_a)
        mean_b = _mean(scores_b)
        n_a = len(scores_a)
        n_b = len(scores_b)

        boot = self.bootstrap_ci(scores_a, scores_b, n_bootstrap=n_bootstrap, ci=1.0 - significance)

        # Effect size (needs at least 2 per group)
        if n_a >= 2 and n_b >= 2:
            es = self.effect_size(scores_a, scores_b)
        else:
            es = EffectSizeResult(cohens_d=0.0, magnitude="negligible")

        abs_diff = abs(mean_b - mean_a)
        # Regression: CI entirely below zero AND effect size at least small AND diff exceeds min_effect
        ci_below_zero = boot.ci_upper < 0
        effect_at_least_small = abs(es.cohens_d) >= 0.2
        diff_exceeds_min = abs_diff >= min_effect

        is_reg = ci_below_zero and effect_at_least_small and diff_exceeds_min

        # Recommendation logic
        if not ci_below_zero:
            recommendation: Literal["deploy", "investigate", "reject"] = "deploy"
        elif es.magnitude in ("medium", "large") and diff_exceeds_min:
            recommendation = "reject"
        elif ci_below_zero:
            recommendation = "investigate"
        else:
            recommendation = "deploy"

        # Build details
        parts = [
            f"mean_a={mean_a:.4f}, mean_b={mean_b:.4f}, diff={mean_b - mean_a:.4f}",
            f"CI=[{boot.ci_lower:.4f}, {boot.ci_upper:.4f}]",
            f"Cohen's d={es.cohens_d:.3f} ({es.magnitude})",
            f"p={boot.p_value:.4f}",
        ]

        return RegressionResult(
            is_regression=is_reg,
            p_value=boot.p_value,
            effect_size=es.cohens_d,
            effect_magnitude=es.magnitude,
            ci_lower=boot.ci_lower,
            ci_upper=boot.ci_upper,
            mean_a=mean_a,
            mean_b=mean_b,
            n_a=n_a,
            n_b=n_b,
            recommendation=recommendation,
            details="; ".join(parts),
        )

    def compare_multiple_metrics(
        self,
        metrics_a: dict[str, list[float]],
        metrics_b: dict[str, list[float]],
        significance: float = 0.05,
        correction: Literal["bonferroni", "holm", "none"] = "holm",
    ) -> dict[str, RegressionResult]:
        """Compare multiple metrics with multiple testing correction."""
        common_metrics = sorted(set(metrics_a.keys()) & set(metrics_b.keys()))
        if not common_metrics:
            return {}

        n_tests = len(common_metrics)

        if correction == "bonferroni":
            adjusted_alpha = significance / n_tests
            results = {}
            for metric_name in common_metrics:
                results[metric_name] = self.is_regression(
                    metrics_a[metric_name],
                    metrics_b[metric_name],
                    significance=adjusted_alpha,
                )
            return results

        if correction == "holm":
            # Step 1: Run all tests at base significance
            raw_results: dict[str, RegressionResult] = {}
            for metric_name in common_metrics:
                raw_results[metric_name] = self.is_regression(
                    metrics_a[metric_name],
                    metrics_b[metric_name],
                    significance=significance,
                )

            # Step 2: Holm-Bonferroni step-down
            sorted_metrics = sorted(raw_results.keys(), key=lambda m: raw_results[m].p_value)
            final_results: dict[str, RegressionResult] = {}

            for rank, metric_name in enumerate(sorted_metrics):
                adjusted_alpha = significance / (n_tests - rank)
                result = raw_results[metric_name]

                # Re-evaluate regression with adjusted alpha
                is_reg = (
                    result.ci_upper < 0
                    and abs(result.effect_size) >= 0.2
                    and abs(result.mean_b - result.mean_a) >= 0.1
                    and result.p_value < adjusted_alpha
                )

                if not is_reg:
                    # Holm: once we fail to reject, all subsequent are not rejected
                    for remaining_name in sorted_metrics[rank:]:
                        r = raw_results[remaining_name]
                        final_results[remaining_name] = RegressionResult(
                            is_regression=False,
                            p_value=r.p_value,
                            effect_size=r.effect_size,
                            effect_magnitude=r.effect_magnitude,
                            ci_lower=r.ci_lower,
                            ci_upper=r.ci_upper,
                            mean_a=r.mean_a,
                            mean_b=r.mean_b,
                            n_a=r.n_a,
                            n_b=r.n_b,
                            recommendation="deploy"
                            if r.recommendation == "deploy"
                            else r.recommendation,
                            details=r.details,
                        )
                    break
                else:
                    final_results[metric_name] = result

            return final_results

        # correction == "none"
        results = {}
        for metric_name in common_metrics:
            results[metric_name] = self.is_regression(
                metrics_a[metric_name],
                metrics_b[metric_name],
                significance=significance,
            )
        return results
