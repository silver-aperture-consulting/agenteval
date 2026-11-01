"""A/B comparison logic for EvalResult pairs."""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict

from agenteval.core.models import EvalResult

# Metrics where a lower score is better (i.e. an increase is a regression).
_LOWER_IS_BETTER: frozenset[str] = frozenset({"cost", "latency"})

# Minimum absolute difference to classify a metric as changed rather than unchanged.
_EPSILON: float = 1e-9


def _metric_averages(result: EvalResult) -> dict[str, float]:
    """Compute the mean score per metric across all TestCaseResults."""
    totals: dict[str, list[float]] = {}
    for tcr in result.case_results:
        for name, mr in tcr.metric_results.items():
            if mr.score is not None:
                totals.setdefault(name, []).append(mr.score)
    return {name: sum(scores) / len(scores) for name, scores in totals.items()}


def _is_lower_is_better(metric: str) -> bool:
    return metric in _LOWER_IS_BETTER


class ComparisonResult(BaseModel):
    """The result of comparing two EvalResults side-by-side."""

    model_config = ConfigDict(frozen=True)

    improved: list[str]
    regressed: list[str]
    unchanged: list[str]
    verdict: str
    # Per-metric details: metric -> (score_a, score_b, delta)
    _metric_details: dict[str, tuple[float, float, float]] = {}

    def model_post_init(self, __context: Any) -> None:
        # Store details in a mutable way even though model is frozen
        object.__setattr__(self, "_metric_details", {})

    def print(self) -> None:
        """Print a human-readable comparison report to stdout."""
        print("=" * 60)
        print("A/B Comparison Report")
        print("=" * 60)

        if self.improved:
            print(f"\n  Improved ({len(self.improved)}):")
            for m in self.improved:
                print(f"    + {m}")

        if self.regressed:
            print(f"\n  Regressed ({len(self.regressed)}):")
            for m in self.regressed:
                print(f"    - {m}")

        if self.unchanged:
            print(f"\n  Unchanged ({len(self.unchanged)}):")
            for m in self.unchanged:
                print(f"    = {m}")

        print(f"\nVerdict: {self.verdict}")
        print("=" * 60)


def compare(result_a: EvalResult, result_b: EvalResult) -> ComparisonResult:
    """Compare two EvalResults metric-by-metric and return a ComparisonResult.

    Higher scores are considered better for all metrics except those in
    ``_LOWER_IS_BETTER`` (currently ``cost`` and ``latency``).
    """
    avgs_a = _metric_averages(result_a)
    avgs_b = _metric_averages(result_b)

    all_metrics = set(avgs_a) | set(avgs_b)

    improved: list[str] = []
    regressed: list[str] = []
    unchanged: list[str] = []

    for metric in sorted(all_metrics):
        score_a = avgs_a.get(metric)
        score_b = avgs_b.get(metric)

        if score_a is None or score_b is None:
            # Only present in one result — skip classification
            continue

        delta = score_b - score_a
        lower_is_better = _is_lower_is_better(metric)

        if abs(delta) < _EPSILON:
            unchanged.append(metric)
        elif lower_is_better:
            # For lower-is-better: an increase in score is a regression
            if delta > 0:
                regressed.append(metric)
            else:
                improved.append(metric)
        else:
            # Higher-is-better: an increase is an improvement
            if delta > 0:
                improved.append(metric)
            else:
                regressed.append(metric)

    # Build verdict
    n_improved = len(improved)
    n_regressed = len(regressed)

    if n_improved == 0 and n_regressed == 0:
        verdict = "No change — results are the same."
    elif n_improved > n_regressed:
        verdict = f"Overall improvement: {n_improved} metric(s) improved, {n_regressed} regressed."
    elif n_regressed > n_improved:
        verdict = f"Overall regression: {n_regressed} metric(s) regressed, {n_improved} improved."
    else:
        verdict = (
            f"Mixed results: {n_improved} metric(s) improved, {n_regressed} regressed."
        )

    return ComparisonResult(
        improved=improved,
        regressed=regressed,
        unchanged=unchanged,
        verdict=verdict,
    )
