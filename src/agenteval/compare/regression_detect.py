"""Regression detection between baseline and current EvalResults."""
from __future__ import annotations

from agenteval.compare.ab_test import _is_lower_is_better, _metric_averages
from agenteval.compare.regression import Regression
from agenteval.core.models import EvalResult

# Default threshold applied to all metrics when thresholds=None.
_DEFAULT_THRESHOLD: float = 0.10

# Tolerance used when comparing delta to threshold to avoid IEEE 754 artefacts.
_TOLERANCE: float = 1e-9


def detect_regressions(
    baseline: EvalResult,
    current: EvalResult,
    thresholds: dict[str, float] | None,
) -> list[Regression]:
    """Detect metric regressions between *baseline* and *current*.

    A regression is flagged when the absolute change in a metric moves in the
    worse direction **and** strictly exceeds the given threshold.

    For higher-is-better metrics a decrease beyond the threshold is a regression.
    For lower-is-better metrics (``cost``, ``latency``) an increase beyond the
    threshold is a regression.

    Args:
        baseline: The reference EvalResult.
        current: The EvalResult to compare against the baseline.
        thresholds: A mapping of metric name → minimum delta magnitude to flag.
            If ``None``, a default threshold of ``0.10`` is applied to all
            metrics present in both results.

    Returns:
        A list of :class:`Regression` objects, one per flagged metric.
    """
    avgs_baseline = _metric_averages(baseline)
    avgs_current = _metric_averages(current)

    if thresholds is None:
        # Apply default threshold to all metrics present in both results
        common = set(avgs_baseline) & set(avgs_current)
        effective_thresholds: dict[str, float] = {m: _DEFAULT_THRESHOLD for m in common}
    else:
        effective_thresholds = dict(thresholds)

    regressions: list[Regression] = []

    for metric, threshold in effective_thresholds.items():
        b_score = avgs_baseline.get(metric)
        c_score = avgs_current.get(metric)

        if b_score is None or c_score is None:
            continue

        delta = c_score - b_score
        lower_is_better = _is_lower_is_better(metric)

        if lower_is_better:
            # Regression = score went up (worse); strictly exceeds threshold
            if delta > threshold + _TOLERANCE:
                regressions.append(
                    Regression(
                        metric=metric,
                        baseline_score=b_score,
                        current_score=c_score,
                        delta=delta,
                    )
                )
        else:
            # Regression = score went down (worse); strictly exceeds threshold
            if -delta > threshold + _TOLERANCE:
                regressions.append(
                    Regression(
                        metric=metric,
                        baseline_score=b_score,
                        current_score=c_score,
                        delta=delta,
                    )
                )

    return regressions
