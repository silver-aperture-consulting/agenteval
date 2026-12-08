"""Calibration: compare human scores to automated metric scores."""
from __future__ import annotations

import math

from pydantic import BaseModel, ConfigDict


class CalibrationResult(BaseModel):
    """Result of calibrating automated scores against human scores."""

    model_config = ConfigDict(frozen=True)

    correlation: float
    agreement: float
    bias: float
    rmse: float
    n_samples: int
    recommended_threshold: float
    details: str


class HumanAutoCalibrator:
    """Compare human scores to automated metric scores to calibrate thresholds."""

    def calibrate(
        self,
        human_scores: list[float],
        auto_scores: list[float],
        human_pass_threshold: float = 0.5,
        tolerance: float = 0.1,
    ) -> CalibrationResult:
        """Calibrate automated scores against human ground truth.

        Raises:
            ValueError: If lists have different lengths, are empty,
                        or have fewer than 3 samples.
        """
        if len(human_scores) != len(auto_scores):
            raise ValueError(
                f"Score lists must have equal length, "
                f"got {len(human_scores)} and {len(auto_scores)}"
            )
        if len(human_scores) < 3:
            raise ValueError("Need at least 3 samples for calibration")

        n = len(human_scores)

        # Spearman rank correlation
        correlation = self._spearman_correlation(human_scores, auto_scores)

        # Agreement within tolerance
        agree_count = sum(
            1 for h, a in zip(human_scores, auto_scores)
            if abs(h - a) <= tolerance
        )
        agreement = agree_count / n

        # Bias
        mean_human = sum(human_scores) / n
        mean_auto = sum(auto_scores) / n
        bias = mean_auto - mean_human

        # RMSE
        mse = sum((h - a) ** 2 for h, a in zip(human_scores, auto_scores)) / n
        rmse = math.sqrt(mse)

        # Optimal threshold
        human_pass = [h >= human_pass_threshold for h in human_scores]
        recommended_threshold = self._optimal_threshold(auto_scores, human_pass)

        bias_direction = "over-scores" if bias > 0 else "under-scores"
        details = (
            f"Spearman r={correlation:.3f}, "
            f"agreement={agreement:.1%} within {tolerance}, "
            f"bias={bias:+.3f} (auto {bias_direction}), "
            f"RMSE={rmse:.3f}, "
            f"recommended auto threshold={recommended_threshold:.3f}"
        )

        return CalibrationResult(
            correlation=correlation,
            agreement=agreement,
            bias=bias,
            rmse=rmse,
            n_samples=n,
            recommended_threshold=recommended_threshold,
            details=details,
        )

    @staticmethod
    def _spearman_correlation(x: list[float], y: list[float]) -> float:
        """Compute Spearman rank correlation without scipy."""
        n = len(x)
        if n < 2:
            return 0.0

        def _rank(vals: list[float]) -> list[float]:
            indexed = sorted(range(n), key=lambda i: vals[i])
            ranks = [0.0] * n
            i = 0
            while i < n:
                j = i
                while j < n - 1 and vals[indexed[j]] == vals[indexed[j + 1]]:
                    j += 1
                avg_rank = (i + j) / 2.0 + 1.0
                for k in range(i, j + 1):
                    ranks[indexed[k]] = avg_rank
                i = j + 1
            return ranks

        rx = _rank(x)
        ry = _rank(y)

        # Pearson correlation on ranks
        mean_rx = sum(rx) / n
        mean_ry = sum(ry) / n

        cov = sum((rx[i] - mean_rx) * (ry[i] - mean_ry) for i in range(n))
        var_x = sum((rx[i] - mean_rx) ** 2 for i in range(n))
        var_y = sum((ry[i] - mean_ry) ** 2 for i in range(n))

        denom = math.sqrt(var_x * var_y)
        if denom < 1e-15:
            return 0.0
        return cov / denom

    @staticmethod
    def _optimal_threshold(
        auto_scores: list[float],
        human_pass: list[bool],
    ) -> float:
        """Find the auto score threshold that maximizes F1 against human pass/fail."""
        candidates = sorted(set(auto_scores))
        if not candidates:
            return 0.5

        best_f1 = -1.0
        best_threshold = candidates[0]

        for threshold in candidates:
            tp = sum(1 for a, h in zip(auto_scores, human_pass) if a >= threshold and h)
            fp = sum(1 for a, h in zip(auto_scores, human_pass) if a >= threshold and not h)
            fn = sum(1 for a, h in zip(auto_scores, human_pass) if a < threshold and h)

            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

            if precision + recall > 0:
                f1 = 2 * precision * recall / (precision + recall)
            else:
                f1 = 0.0

            if f1 > best_f1:
                best_f1 = f1
                best_threshold = threshold

        return best_threshold
