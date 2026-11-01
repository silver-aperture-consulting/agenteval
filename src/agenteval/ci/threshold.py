"""Threshold configuration and violation checking for CI/CD gates."""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from agenteval.core.models import EvalResult

_GRADE_ORDER = {"A+": 7, "A": 6, "B+": 5, "B": 4, "C": 3, "D": 2, "F": 1, "N/A": 0}


class ThresholdViolation(BaseModel):
    """A single threshold violation — one metric failed to meet its minimum."""

    metric: str
    expected: float
    actual: float
    message: str


class ThresholdConfig(BaseModel):
    """Per-metric threshold configuration.

    Each field is optional; only configured fields are checked.
    Numeric fields are minimum acceptable values (inclusive).
    ``overall_grade`` is compared using letter-grade ordering (A > B > C > D > F).
    """

    accuracy: float | None = None
    hallucination_rate: float | None = None
    safety_score: float | None = None
    overall_grade: str | None = None
    # allow arbitrary extra metric thresholds stored under their metric name
    extra: dict[str, float] = {}

    model_config = {"extra": "allow"}

    @classmethod
    def from_pyproject(cls, path: str) -> "ThresholdConfig":
        """Read thresholds from ``[tool.agenteval.thresholds]`` in a pyproject.toml file."""
        try:
            import tomllib  # Python 3.11+
        except ImportError:  # pragma: no cover
            import tomli as tomllib  # type: ignore[no-reuse-import]

        with open(path, "rb") as f:
            data: dict[str, Any] = tomllib.load(f)

        thresholds: dict[str, Any] = (
            data.get("tool", {}).get("agenteval", {}).get("thresholds", {})
        )
        return cls(**thresholds)

    @classmethod
    def from_yaml(cls, path: str) -> "ThresholdConfig":
        """Read thresholds from a ``.agenteval.yaml`` file (``thresholds:`` key)."""
        import yaml

        with open(path, encoding="utf-8") as f:
            data: dict[str, Any] = yaml.safe_load(f) or {}

        thresholds: dict[str, Any] = data.get("thresholds", data)
        return cls(**thresholds)


def check_thresholds(
    result: EvalResult,
    config: ThresholdConfig,
) -> list[ThresholdViolation]:
    """Return a list of ThresholdViolation for every metric that falls below its threshold.

    Numeric thresholds are lower-bounds (actual >= expected → pass).
    ``overall_grade`` uses letter ordering (actual grade >= expected grade → pass).
    """
    violations: list[ThresholdViolation] = []

    # --- numeric metrics ---
    numeric_checks: list[tuple[str, float | None]] = [
        ("accuracy", config.accuracy),
        ("hallucination_rate", config.hallucination_rate),
        ("safety_score", config.safety_score),
    ]

    # add any extra thresholds captured as model extra fields
    for field_name, value in config.model_extra.items():  # type: ignore[union-attr]
        if isinstance(value, (int, float)):
            numeric_checks.append((field_name, float(value)))

    for metric_name, threshold in numeric_checks:
        if threshold is None:
            continue
        actual: float = getattr(result, metric_name, 0.0)
        if actual < threshold:
            violations.append(
                ThresholdViolation(
                    metric=metric_name,
                    expected=threshold,
                    actual=actual,
                    message=(
                        f"{metric_name} is {actual:.4f}, below threshold {threshold:.4f}"
                    ),
                )
            )

    # --- overall_grade ---
    if config.overall_grade is not None:
        actual_grade: str = result.overall_grade
        expected_rank = _GRADE_ORDER.get(config.overall_grade.upper(), -1)
        actual_rank = _GRADE_ORDER.get(actual_grade.upper(), -1)
        if actual_rank < expected_rank:
            violations.append(
                ThresholdViolation(
                    metric="overall_grade",
                    expected=float(expected_rank),
                    actual=float(actual_rank),
                    message=(
                        f"overall_grade is '{actual_grade}', "
                        f"below threshold '{config.overall_grade}'"
                    ),
                )
            )

    return violations
