"""Shared grade thresholds and conversion utilities."""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Grade thresholds — the single source of truth used by Scorecard and EvalResult
# ---------------------------------------------------------------------------

GRADE_THRESHOLDS: list[tuple[float, str]] = [
    (0.95, "A+"),
    (0.90, "A"),
    (0.85, "B+"),
    (0.80, "B"),
    (0.70, "C"),
    (0.60, "D"),
    (0.0, "F"),
]

# Numeric ranks for grade comparison (higher = better).
_GRADE_RANKS: dict[str, float] = {
    "A+": 7,
    "A": 6,
    "B+": 5,
    "B": 4,
    "C": 3,
    "D": 2,
    "F": 1,
    "N/A": 0,
}


def score_to_grade(score: float) -> str:
    """Map a 0-1 score to a letter grade using the shared threshold table."""
    for threshold, grade in GRADE_THRESHOLDS:
        if score >= threshold:
            return grade
    return "F"


def grade_to_numeric(grade: str) -> float:
    """Convert a letter grade string to a numeric rank for comparison.

    Returns 0.0 for unknown grades (including "N/A").
    """
    return _GRADE_RANKS.get(grade, 0.0)
