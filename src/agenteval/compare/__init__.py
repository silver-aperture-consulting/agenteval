"""A/B comparison and regression detection for agenteval."""
from __future__ import annotations

from agenteval.compare.ab_test import ComparisonResult, compare
from agenteval.compare.leaderboard import Leaderboard, LeaderboardResult, leaderboard
from agenteval.compare.regression import Regression
from agenteval.compare.regression_detect import detect_regressions

__all__ = [
    "compare",
    "ComparisonResult",
    "detect_regressions",
    "Leaderboard",
    "LeaderboardResult",
    "leaderboard",
    "Regression",
]
