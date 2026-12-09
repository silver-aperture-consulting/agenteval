"""A/B comparison and regression detection for agenteval."""

from __future__ import annotations

from agenteval.compare.ab_test import ComparisonResult, compare
from agenteval.compare.cost_aware import CostAwareResult, CostAwareScorecard
from agenteval.compare.leaderboard import Leaderboard, LeaderboardResult, leaderboard
from agenteval.compare.regression import Regression
from agenteval.compare.regression_detect import detect_regressions
from agenteval.compare.statistics import (
    BootstrapResult,
    EffectSizeResult,
    MannWhitneyResult,
    RegressionResult,
    StatisticalComparison,
)

__all__ = [
    "BootstrapResult",
    "ComparisonResult",
    "CostAwareResult",
    "CostAwareScorecard",
    "EffectSizeResult",
    "Leaderboard",
    "LeaderboardResult",
    "MannWhitneyResult",
    "Regression",
    "RegressionResult",
    "StatisticalComparison",
    "compare",
    "detect_regressions",
    "leaderboard",
]
