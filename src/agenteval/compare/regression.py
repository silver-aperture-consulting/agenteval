"""Regression data model for A/B comparison."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class Regression(BaseModel):
    """Represents a detected metric regression between baseline and current EvalResults."""

    model_config = ConfigDict(frozen=True)

    metric: str
    baseline_score: float
    current_score: float
    delta: float
