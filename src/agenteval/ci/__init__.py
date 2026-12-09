"""agenteval CI integration — pytest plugin and threshold config."""

from __future__ import annotations

from agenteval.ci.threshold import ThresholdConfig, ThresholdViolation, check_thresholds

__all__ = [
    "ThresholdConfig",
    "ThresholdViolation",
    "check_thresholds",
    "suite",
]


def __getattr__(name: str) -> object:
    if name == "suite":
        from agenteval.ci.pytest_plugin import suite

        return suite
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)
