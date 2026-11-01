"""agenteval CI integration — pytest plugin and threshold config."""
from agenteval.ci.pytest_plugin import suite
from agenteval.ci.threshold import ThresholdConfig, ThresholdViolation, check_thresholds

__all__ = [
    "ThresholdConfig",
    "ThresholdViolation",
    "check_thresholds",
    "suite",
]
