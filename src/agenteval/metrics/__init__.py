"""agenteval.metrics — built-in evaluation metrics."""

from agenteval.metrics.accuracy import AccuracyMetric
from agenteval.metrics.base import BaseMetric
from agenteval.metrics.coherence import CoherenceMetric
from agenteval.metrics.completeness import CompletenessMetric
from agenteval.metrics.cost import DEFAULT_PRICING, CostMetric
from agenteval.metrics.faithfulness import FaithfulnessMetric
from agenteval.metrics.hallucination import HallucinationMetric
from agenteval.metrics.latency import LatencyMetric
from agenteval.metrics.latency_breakdown import LatencyBreakdown, LatencyBreakdownMetric
from agenteval.metrics.relevance import RelevanceMetric
from agenteval.metrics.safety import SafetyMetric
from agenteval.metrics.tool_use import ToolUseMetric

# All registered metric classes (LLM-judge + non-LLM).
ALL_METRICS: list[type[BaseMetric]] = [
    AccuracyMetric,
    CoherenceMetric,
    CompletenessMetric,
    CostMetric,
    FaithfulnessMetric,
    HallucinationMetric,
    LatencyMetric,
    RelevanceMetric,
    SafetyMetric,
    ToolUseMetric,
]

# Non-LLM metrics that can run without an LLM judge instance.
DEFAULT_METRICS: tuple[BaseMetric, ...] = (
    CompletenessMetric(),
    CostMetric(),
    LatencyMetric(),
    SafetyMetric(),
    ToolUseMetric(),
)

__all__ = [
    "ALL_METRICS",
    "DEFAULT_METRICS",
    "DEFAULT_PRICING",
    "AccuracyMetric",
    "BaseMetric",
    "CoherenceMetric",
    "CompletenessMetric",
    "CostMetric",
    "FaithfulnessMetric",
    "HallucinationMetric",
    "LatencyBreakdown",
    "LatencyBreakdownMetric",
    "LatencyMetric",
    "RelevanceMetric",
    "SafetyMetric",
    "ToolUseMetric",
]
