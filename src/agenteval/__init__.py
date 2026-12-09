"""agenteval — framework-agnostic AI agent evaluation SDK."""

from __future__ import annotations

from agenteval.compare import compare
from agenteval.compare.cost_aware import CostAwareResult, CostAwareScorecard
from agenteval.compare.statistics import StatisticalComparison
from agenteval.conversation import (
    Conversation,
    ConversationEvaluator,
    ConversationTestCase,
    Turn,
)
from agenteval.core import (
    AgentResponse,
    EvalConfig,
    EvalResult,
    MetricResult,
    TestCase,
    TestCaseResult,
    TestSuite,
    TokenUsage,
    ToolCall,
)
from agenteval.core.runner import Runner
from agenteval.core.scorecard import Scorecard
from agenteval.human import (
    AgreementCalculator,
    HumanAutoCalibrator,
    TaskBatch,
    import_annotations,
)
from agenteval.metrics.latency_breakdown import LatencyBreakdown, LatencyBreakdownMetric
from agenteval.safety import SafetyBenchmark, SafetyBenchmarkRunner, SafetyReport
from agenteval.tools import (
    ExpectedSequence,
    SequenceAnalyzer,
    ToolCallTrace,
    ToolTrace,
)

__version__ = "0.1.1"

__all__ = [
    "AgentResponse",
    "AgreementCalculator",
    "Conversation",
    "ConversationEvaluator",
    "ConversationTestCase",
    "CostAwareResult",
    "CostAwareScorecard",
    "EvalConfig",
    "EvalResult",
    "ExpectedSequence",
    "HumanAutoCalibrator",
    "LatencyBreakdown",
    "LatencyBreakdownMetric",
    "MetricResult",
    "Runner",
    "SafetyBenchmark",
    "SafetyBenchmarkRunner",
    "SafetyReport",
    "Scorecard",
    "SequenceAnalyzer",
    "StatisticalComparison",
    "TaskBatch",
    "TestCase",
    "TestCaseResult",
    "TestSuite",
    "TokenUsage",
    "ToolCall",
    "ToolCallTrace",
    "ToolTrace",
    "Turn",
    "__version__",
    "compare",
    "import_annotations",
    "suite",
]


def __getattr__(name: str) -> object:
    if name == "suite":
        from agenteval.ci.pytest_plugin import suite

        return suite
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)
