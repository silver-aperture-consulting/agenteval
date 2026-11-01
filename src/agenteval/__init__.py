"""agenteval — framework-agnostic AI agent evaluation SDK."""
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
from agenteval.compare import compare
from agenteval.ci.pytest_plugin import suite

__version__ = "0.1.0"

__all__ = [
    "TestCase",
    "TestSuite",
    "ToolCall",
    "AgentResponse",
    "TokenUsage",
    "MetricResult",
    "TestCaseResult",
    "EvalResult",
    "EvalConfig",
    "Runner",
    "Scorecard",
    "compare",
    "suite",
    "__version__",
]
