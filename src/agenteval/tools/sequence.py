"""Sequence analysis for tool call traces."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from agenteval.tools.models import ExpectedSequence, ToolTrace


class SequenceResult(BaseModel):
    """Result of sequence analysis."""

    model_config = ConfigDict(frozen=True)

    correct_tools_called: bool
    correct_order: bool
    missing_calls: list[str]
    extra_calls: list[str]
    forbidden_calls_made: list[str]
    efficiency_score: float
    total_calls: int
    details: str


class SequenceAnalyzer:
    """Analyze tool call sequences against expected patterns."""

    def analyze(self, trace: ToolTrace, expected: ExpectedSequence) -> SequenceResult:
        """Analyze a tool trace against an expected sequence."""
        actual_names = [c.name for c in trace.calls]
        required = expected.required_calls
        forbidden = set(expected.forbidden_calls)

        # Missing calls
        actual_set = set(actual_names)
        missing = [r for r in required if r not in actual_set]

        # Extra calls (not in required list)
        required_set = set(required)
        extra = [a for a in actual_names if a not in required_set]

        # Forbidden calls made
        forbidden_made = [a for a in actual_names if a in forbidden]

        # Order check (subsequence matching)
        correct_order = True
        if expected.order_matters and not missing:
            correct_order = self._is_subsequence(required, actual_names)

        # Efficiency
        if expected.max_calls is not None:
            efficiency = min(1.0, expected.max_calls / max(len(actual_names), 1))
        elif required:
            efficiency = min(1.0, len(required) / max(len(actual_names), 1))
        else:
            efficiency = 1.0 if not actual_names else 0.0

        correct_tools = len(missing) == 0 and len(forbidden_made) == 0

        return SequenceResult(
            correct_tools_called=correct_tools,
            correct_order=correct_order,
            missing_calls=missing,
            extra_calls=extra,
            forbidden_calls_made=forbidden_made,
            efficiency_score=efficiency,
            total_calls=len(actual_names),
            details=self._build_details(missing, extra, forbidden_made, correct_order),
        )

    @staticmethod
    def _is_subsequence(required: list[str], actual: list[str]) -> bool:
        """Check if required is a subsequence of actual."""
        it = iter(actual)
        return all(r in it for r in required)

    @staticmethod
    def _build_details(
        missing: list[str],
        extra: list[str],
        forbidden: list[str],
        correct_order: bool,
    ) -> str:
        parts: list[str] = []
        if missing:
            parts.append(f"missing: {missing}")
        if extra:
            parts.append(f"extra: {extra}")
        if forbidden:
            parts.append(f"forbidden calls made: {forbidden}")
        if not correct_order:
            parts.append("order violation")
        return "; ".join(parts) if parts else "all checks passed"
