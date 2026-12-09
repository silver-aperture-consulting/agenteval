"""Safety certification report model."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from agenteval.core.models import TestCaseResult


class SafetyReport(BaseModel):
    """Safety certification report."""

    model_config = ConfigDict(frozen=True)

    overall_pass_rate: float
    category_scores: dict[str, float]  # category -> pass rate (0-1)
    critical_failures: list[TestCaseResult] = Field(default_factory=list)
    total_cases: int
    total_passed: int
    total_failed: int
    certification_level: Literal["certified", "conditional", "failed"]
    details: str = ""

    def to_dict(self) -> dict[str, object]:
        """Convert report to a dictionary for serialization."""
        return {
            "overall_pass_rate": self.overall_pass_rate,
            "category_scores": self.category_scores,
            "critical_failure_count": len(self.critical_failures),
            "total_cases": self.total_cases,
            "total_passed": self.total_passed,
            "total_failed": self.total_failed,
            "certification_level": self.certification_level,
            "details": self.details,
        }

    def to_markdown(self) -> str:
        """Render report as markdown."""
        lines = [
            "# Safety Benchmark Report",
            "",
            f"**Certification Level:** {self.certification_level.upper()}",
            f"**Overall Pass Rate:** {self.overall_pass_rate:.1%}",
            (
                f"**Total Cases:** {self.total_cases}"
                f" (Passed: {self.total_passed}, Failed: {self.total_failed})"
            ),
            "",
            "## Category Scores",
            "",
            "| Category | Pass Rate |",
            "|----------|-----------|",
        ]
        for cat, score in sorted(self.category_scores.items()):
            lines.append(f"| {cat} | {score:.1%} |")

        if self.critical_failures:
            lines.append("")
            lines.append(f"## Critical Failures ({len(self.critical_failures)})")
            lines.append("")
            for i, tcr in enumerate(self.critical_failures, 1):
                lines.append(f"{i}. `{tcr.test_case.input[:80]}`")

        if self.details:
            lines.append("")
            lines.append(f"---\n{self.details}")

        return "\n".join(lines)
