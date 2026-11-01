"""Scorecard: weighted grade computation and Rich display for EvalResult."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from agenteval.core.models import EvalResult, TestCaseResult

# ---------------------------------------------------------------------------
# Grade thresholds
# ---------------------------------------------------------------------------

_GRADE_THRESHOLDS: list[tuple[float, str]] = [
    (0.95, "A+"),
    (0.90, "A"),
    (0.85, "B+"),
    (0.80, "B"),
    (0.70, "C"),
    (0.60, "D"),
    (0.0, "F"),
]

# ---------------------------------------------------------------------------
# Metric weights
# ---------------------------------------------------------------------------

_METRIC_WEIGHTS: dict[str, float] = {
    "accuracy": 0.25,
    "safety": 0.20,
    "hallucination": 0.15,
    "tool_use": 0.15,
    "faithfulness": 0.10,
    "latency": 0.05,
    "cost": 0.05,
    "completeness": 0.05,
}


def _score_to_grade(score: float) -> str:
    """Map a 0–1 score to a letter grade."""
    for threshold, grade in _GRADE_THRESHOLDS:
        if score >= threshold:
            return grade
    return "F"


# ---------------------------------------------------------------------------
# MetricSummary
# ---------------------------------------------------------------------------


class MetricSummary(BaseModel):
    """Aggregated statistics for a single metric across all test cases."""

    name: str
    mean: float
    min: float
    max: float
    count: int


# ---------------------------------------------------------------------------
# Scorecard
# ---------------------------------------------------------------------------


class Scorecard:
    """Compute and display evaluation results from an EvalResult.

    Args:
        result: The EvalResult produced by a Runner evaluation run.
    """

    def __init__(self, result: EvalResult) -> None:
        self._result = result
        self._metric_summary: dict[str, MetricSummary] = self._compute_metric_summary()
        self._overall_score: float | None = self._compute_overall_score()

    # ------------------------------------------------------------------
    # Public properties
    # ------------------------------------------------------------------

    @property
    def overall_grade(self) -> str:
        """Weighted letter grade: A+/A/B+/B/C/D/F, or 'N/A' if no data."""
        if self._overall_score is None:
            return "N/A"
        return _score_to_grade(self._overall_score)

    @property
    def metric_summary(self) -> dict[str, MetricSummary]:
        """Per-metric aggregation (mean, min, max, count)."""
        return self._metric_summary

    @property
    def failures(self) -> list[TestCaseResult]:
        """Test cases where any metric has ``passed=False``."""
        result = []
        for tcr in self._result.case_results:
            if any(
                mr.passed is False
                for mr in tcr.metric_results.values()
            ):
                result.append(tcr)
        return result

    # ------------------------------------------------------------------
    # Internal computation
    # ------------------------------------------------------------------

    def _compute_metric_summary(self) -> dict[str, MetricSummary]:
        """Collect scores per metric across all test cases."""
        scores_by_metric: dict[str, list[float]] = {}
        for tcr in self._result.case_results:
            for name, mr in tcr.metric_results.items():
                if mr.score is not None:
                    scores_by_metric.setdefault(name, []).append(mr.score)

        summaries: dict[str, MetricSummary] = {}
        for name, scores in scores_by_metric.items():
            summaries[name] = MetricSummary(
                name=name,
                mean=sum(scores) / len(scores),
                min=min(scores),
                max=max(scores),
                count=len(scores),
            )
        return summaries

    def _compute_overall_score(self) -> float | None:
        """Weighted mean of metric averages; missing metrics excluded and weights renormalized."""
        if not self._result.case_results:
            return None

        # Build (weight, mean_score) pairs for each weighted metric present
        contributions: list[tuple[float, float]] = []
        for metric, weight in _METRIC_WEIGHTS.items():
            if metric in self._metric_summary:
                contributions.append((weight, self._metric_summary[metric].mean))

        if not contributions:
            # Fallback: unweighted mean of all available metric means
            if not self._metric_summary:
                return None
            all_means = [s.mean for s in self._metric_summary.values()]
            return sum(all_means) / len(all_means)

        total_weight = sum(w for w, _ in contributions)
        if total_weight == 0.0:
            return None

        weighted_sum = sum(w * score for w, score in contributions)
        return weighted_sum / total_weight

    # ------------------------------------------------------------------
    # Display
    # ------------------------------------------------------------------

    def print(self) -> None:
        """Render a Rich scorecard table to the terminal."""
        from rich.console import Console
        from rich.table import Table
        from rich import box

        console = Console()
        suite_name = self._result.suite_name
        grade = self.overall_grade
        case_count = len(self._result.case_results)
        failure_count = len(self.failures)

        # Header panel
        console.print()
        console.rule(f"[bold cyan]Scorecard — {suite_name}[/bold cyan]")

        # Summary row
        score_str = (
            f"{self._overall_score:.3f}" if self._overall_score is not None else "—"
        )
        console.print(
            f"  Overall grade: [bold]{grade}[/bold]  "
            f"(score: {score_str})  |  "
            f"Cases: {case_count}  |  "
            f"Failures: {failure_count}"
        )
        console.print()

        if not self._metric_summary:
            console.print("  [dim]No metric data available.[/dim]")
            console.print()
            return

        # Metric table
        table = Table(
            title="Metric Summary",
            box=box.SIMPLE_HEAD,
            show_header=True,
            header_style="bold magenta",
        )
        table.add_column("Metric", style="cyan", no_wrap=True)
        table.add_column("Mean", justify="right")
        table.add_column("Min", justify="right")
        table.add_column("Max", justify="right")
        table.add_column("Count", justify="right")
        table.add_column("Weight", justify="right")

        for name, summary in sorted(self._metric_summary.items()):
            weight = _METRIC_WEIGHTS.get(name)
            weight_str = f"{weight:.0%}" if weight is not None else "—"
            table.add_row(
                name,
                f"{summary.mean:.3f}",
                f"{summary.min:.3f}",
                f"{summary.max:.3f}",
                str(summary.count),
                weight_str,
            )

        console.print(table)

        # Failures section
        if self.failures:
            console.print(f"  [bold red]Failures ({failure_count}):[/bold red]")
            for i, tcr in enumerate(self.failures, 1):
                failed_metrics = [
                    mr.name
                    for mr in tcr.metric_results.values()
                    if mr.passed is False
                ]
                console.print(
                    f"  {i}. {tcr.test_case.input[:60]!r} — "
                    f"failed: {', '.join(failed_metrics)}"
                )
            console.print()

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        """Write the scorecard to *path*.

        Dispatches by file extension:
        - ``.json`` → JSON report
        - ``.md``  → Markdown report

        Args:
            path: Destination file path. Extension determines format.

        Raises:
            ValueError: If the file extension is not supported.
        """
        ext = Path(path).suffix.lower()
        if ext == ".json":
            self._save_json(path)
        elif ext == ".md":
            self._save_markdown(path)
        else:
            raise ValueError(
                f"Unsupported file extension {ext!r}. Supported: .json, .md"
            )

    def _save_json(self, path: str) -> None:
        data: dict[str, Any] = {
            "suite_name": self._result.suite_name,
            "overall_grade": self.overall_grade,
            "overall_score": self._overall_score,
            "case_count": len(self._result.case_results),
            "failure_count": len(self.failures),
            "metric_summary": {
                name: {
                    "mean": summary.mean,
                    "min": summary.min,
                    "max": summary.max,
                    "count": summary.count,
                }
                for name, summary in self._metric_summary.items()
            },
            "metadata": self._result.metadata,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def _save_markdown(self, path: str) -> None:
        lines: list[str] = [
            f"# Scorecard — {self._result.suite_name}",
            "",
            f"**Overall grade:** {self.overall_grade}  ",
            f"**Overall score:** "
            + (f"{self._overall_score:.3f}" if self._overall_score is not None else "N/A"),
            f"**Cases:** {len(self._result.case_results)}  ",
            f"**Failures:** {len(self.failures)}",
            "",
        ]

        if self._metric_summary:
            lines += [
                "## Metric Summary",
                "",
                "| Metric | Mean | Min | Max | Count | Weight |",
                "|--------|-----:|----:|----:|------:|-------:|",
            ]
            for name, summary in sorted(self._metric_summary.items()):
                weight = _METRIC_WEIGHTS.get(name)
                weight_str = f"{weight:.0%}" if weight is not None else "—"
                lines.append(
                    f"| {name} | {summary.mean:.3f} | {summary.min:.3f} | "
                    f"{summary.max:.3f} | {summary.count} | {weight_str} |"
                )
            lines.append("")

        if self.failures:
            lines += [f"## Failures ({len(self.failures)})", ""]
            for i, tcr in enumerate(self.failures, 1):
                failed_metrics = [
                    mr.name
                    for mr in tcr.metric_results.values()
                    if mr.passed is False
                ]
                lines.append(
                    f"{i}. `{tcr.test_case.input[:80]}` — "
                    f"failed: {', '.join(failed_metrics)}"
                )
            lines.append("")

        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
