"""Scorecard: weighted grade computation and Rich display for EvalResult."""
from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel

from agenteval.core.grades import GRADE_THRESHOLDS, grade_to_numeric, score_to_grade
from agenteval.core.models import EvalResult, TestCaseResult

# Re-export for backward compatibility (used by MarkdownReporter etc.)
_GRADE_THRESHOLDS = GRADE_THRESHOLDS
_score_to_grade = score_to_grade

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
    def result(self) -> EvalResult:
        """The underlying :class:`~agenteval.core.models.EvalResult`."""
        return self._result

    @property
    def overall_score(self) -> float | None:
        """Weighted 0-1 score, or ``None`` when there is no data."""
        return self._overall_score

    @property
    def overall_grade(self) -> str:
        """Weighted letter grade: A+/A/B+/B/C/D/F, or 'N/A' if no data."""
        if self._overall_score is None:
            return "N/A"
        return score_to_grade(self._overall_score)

    def meets_grade(self, minimum: str) -> bool:
        """Return ``True`` if the overall grade meets or exceeds *minimum*.

        Uses numeric ranking so that ``"A+" > "A" > "B+" > ... > "F"``.
        Returns ``False`` when the grade is ``"N/A"`` (no data).
        """
        return grade_to_numeric(self.overall_grade) >= grade_to_numeric(minimum)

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
            f"{self.overall_score:.3f}" if self.overall_score is not None else "—"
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

        Dispatches by file extension using the appropriate reporter class:
        - ``.json`` → :class:`~agenteval.reporters.JsonReporter`
        - ``.md``  → :class:`~agenteval.reporters.MarkdownReporter`

        Args:
            path: Destination file path. Extension determines format.

        Raises:
            ValueError: If the file extension is not supported.
        """
        from agenteval.reporters.json_report import JsonReporter
        from agenteval.reporters.markdown import MarkdownReporter

        ext = Path(path).suffix.lower()
        if ext == ".json":
            JsonReporter().save(self, path)
        elif ext == ".md":
            MarkdownReporter().save(self, path)
        elif ext == ".html":
            from agenteval.reporters.html import HtmlReporter  # noqa: PLC0415

            HtmlReporter().save(self, path)
        else:
            raise ValueError(
                f"Unsupported file extension {ext!r}. Supported: .json, .md, .html"
            )
