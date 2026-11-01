"""ConsoleReporter: delegates to Scorecard.print() via a Rich Console."""
from __future__ import annotations

import io

from rich.console import Console

from agenteval.core.scorecard import Scorecard
from agenteval.reporters.base import BaseReporter


class ConsoleReporter(BaseReporter):
    """Reporter that renders the scorecard using Rich and returns the output as a string."""

    def report(self, scorecard: Scorecard) -> str:
        """Render the scorecard via Rich and capture the output.

        Uses a Rich :class:`~rich.console.Console` backed by a :class:`io.StringIO`
        buffer so that ANSI markup is stripped and a plain-text string is returned.

        Args:
            scorecard: The Scorecard instance to report on.

        Returns:
            Rich-rendered scorecard as a plain string.
        """
        buffer = io.StringIO()
        # force_terminal=False and no_color=True ensure markup is stripped
        capture_console = Console(file=buffer, no_color=True, highlight=False)

        suite_name = scorecard.result.suite_name
        grade = scorecard.overall_grade
        case_count = len(scorecard.result.case_results)
        failure_count = len(scorecard.failures)

        capture_console.print()
        capture_console.rule(f"Scorecard — {suite_name}")

        overall_score = scorecard._overall_score  # noqa: SLF001
        score_str = f"{overall_score:.3f}" if overall_score is not None else "—"
        capture_console.print(
            f"  Overall grade: {grade}  "
            f"(score: {score_str})  |  "
            f"Cases: {case_count}  |  "
            f"Failures: {failure_count}"
        )
        capture_console.print()

        if scorecard.metric_summary:
            from rich.table import Table
            from rich import box

            table = Table(
                title="Metric Summary",
                box=box.SIMPLE_HEAD,
                show_header=True,
            )
            table.add_column("Metric", no_wrap=True)
            table.add_column("Mean", justify="right")
            table.add_column("Min", justify="right")
            table.add_column("Max", justify="right")
            table.add_column("Count", justify="right")

            for name, summary in sorted(scorecard.metric_summary.items()):
                table.add_row(
                    name,
                    f"{summary.mean:.3f}",
                    f"{summary.min:.3f}",
                    f"{summary.max:.3f}",
                    str(summary.count),
                )
            capture_console.print(table)

        if scorecard.failures:
            capture_console.print(f"  Failures ({failure_count}):")
            for i, tcr in enumerate(scorecard.failures, 1):
                failed_metrics = [
                    mr.name
                    for mr in tcr.metric_results.values()
                    if mr.passed is False
                ]
                capture_console.print(
                    f"  {i}. {tcr.test_case.input[:60]!r} — "
                    f"failed: {', '.join(failed_metrics)}"
                )
            capture_console.print()

        return buffer.getvalue()

    def save(self, scorecard: Scorecard, path: str) -> None:
        """Write the console-rendered output to *path*.

        Args:
            scorecard: The Scorecard instance to report on.
            path: Destination file path.
        """
        content = self.report(scorecard)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(content)
