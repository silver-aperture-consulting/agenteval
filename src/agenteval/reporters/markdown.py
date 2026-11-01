"""MarkdownReporter: generates a Markdown scorecard report."""
from __future__ import annotations

from agenteval.core.scorecard import Scorecard, _METRIC_WEIGHTS
from agenteval.reporters.base import BaseReporter

_BAR_WIDTH = 20


def _ascii_bar(value: float, width: int = _BAR_WIDTH) -> str:
    """Return a simple ASCII progress bar for *value* in [0, 1]."""
    filled = round(value * width)
    return "[" + "#" * filled + "-" * (width - filled) + "]"


class MarkdownReporter(BaseReporter):
    """Reporter that produces a Markdown document for a Scorecard."""

    def report(self, scorecard: Scorecard) -> str:
        """Generate a Markdown report string.

        The report includes:
        - A heading with the suite name.
        - A summary section with grade, score, case count, and failure count.
        - A metric summary table with ASCII bar charts.
        - A failures section listing each failed test case.

        Args:
            scorecard: The Scorecard instance to report on.

        Returns:
            A Markdown-formatted string.
        """
        result = scorecard.result
        grade = scorecard.overall_grade
        overall_score = scorecard._overall_score  # noqa: SLF001
        score_str = f"{overall_score:.3f}" if overall_score is not None else "N/A"
        case_count = len(result.case_results)
        failure_count = len(scorecard.failures)

        lines: list[str] = [
            f"# Agent Scorecard — {result.suite_name}",
            "",
            f"**Overall grade:** {grade}  ",
            f"**Overall score:** {score_str}  ",
            f"**Cases:** {case_count}  ",
            f"**Failures:** {failure_count}",
            "",
        ]

        if scorecard.metric_summary:
            lines += [
                "## Metric Summary",
                "",
                "| Metric | Mean | Min | Max | Count | Weight | Bar |",
                "|--------|-----:|----:|----:|------:|-------:|-----|",
            ]
            for name, summary in sorted(scorecard.metric_summary.items()):
                weight = _METRIC_WEIGHTS.get(name)
                weight_str = f"{weight:.0%}" if weight is not None else "—"
                bar = _ascii_bar(summary.mean)
                lines.append(
                    f"| {name} | {summary.mean:.3f} | {summary.min:.3f} | "
                    f"{summary.max:.3f} | {summary.count} | {weight_str} | `{bar}` |"
                )
            lines.append("")

        if scorecard.failures:
            lines += [f"## Failures ({failure_count})", ""]
            for i, tcr in enumerate(scorecard.failures, 1):
                failed_metrics = [
                    mr.name
                    for mr in tcr.metric_results.values()
                    if mr.passed is False
                ]
                snippet = tcr.test_case.input[:80]
                lines.append(
                    f"{i}. `{snippet}` — failed: {', '.join(failed_metrics)}"
                )
            lines.append("")

        return "\n".join(lines)
