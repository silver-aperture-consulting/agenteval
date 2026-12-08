"""HtmlReporter: generates a standalone HTML scorecard report."""
from __future__ import annotations

from agenteval.core.scorecard import METRIC_WEIGHTS, Scorecard
from agenteval.reporters.base import BaseReporter


class HtmlReporter(BaseReporter):
    """Reporter that produces a standalone HTML file with inline CSS."""

    def report(self, scorecard: Scorecard) -> str:
        result = scorecard.result
        grade = scorecard.overall_grade
        overall_score = scorecard.overall_score
        score_str = f"{overall_score:.3f}" if overall_score is not None else "N/A"
        case_count = len(result.case_results)
        failure_count = len(scorecard.failures)

        # Build metric rows
        metric_rows = ""
        for name, summary in sorted(scorecard.metric_summary.items()):
            weight = METRIC_WEIGHTS.get(name)
            weight_str = f"{weight:.0%}" if weight is not None else "&mdash;"
            pct = round(summary.mean * 100)
            metric_rows += (
                f"<tr>"
                f"<td>{_esc(name)}</td>"
                f"<td class='num'>{summary.mean:.3f}</td>"
                f"<td class='num'>{summary.min:.3f}</td>"
                f"<td class='num'>{summary.max:.3f}</td>"
                f"<td class='num'>{summary.count}</td>"
                f"<td class='num'>{weight_str}</td>"
                f"<td><div class='bar'><div class='fill' style='width:{pct}%'></div></div></td>"
                f"</tr>\n"
            )

        # Build failures section
        failures_html = ""
        if scorecard.failures:
            items = ""
            for i, tcr in enumerate(scorecard.failures, 1):
                failed_metrics = [
                    mr.name
                    for mr in tcr.metric_results.values()
                    if mr.passed is False
                ]
                snippet = _esc(tcr.test_case.input[:80])
                items += (
                    f"<li><code>{snippet}</code> &mdash; "
                    f"failed: {', '.join(failed_metrics)}</li>\n"
                )
            failures_html = (
                f"<h2>Failures ({failure_count})</h2>\n<ol>\n{items}</ol>\n"
            )

        grade_class = _grade_css_class(grade)

        return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Agent Scorecard &mdash; {_esc(result.suite_name)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
         max-width: 900px; margin: 2rem auto; padding: 0 1rem; color: #1a1a2e; }}
  h1 {{ border-bottom: 2px solid #e0e0e0; padding-bottom: .5rem; }}
  .summary {{ display: flex; gap: 2rem; flex-wrap: wrap; margin-bottom: 1.5rem; }}
  .card {{ background: #f8f9fa; border-radius: 8px; padding: 1rem 1.5rem; min-width: 120px; }}
  .card .label {{ font-size: .85rem; color: #666; }}
  .card .value {{ font-size: 1.5rem; font-weight: 700; }}
  .grade-good {{ color: #2e7d32; }}
  .grade-mid {{ color: #f57f17; }}
  .grade-bad {{ color: #c62828; }}
  table {{ width: 100%; border-collapse: collapse; margin: 1rem 0; }}
  th {{ text-align: left; border-bottom: 2px solid #ccc; padding: .5rem; font-size: .9rem; }}
  td {{ padding: .5rem; border-bottom: 1px solid #eee; }}
  td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .bar {{ background: #e0e0e0; border-radius: 4px; height: 14px; width: 100%; min-width: 80px; }}
  .fill {{ background: #1565c0; border-radius: 4px; height: 100%; }}
  ol {{ padding-left: 1.5rem; }}
  li {{ margin-bottom: .3rem; }}
  code {{ background: #f0f0f0; padding: 2px 4px; border-radius: 3px; font-size: .9em; }}
</style>
</head>
<body>
<h1>Agent Scorecard &mdash; {_esc(result.suite_name)}</h1>
<div class="summary">
  <div class="card"><div class="label">Grade</div><div class="value {grade_class}">{_esc(grade)}</div></div>
  <div class="card"><div class="label">Score</div><div class="value">{score_str}</div></div>
  <div class="card"><div class="label">Cases</div><div class="value">{case_count}</div></div>
  <div class="card"><div class="label">Failures</div><div class="value">{failure_count}</div></div>
</div>
<h2>Metric Summary</h2>
<table>
<thead><tr><th>Metric</th><th>Mean</th><th>Min</th><th>Max</th><th>Count</th><th>Weight</th><th>Bar</th></tr></thead>
<tbody>
{metric_rows}</tbody>
</table>
{failures_html}
</body>
</html>
"""


def _esc(text: str) -> str:
    """Minimal HTML escaping."""
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&#39;")
    )


def _grade_css_class(grade: str) -> str:
    if grade in ("A+", "A", "B+"):
        return "grade-good"
    if grade in ("B", "C"):
        return "grade-mid"
    return "grade-bad"
