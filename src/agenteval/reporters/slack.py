"""SlackReporter: posts a formatted scorecard message to a Slack webhook."""

from __future__ import annotations

from agenteval.core.scorecard import Scorecard
from agenteval.reporters.base import BaseReporter


class SlackReporter(BaseReporter):
    """Reporter that posts a scorecard summary to Slack via an incoming webhook.

    Args:
        webhook_url: The Slack incoming webhook URL.
    """

    def __init__(self, webhook_url: str) -> None:
        self._webhook_url = webhook_url

    def report(self, scorecard: Scorecard) -> str:
        """Build a Slack-formatted message string (plain text with mrkdwn blocks)."""
        result = scorecard.result
        grade = scorecard.overall_grade
        overall_score = scorecard.overall_score
        score_str = f"{overall_score:.3f}" if overall_score is not None else "N/A"
        case_count = len(result.case_results)
        failure_count = len(scorecard.failures)

        lines = [
            f"*Agent Scorecard -- {result.suite_name}*",
            f"Grade: *{grade}*  |  Score: {score_str}  |  Cases: {case_count}  |  Failures: {failure_count}",
        ]

        if scorecard.metric_summary:
            lines.append("")
            for name, summary in sorted(scorecard.metric_summary.items()):
                lines.append(
                    f"  {name}: mean={summary.mean:.3f}  min={summary.min:.3f}  max={summary.max:.3f}"
                )

        if scorecard.failures:
            lines.append("")
            lines.append(f"*Failures ({failure_count}):*")
            for i, tcr in enumerate(scorecard.failures[:5], 1):
                failed = [mr.name for mr in tcr.metric_results.values() if mr.passed is False]
                lines.append(f"  {i}. `{tcr.test_case.input[:60]}` -- {', '.join(failed)}")
            if len(scorecard.failures) > 5:
                lines.append(f"  ... and {len(scorecard.failures) - 5} more")

        return "\n".join(lines)

    def save(self, scorecard: Scorecard, path: str = "") -> None:
        """Post the scorecard to Slack. *path* is ignored."""
        import httpx

        text = self.report(scorecard)
        payload = {
            "blocks": [
                {
                    "type": "section",
                    "text": {"type": "mrkdwn", "text": text},
                }
            ]
        }
        resp = httpx.post(self._webhook_url, json=payload)
        resp.raise_for_status()
