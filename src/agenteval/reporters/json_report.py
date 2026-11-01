"""JsonReporter: serialises a Scorecard to JSON."""
from __future__ import annotations

import json
from typing import Any

from agenteval.core.scorecard import Scorecard
from agenteval.reporters.base import BaseReporter


class JsonReporter(BaseReporter):
    """Reporter that serialises a Scorecard to a JSON string."""

    def report(self, scorecard: Scorecard) -> str:
        """Serialise *scorecard* to an indented JSON string.

        The produced object contains:
        - ``suite_name``
        - ``overall_grade``
        - ``overall_score``
        - ``case_count``
        - ``failure_count``
        - ``metrics`` — dict of metric name → {mean, min, max, count}
        - ``metric_summary`` — alias for ``metrics`` (backwards-compatible key)
        - ``metadata``

        Args:
            scorecard: The Scorecard instance to report on.

        Returns:
            A JSON string.
        """
        result = scorecard.result
        overall_score = scorecard._overall_score  # noqa: SLF001

        metric_data = {
            name: {
                "mean": summary.mean,
                "min": summary.min,
                "max": summary.max,
                "count": summary.count,
            }
            for name, summary in scorecard.metric_summary.items()
        }

        data: dict[str, Any] = {
            "suite_name": result.suite_name,
            "overall_grade": scorecard.overall_grade,
            "overall_score": overall_score,
            "case_count": len(result.case_results),
            "failure_count": len(scorecard.failures),
            "metrics": metric_data,
            # backwards-compatible alias used by Scorecard.save() prior to Task 8
            "metric_summary": metric_data,
            "metadata": result.metadata,
        }
        return json.dumps(data, indent=2)
