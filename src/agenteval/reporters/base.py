"""BaseReporter ABC for agenteval reporters."""

from __future__ import annotations

from abc import ABC, abstractmethod

from agenteval.core.scorecard import Scorecard


class BaseReporter(ABC):
    """Abstract base class for all scorecard reporters."""

    @abstractmethod
    def report(self, scorecard: Scorecard) -> str:
        """Generate a report string from *scorecard*.

        Args:
            scorecard: The Scorecard instance to report on.

        Returns:
            A string representation of the report.
        """
        ...

    def save(self, scorecard: Scorecard, path: str) -> None:
        """Write the report to *path*.

        The default implementation calls :meth:`report` and writes the result
        to a UTF-8 text file.  Subclasses may override this (e.g.
        :class:`GitHubPRReporter` ignores *path* and posts via the API).

        Args:
            scorecard: The Scorecard instance to report on.
            path: Destination file path.
        """
        content = self.report(scorecard)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(content)
