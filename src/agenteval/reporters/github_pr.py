"""GitHubPRReporter: posts a Markdown scorecard as a GitHub PR comment."""
from __future__ import annotations

from agenteval.core.scorecard import Scorecard
from agenteval.reporters.base import BaseReporter
from agenteval.reporters.markdown import MarkdownReporter

_GITHUB_API_BASE = "https://api.github.com"


class GitHubPRReporter(BaseReporter):
    """Reporter that posts a Markdown scorecard comment on a GitHub pull request.

    Args:
        token: A GitHub personal access token (or Actions ``GITHUB_TOKEN``).
        repo: Repository in ``owner/name`` format, e.g. ``"acme/myrepo"``.
        pr_number: The pull request number to comment on.
    """

    def __init__(self, token: str, repo: str, pr_number: int) -> None:
        self.token = token
        self.repo = repo
        self.pr_number = pr_number
        self._markdown_reporter = MarkdownReporter()

    def report(self, scorecard: Scorecard) -> str:
        """Return the Markdown body that would be posted as a PR comment.

        Args:
            scorecard: The Scorecard instance to report on.

        Returns:
            A Markdown-formatted string.
        """
        return self._markdown_reporter.report(scorecard)

    def save(self, scorecard: Scorecard, path: str = "") -> None:  # noqa: ARG002
        """Post the scorecard as a comment on the configured GitHub PR.

        The *path* argument is ignored; the comment is always posted via the
        GitHub REST API.

        Args:
            scorecard: The Scorecard instance to report on.
            path: Ignored — present only to satisfy the :class:`BaseReporter` interface.

        Raises:
            httpx.HTTPStatusError: If the GitHub API returns an error response.
            ImportError: If ``httpx`` is not installed (``pip install "agenteval[github]"``).
        """
        try:
            import httpx  # noqa: PLC0415
        except ImportError as exc:
            raise ImportError(
                "httpx is required for GitHubPRReporter. "
                'Install it with: pip install "agenteval[github]"'
            ) from exc

        body = self.report(scorecard)
        url = f"{_GITHUB_API_BASE}/repos/{self.repo}/issues/{self.pr_number}/comments"
        headers = {
            "Authorization": f"Bearer {self.token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        response = httpx.post(url, headers=headers, json={"body": body})
        response.raise_for_status()
