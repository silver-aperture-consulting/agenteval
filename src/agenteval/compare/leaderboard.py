"""Leaderboard: rank multiple agents on the same test suite."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from agenteval.core.models import EvalResult
from agenteval.core.scorecard import Scorecard


class LeaderboardEntry(BaseModel):
    """A single agent's position in the leaderboard."""

    model_config = ConfigDict(frozen=True)

    rank: int
    agent_name: str
    score: float
    grade: str


class LeaderboardResult(BaseModel):
    """Ranked list of agents evaluated on the same test suite."""

    rankings: list[LeaderboardEntry]

    def format(self) -> str:
        """Return a human-readable leaderboard as a string."""
        lines: list[str] = []
        lines.append("=" * 50)
        lines.append("Leaderboard")
        lines.append("=" * 50)
        for entry in self.rankings:
            lines.append(
                f"  #{entry.rank}  {entry.agent_name:<20s}  {entry.grade:<3s}  ({entry.score:.3f})"
            )
        lines.append("=" * 50)
        return "\n".join(lines)

    def print(self) -> None:
        """Print a human-readable leaderboard to stdout."""
        import sys

        sys.stdout.write(self.format() + "\n")


class Leaderboard:
    """Rank multiple agents on the same test suite.

    Usage::

        lb = Leaderboard()
        result = lb.rank({"agent_v1": result_v1, "agent_v2": result_v2})
        result.print()
    """

    def rank(self, results: dict[str, EvalResult]) -> LeaderboardResult:
        """Rank agents by their overall score (descending).

        Args:
            results: Mapping of agent name to its :class:`EvalResult`.

        Returns:
            A :class:`LeaderboardResult` with ranked entries.
        """
        scored: list[tuple[str, float, str]] = []
        for name, eval_result in results.items():
            sc = Scorecard(eval_result)
            overall = sc.overall_score if sc.overall_score is not None else 0.0
            scored.append((name, overall, sc.overall_grade))

        # Sort descending by score
        scored.sort(key=lambda x: x[1], reverse=True)

        entries = [
            LeaderboardEntry(rank=i, agent_name=name, score=s, grade=grade)
            for i, (name, s, grade) in enumerate(scored, 1)
        ]
        return LeaderboardResult(rankings=entries)


def leaderboard(results: dict[str, EvalResult]) -> LeaderboardResult:
    """Convenience function to rank multiple agents.

    Args:
        results: Mapping of agent name to its :class:`EvalResult`.

    Returns:
        A :class:`LeaderboardResult`.
    """
    return Leaderboard().rank(results)
