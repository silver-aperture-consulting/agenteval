"""Cost-aware metric weighting and Pareto frontier analysis."""
from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from agenteval.core.grades import score_to_grade
from agenteval.core.models import EvalResult


class CostAwareResult(BaseModel):
    """Evaluation result that includes cost-quality analysis."""

    model_config = ConfigDict(frozen=True)

    model_name: str
    quality_score: float
    cost_per_query: float
    cost_efficiency: float
    total_cost: float
    total_queries: int
    grade: str
    on_pareto_frontier: bool = False


class CostAwareScorecard:
    """Scorecard that factors in cost per evaluation.

    Args:
        cost_weight: Weight given to cost efficiency in the combined score.
                     0.0 = ignore cost entirely, 1.0 = cost is everything.
                     Default 0.2 = 80% quality, 20% cost.
        cost_metric_name: Name of the cost metric in EvalResult.
                          Default "cost".
    """

    def __init__(
        self,
        cost_weight: float = 0.2,
        cost_metric_name: str = "cost",
    ) -> None:
        if not 0.0 <= cost_weight <= 1.0:
            raise ValueError(f"cost_weight must be in [0, 1], got {cost_weight}")
        self._cost_weight = cost_weight
        self._cost_metric_name = cost_metric_name

    def compute(self, result: EvalResult, model_name: str = "unknown") -> CostAwareResult:
        """Compute cost-aware result for a single evaluation run.

        Quality score is the mean of all non-cost metric scores.
        Cost per query is extracted from the cost metric scores or token usage.
        """
        all_quality_scores: list[float] = []
        all_cost_scores: list[float] = []
        total_queries = len(result.case_results)

        for tcr in result.case_results:
            for name, mr in tcr.metric_results.items():
                if mr.score is None:
                    continue
                if name == self._cost_metric_name:
                    all_cost_scores.append(mr.score)
                else:
                    all_quality_scores.append(mr.score)

        quality_score = (
            sum(all_quality_scores) / len(all_quality_scores)
            if all_quality_scores
            else 0.0
        )

        # Cost per query: use raw cost from metadata or derive from cost metric score
        # Cost metric score is normalized (1.0 = cheap), so we invert for raw cost
        total_cost = 0.0
        for tcr in result.case_results:
            # Try metadata first
            if isinstance(tcr.agent_response.raw, dict):
                query_cost = tcr.agent_response.raw.get("cost", 0.0)
                if isinstance(query_cost, (int, float)):
                    total_cost += query_cost
                    continue
            # Try token usage
            if tcr.agent_response.tokens_used is not None:
                # Rough estimate: $0.01 per 1000 tokens
                total_cost += tcr.agent_response.tokens_used.total_tokens * 0.00001
                continue
            # Fallback: use cost metric score inversely
            cost_mr = tcr.metric_results.get(self._cost_metric_name)
            if cost_mr and cost_mr.score is not None:
                # Score of 1.0 means cheap (~$0), 0.0 means expensive (~$0.10)
                total_cost += (1.0 - cost_mr.score) * 0.10

        cost_per_query = total_cost / total_queries if total_queries > 0 else 0.0

        # Cost efficiency: quality per dollar (higher = better)
        cost_efficiency = (
            quality_score / cost_per_query if cost_per_query > 0 else float("inf")
        )

        grade = score_to_grade(quality_score)

        return CostAwareResult(
            model_name=model_name,
            quality_score=quality_score,
            cost_per_query=cost_per_query,
            cost_efficiency=cost_efficiency,
            total_cost=total_cost,
            total_queries=total_queries,
            grade=grade,
        )

    def compare(
        self,
        results: dict[str, EvalResult],
    ) -> list[CostAwareResult]:
        """Compare multiple models and identify Pareto-optimal ones."""
        raw_results = [self.compute(r, name) for name, r in results.items()]
        frontier = self._pareto_frontier(raw_results)
        return [
            r.model_copy(update={"on_pareto_frontier": r.model_name in frontier})
            for r in raw_results
        ]

    @staticmethod
    def _pareto_frontier(results: list[CostAwareResult]) -> set[str]:
        """Identify models on the Pareto frontier (quality vs cost).

        A model is Pareto-optimal if no other model has both:
        - Higher or equal quality_score
        - Lower or equal cost_per_query
        (with at least one strict inequality)
        """
        frontier: set[str] = set()
        for candidate in results:
            dominated = False
            for other in results:
                if other.model_name == candidate.model_name:
                    continue
                if (
                    other.quality_score >= candidate.quality_score
                    and other.cost_per_query <= candidate.cost_per_query
                    and (
                        other.quality_score > candidate.quality_score
                        or other.cost_per_query < candidate.cost_per_query
                    )
                ):
                    dominated = True
                    break
            if not dominated:
                frontier.add(candidate.model_name)
        return frontier

    def print_comparison(self, results: list[CostAwareResult]) -> None:
        """Print a Rich table comparing models with Pareto markers."""
        from rich import box
        from rich.console import Console
        from rich.table import Table

        console = Console()
        table = Table(
            title="Cost-Aware Model Comparison",
            box=box.SIMPLE_HEAD,
            show_header=True,
            header_style="bold magenta",
        )
        table.add_column("Model", style="cyan")
        table.add_column("Quality", justify="right")
        table.add_column("Grade", justify="center")
        table.add_column("Cost/Query", justify="right")
        table.add_column("Efficiency", justify="right")
        table.add_column("Pareto", justify="center")

        for r in sorted(results, key=lambda x: x.quality_score, reverse=True):
            pareto_marker = "[bold green]Yes[/]" if r.on_pareto_frontier else "No"
            eff_str = f"{r.cost_efficiency:.1f}" if r.cost_efficiency != float("inf") else "inf"
            table.add_row(
                r.model_name,
                f"{r.quality_score:.3f}",
                r.grade,
                f"${r.cost_per_query:.4f}",
                eff_str,
                pareto_marker,
            )

        console.print(table)
