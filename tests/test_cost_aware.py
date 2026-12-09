"""Tests for cost-aware metric weighting (Enhancement 7)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError as PydanticFrozenError

from agenteval.compare.cost_aware import CostAwareResult, CostAwareScorecard
from agenteval.core.models import (
    AgentResponse,
    EvalResult,
    MetricResult,
    TestCase,
    TestCaseResult,
    TokenUsage,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_response(
    output: str = "answer",
    latency_ms: float = 100.0,
    raw: object = None,
    tokens: TokenUsage | None = None,
) -> AgentResponse:
    return AgentResponse(
        output=output,
        tool_calls=[],
        latency_ms=latency_ms,
        raw=raw,
        tokens_used=tokens,
    )


def _make_eval_result(
    metric_scores: dict[str, float],
    n_cases: int = 1,
    raw: object = None,
    tokens: TokenUsage | None = None,
) -> EvalResult:
    tcrs = []
    for _ in range(n_cases):
        tc = TestCase(input="q")
        resp = _make_response(raw=raw, tokens=tokens)
        mrs = {
            name: MetricResult(name=name, score=score, details="")
            for name, score in metric_scores.items()
        }
        tcrs.append(TestCaseResult(test_case=tc, agent_response=resp, metric_results=mrs))
    return EvalResult(suite_name="suite", case_results=tcrs)


# ---------------------------------------------------------------------------
# CostAwareResult
# ---------------------------------------------------------------------------


class TestCostAwareResult:
    def test_creation(self) -> None:
        result = CostAwareResult(
            model_name="gpt-4",
            quality_score=0.90,
            cost_per_query=0.05,
            cost_efficiency=18.0,
            total_cost=5.0,
            total_queries=100,
            grade="A",
        )
        assert result.model_name == "gpt-4"
        assert result.quality_score == pytest.approx(0.90)
        assert result.on_pareto_frontier is False

    def test_all_fields(self) -> None:
        result = CostAwareResult(
            model_name="test",
            quality_score=0.5,
            cost_per_query=0.01,
            cost_efficiency=50.0,
            total_cost=1.0,
            total_queries=100,
            grade="C",
            on_pareto_frontier=True,
        )
        assert result.on_pareto_frontier is True
        assert result.grade == "C"

    def test_frozen(self) -> None:
        result = CostAwareResult(
            model_name="test",
            quality_score=0.5,
            cost_per_query=0.01,
            cost_efficiency=50.0,
            total_cost=1.0,
            total_queries=100,
            grade="C",
        )
        with pytest.raises(PydanticFrozenError):
            result.model_name = "other"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# CostAwareScorecard
# ---------------------------------------------------------------------------


class TestCostAwareScorecard:
    def test_compute_with_cost_data(self) -> None:
        er = _make_eval_result({"accuracy": 0.90, "safety": 0.80, "cost": 0.70})
        sc = CostAwareScorecard()
        result = sc.compute(er, model_name="test-model")
        # Quality excludes cost metric
        assert result.quality_score == pytest.approx(0.85)  # mean(0.90, 0.80)
        assert result.model_name == "test-model"
        assert result.total_queries == 1

    def test_compute_without_cost_data(self) -> None:
        er = _make_eval_result({"accuracy": 0.90, "safety": 0.80})
        sc = CostAwareScorecard()
        result = sc.compute(er, model_name="no-cost")
        assert result.quality_score == pytest.approx(0.85)
        assert result.cost_per_query == pytest.approx(0.0)

    def test_invalid_cost_weight_raises(self) -> None:
        with pytest.raises(ValueError, match="cost_weight must be in"):
            CostAwareScorecard(cost_weight=1.5)
        with pytest.raises(ValueError, match="cost_weight must be in"):
            CostAwareScorecard(cost_weight=-0.1)

    def test_compute_with_token_usage(self) -> None:
        tokens = TokenUsage(prompt_tokens=500, completion_tokens=200, total_tokens=700)
        er = _make_eval_result({"accuracy": 0.90}, tokens=tokens)
        sc = CostAwareScorecard()
        result = sc.compute(er)
        # 700 tokens * 0.00001 = 0.007
        assert result.total_cost == pytest.approx(0.007, abs=0.001)

    def test_compute_with_raw_cost(self) -> None:
        er = _make_eval_result({"accuracy": 0.90}, raw={"cost": 0.05})
        sc = CostAwareScorecard()
        result = sc.compute(er)
        assert result.total_cost == pytest.approx(0.05)
        assert result.cost_per_query == pytest.approx(0.05)

    def test_grade_computation(self) -> None:
        er = _make_eval_result({"accuracy": 0.96})
        sc = CostAwareScorecard()
        result = sc.compute(er)
        assert result.grade == "A+"


# ---------------------------------------------------------------------------
# Pareto Frontier
# ---------------------------------------------------------------------------


class TestParetoFrontier:
    def test_single_model_always_on_frontier(self) -> None:
        results = [
            CostAwareResult(
                model_name="only",
                quality_score=0.80,
                cost_per_query=0.05,
                cost_efficiency=16.0,
                total_cost=5.0,
                total_queries=100,
                grade="B",
            ),
        ]
        frontier = CostAwareScorecard._pareto_frontier(results)
        assert "only" in frontier

    def test_two_models_one_dominates(self) -> None:
        results = [
            CostAwareResult(
                model_name="better",
                quality_score=0.95,
                cost_per_query=0.02,
                cost_efficiency=47.5,
                total_cost=2.0,
                total_queries=100,
                grade="A+",
            ),
            CostAwareResult(
                model_name="worse",
                quality_score=0.80,
                cost_per_query=0.05,
                cost_efficiency=16.0,
                total_cost=5.0,
                total_queries=100,
                grade="B",
            ),
        ]
        frontier = CostAwareScorecard._pareto_frontier(results)
        assert "better" in frontier
        assert "worse" not in frontier

    def test_two_models_neither_dominates(self) -> None:
        """High quality expensive vs lower quality cheap — both on frontier."""
        results = [
            CostAwareResult(
                model_name="expensive_good",
                quality_score=0.95,
                cost_per_query=0.10,
                cost_efficiency=9.5,
                total_cost=10.0,
                total_queries=100,
                grade="A+",
            ),
            CostAwareResult(
                model_name="cheap_ok",
                quality_score=0.80,
                cost_per_query=0.01,
                cost_efficiency=80.0,
                total_cost=1.0,
                total_queries=100,
                grade="B",
            ),
        ]
        frontier = CostAwareScorecard._pareto_frontier(results)
        assert "expensive_good" in frontier
        assert "cheap_ok" in frontier

    def test_three_models_mixed(self) -> None:
        results = [
            CostAwareResult(
                model_name="best",
                quality_score=0.95,
                cost_per_query=0.08,
                cost_efficiency=11.9,
                total_cost=8.0,
                total_queries=100,
                grade="A+",
            ),
            CostAwareResult(
                model_name="cheap",
                quality_score=0.75,
                cost_per_query=0.01,
                cost_efficiency=75.0,
                total_cost=1.0,
                total_queries=100,
                grade="C",
            ),
            CostAwareResult(
                model_name="dominated",
                quality_score=0.70,
                cost_per_query=0.05,
                cost_efficiency=14.0,
                total_cost=5.0,
                total_queries=100,
                grade="C",
            ),
        ]
        frontier = CostAwareScorecard._pareto_frontier(results)
        assert "best" in frontier
        assert "cheap" in frontier
        assert "dominated" not in frontier

    def test_all_identical(self) -> None:
        results = [
            CostAwareResult(
                model_name=f"model_{i}",
                quality_score=0.80,
                cost_per_query=0.05,
                cost_efficiency=16.0,
                total_cost=5.0,
                total_queries=100,
                grade="B",
            )
            for i in range(3)
        ]
        frontier = CostAwareScorecard._pareto_frontier(results)
        # All identical — none dominates another, all on frontier
        assert len(frontier) == 3

    def test_equal_quality_different_cost(self) -> None:
        results = [
            CostAwareResult(
                model_name="cheap",
                quality_score=0.90,
                cost_per_query=0.01,
                cost_efficiency=90.0,
                total_cost=1.0,
                total_queries=100,
                grade="A",
            ),
            CostAwareResult(
                model_name="expensive",
                quality_score=0.90,
                cost_per_query=0.10,
                cost_efficiency=9.0,
                total_cost=10.0,
                total_queries=100,
                grade="A",
            ),
        ]
        frontier = CostAwareScorecard._pareto_frontier(results)
        assert "cheap" in frontier
        assert "expensive" not in frontier


# ---------------------------------------------------------------------------
# Compare (integration)
# ---------------------------------------------------------------------------


class TestCostAwareCompare:
    def test_compare_multiple_models(self) -> None:
        results = {
            "model_a": _make_eval_result({"accuracy": 0.95, "cost": 0.3}, raw={"cost": 0.08}),
            "model_b": _make_eval_result({"accuracy": 0.80, "cost": 0.9}, raw={"cost": 0.01}),
        }
        sc = CostAwareScorecard()
        compared = sc.compare(results)
        assert len(compared) == 2
        names = {r.model_name for r in compared}
        assert "model_a" in names
        assert "model_b" in names

    def test_pareto_flags_set(self) -> None:
        results = {
            "best": _make_eval_result({"accuracy": 0.95}, raw={"cost": 0.01}),
            "worst": _make_eval_result({"accuracy": 0.50}, raw={"cost": 0.10}),
        }
        sc = CostAwareScorecard()
        compared = sc.compare(results)
        best_r = next(r for r in compared if r.model_name == "best")
        worst_r = next(r for r in compared if r.model_name == "worst")
        assert best_r.on_pareto_frontier is True
        assert worst_r.on_pareto_frontier is False

    def test_efficiency_ranking(self) -> None:
        results = {
            "efficient": _make_eval_result({"accuracy": 0.90}, raw={"cost": 0.001}),
            "inefficient": _make_eval_result({"accuracy": 0.90}, raw={"cost": 0.100}),
        }
        sc = CostAwareScorecard()
        compared = sc.compare(results)
        eff = next(r for r in compared if r.model_name == "efficient")
        ineff = next(r for r in compared if r.model_name == "inefficient")
        assert eff.cost_efficiency > ineff.cost_efficiency


# ---------------------------------------------------------------------------
# Edge Cases
# ---------------------------------------------------------------------------


class TestCostAwareEdgeCases:
    def test_zero_cost(self) -> None:
        er = _make_eval_result({"accuracy": 0.90})
        sc = CostAwareScorecard()
        result = sc.compute(er)
        assert result.cost_per_query == pytest.approx(0.0)
        # Efficiency should be inf when cost is 0
        assert result.cost_efficiency == float("inf")

    def test_zero_quality(self) -> None:
        er = _make_eval_result({"accuracy": 0.0}, raw={"cost": 0.05})
        sc = CostAwareScorecard()
        result = sc.compute(er)
        assert result.quality_score == pytest.approx(0.0)
        assert result.grade == "F"

    def test_empty_eval_result(self) -> None:
        er = EvalResult(suite_name="empty", case_results=[])
        sc = CostAwareScorecard()
        result = sc.compute(er)
        assert result.total_queries == 0
        assert result.quality_score == pytest.approx(0.0)
