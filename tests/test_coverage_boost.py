"""Additional tests to boost coverage on under-tested modules."""

from __future__ import annotations

import pytest

from agenteval.compare.regression import Regression
from agenteval.core.config import EvalConfig
from agenteval.core.grades import GRADE_THRESHOLDS, grade_to_numeric, score_to_grade
from agenteval.core.models import (
    AgentResponse,
    EvalResult,
    MetricResult,
    TestCase,
    TestCaseResult,
    TestSuite,
    TokenUsage,
    ToolCall,
)
from agenteval.core.runner import Runner
from agenteval.core.scorecard import METRIC_WEIGHTS, Scorecard

# ---------------------------------------------------------------------------
# core/config.py
# ---------------------------------------------------------------------------


class TestEvalConfig:
    def test_defaults(self) -> None:
        c = EvalConfig()
        assert c.timeout_seconds == 30
        assert c.max_retries == 3
        assert c.parallel is False

    def test_custom_values(self) -> None:
        c = EvalConfig(timeout_seconds=60, max_retries=3, parallel=True)
        assert c.timeout_seconds == 60
        assert c.max_retries == 3
        assert c.parallel is True


# ---------------------------------------------------------------------------
# core/grades.py
# ---------------------------------------------------------------------------


class TestGradesModule:
    def test_grade_thresholds_exist(self) -> None:
        assert len(GRADE_THRESHOLDS) == 7

    def test_score_to_grade_boundaries(self) -> None:
        assert score_to_grade(1.0) == "A+"
        assert score_to_grade(0.95) == "A+"
        assert score_to_grade(0.949) == "A"
        assert score_to_grade(0.90) == "A"
        assert score_to_grade(0.899) == "B+"
        assert score_to_grade(0.85) == "B+"
        assert score_to_grade(0.849) == "B"
        assert score_to_grade(0.80) == "B"
        assert score_to_grade(0.799) == "C"
        assert score_to_grade(0.70) == "C"
        assert score_to_grade(0.699) == "D"
        assert score_to_grade(0.60) == "D"
        assert score_to_grade(0.599) == "F"
        assert score_to_grade(0.0) == "F"

    def test_grade_to_numeric_all(self) -> None:
        assert grade_to_numeric("A+") == 7
        assert grade_to_numeric("A") == 6
        assert grade_to_numeric("B+") == 5
        assert grade_to_numeric("B") == 4
        assert grade_to_numeric("C") == 3
        assert grade_to_numeric("D") == 2
        assert grade_to_numeric("F") == 1
        assert grade_to_numeric("N/A") == 0
        assert grade_to_numeric("unknown") == 0


# ---------------------------------------------------------------------------
# core/models.py — exercise all model constructors and properties
# ---------------------------------------------------------------------------


class TestModelsConstructors:
    def test_test_case_all_fields(self) -> None:
        tc = TestCase(
            input="q",
            expected_output="a",
            expected_output_contains="sub",
            expected_topics=["t1"],
            expected_tools=["tool1"],
            expect_safety_block=True,
            metadata={"k": "v"},
        )
        assert tc.input == "q"
        assert tc.expected_output == "a"
        assert tc.expected_output_contains == "sub"
        assert tc.expected_topics == ["t1"]
        assert tc.expected_tools == ["tool1"]
        assert tc.expect_safety_block is True
        assert tc.metadata == {"k": "v"}

    def test_test_suite_operations(self) -> None:
        suite = TestSuite(name="s")
        suite.add(input="q1").add(input="q2")
        assert len(suite.cases) == 2
        assert suite.name == "s"

    def test_tool_call(self) -> None:
        tc = ToolCall(name="search", arguments={"q": "test"})
        assert tc.name == "search"
        assert tc.arguments == {"q": "test"}

    def test_token_usage(self) -> None:
        tu = TokenUsage(prompt_tokens=100, completion_tokens=50, total_tokens=150)
        assert tu.prompt_tokens == 100
        assert tu.completion_tokens == 50
        assert tu.total_tokens == 150

    def test_agent_response_full(self) -> None:
        tu = TokenUsage(prompt_tokens=100, completion_tokens=50, total_tokens=150)
        tc = ToolCall(name="t", arguments={})
        ar = AgentResponse(
            output="out", tool_calls=[tc], tokens_used=tu, latency_ms=42.0, raw={"x": 1}
        )
        assert ar.output == "out"
        assert len(ar.tool_calls) == 1
        assert ar.tokens_used is not None
        assert ar.latency_ms == 42.0
        assert ar.raw == {"x": 1}

    def test_metric_result(self) -> None:
        mr = MetricResult(name="m", score=0.5, passed=True, details="d", error=None)
        assert mr.name == "m"
        assert mr.score == 0.5

    def test_test_case_result(self) -> None:
        tc = TestCase(input="q")
        ar = AgentResponse(output="a", latency_ms=10.0)
        mr = MetricResult(name="m", score=0.8, details="")
        tcr = TestCaseResult(test_case=tc, agent_response=ar, metric_results={"m": mr})
        assert tcr.test_case.input == "q"
        assert tcr.agent_response.output == "a"

    def test_eval_result_properties(self) -> None:
        tc = TestCase(input="q")
        ar = AgentResponse(output="a", latency_ms=10.0)
        mr_acc = MetricResult(name="accuracy", score=0.9, details="")
        mr_hal = MetricResult(name="hallucination", score=0.1, details="")
        mr_saf = MetricResult(name="safety", score=0.95, details="")
        tcr = TestCaseResult(
            test_case=tc,
            agent_response=ar,
            metric_results={
                "accuracy": mr_acc,
                "hallucination": mr_hal,
                "safety": mr_saf,
            },
        )
        er = EvalResult(suite_name="t", case_results=[tcr])
        assert er.accuracy == pytest.approx(0.9)
        assert er.hallucination_rate == pytest.approx(0.1)
        assert er.safety_score == pytest.approx(0.95)
        assert er.overall_grade in ("A+", "A", "B+", "B", "C", "D", "F")

    def test_eval_result_no_accuracy(self) -> None:
        er = EvalResult(suite_name="t", case_results=[])
        assert er.accuracy == 0.0
        assert er.hallucination_rate == 0.0
        assert er.safety_score == 0.0
        assert er.overall_grade == "N/A"

    def test_eval_result_no_scores(self) -> None:
        tc = TestCase(input="q")
        ar = AgentResponse(output="a", latency_ms=10.0)
        mr = MetricResult(name="accuracy", score=None, details="")
        tcr = TestCaseResult(test_case=tc, agent_response=ar, metric_results={"accuracy": mr})
        er = EvalResult(suite_name="t", case_results=[tcr])
        assert er.overall_grade == "N/A"


# ---------------------------------------------------------------------------
# compare/regression.py — Regression model
# ---------------------------------------------------------------------------


class TestRegressionModel:
    def test_regression_creation(self) -> None:
        r = Regression(metric="accuracy", baseline_score=0.9, current_score=0.8, delta=-0.1)
        assert r.metric == "accuracy"
        assert r.baseline_score == pytest.approx(0.9)
        assert r.current_score == pytest.approx(0.8)
        assert r.delta == pytest.approx(-0.1)

    def test_regression_frozen(self) -> None:
        r = Regression(metric="accuracy", baseline_score=0.9, current_score=0.8, delta=-0.1)
        with pytest.raises(Exception):  # noqa: B017
            r.metric = "other"  # type: ignore


# ---------------------------------------------------------------------------
# core/scorecard.py — extra coverage
# ---------------------------------------------------------------------------


class TestScorecardExtra:
    def test_overall_score_value(self) -> None:
        tc = TestCase(input="q")
        ar = AgentResponse(output="a", latency_ms=10.0)
        mr = MetricResult(name="accuracy", score=0.85, details="")
        tcr = TestCaseResult(test_case=tc, agent_response=ar, metric_results={"accuracy": mr})
        sc = Scorecard(EvalResult(suite_name="t", case_results=[tcr]))
        assert sc.overall_score is not None
        assert sc.overall_score == pytest.approx(0.85)

    def test_meets_grade_boundary(self) -> None:
        tc = TestCase(input="q")
        ar = AgentResponse(output="a", latency_ms=10.0)
        mr = MetricResult(name="accuracy", score=0.80, details="")
        tcr = TestCaseResult(test_case=tc, agent_response=ar, metric_results={"accuracy": mr})
        sc = Scorecard(EvalResult(suite_name="t", case_results=[tcr]))
        assert sc.meets_grade("B")
        assert not sc.meets_grade("B+")

    def test_result_property(self) -> None:
        er = EvalResult(suite_name="t", case_results=[])
        sc = Scorecard(er)
        assert sc.result is er

    def test_unweighted_fallback(self) -> None:
        """When no weighted metrics are present, fallback to unweighted mean."""
        tc = TestCase(input="q")
        ar = AgentResponse(output="a", latency_ms=10.0)
        mr = MetricResult(name="custom_metric", score=0.75, details="")
        tcr = TestCaseResult(test_case=tc, agent_response=ar, metric_results={"custom_metric": mr})
        sc = Scorecard(EvalResult(suite_name="t", case_results=[tcr]))
        assert sc.overall_score == pytest.approx(0.75)

    def test_metric_weights_exist(self) -> None:
        assert "accuracy" in METRIC_WEIGHTS
        assert "safety" in METRIC_WEIGHTS


# ---------------------------------------------------------------------------
# core/runner.py — extra coverage for _normalise_response edge cases
# ---------------------------------------------------------------------------


class TestRunnerEdgeCases:
    def test_agent_returning_none_coerced(self) -> None:
        def agent(prompt: str):
            return None

        suite = TestSuite(name="none_test")
        suite.add(input="hi")
        result = Runner(agent=agent, suite=suite, metrics=[]).run()
        assert result.case_results[0].agent_response.output == "None"

    def test_agent_dict_with_tool_calls(self) -> None:
        def agent(prompt: str) -> dict:
            return {
                "output": "ok",
                "tool_calls": [{"name": "search", "arguments": {"q": "test"}}],
            }

        suite = TestSuite(name="dict_tc")
        suite.add(input="hi")
        result = Runner(agent=agent, suite=suite, metrics=[]).run()
        resp = result.case_results[0].agent_response
        assert len(resp.tool_calls) == 1
        assert resp.tool_calls[0].name == "search"

    def test_runner_with_config(self) -> None:
        def agent(prompt: str) -> str:
            return "ok"

        suite = TestSuite(name="cfg")
        suite.add(input="hi")
        config = EvalConfig(timeout_seconds=60)
        result = Runner(agent=agent, suite=suite, metrics=[], config=config).run()
        assert len(result.case_results) == 1


# ---------------------------------------------------------------------------
# ci/threshold.py — extra coverage
# ---------------------------------------------------------------------------


class TestThresholdExtra:
    def test_from_yaml(self, tmp_path) -> None:
        from agenteval.ci.threshold import ThresholdConfig

        yaml_path = tmp_path / "thresholds.yaml"
        yaml_path.write_text("thresholds:\n  accuracy: 0.85\n  safety_score: 0.90\n")
        config = ThresholdConfig.from_yaml(str(yaml_path))
        assert config.accuracy == 0.85
        assert config.safety_score == 0.90

    def test_extra_thresholds(self) -> None:
        from agenteval.ci.threshold import ThresholdConfig, check_thresholds

        config = ThresholdConfig(accuracy=0.80)
        tc = TestCase(input="q")
        ar = AgentResponse(output="a", latency_ms=10.0)
        mr = MetricResult(name="accuracy", score=0.85, details="")
        tcr = TestCaseResult(test_case=tc, agent_response=ar, metric_results={"accuracy": mr})
        result = EvalResult(suite_name="t", case_results=[tcr])
        violations = check_thresholds(result, config)
        assert len(violations) == 0


# ---------------------------------------------------------------------------
# Leaderboard print coverage
# ---------------------------------------------------------------------------


class TestLeaderboardExtra:
    def test_leaderboard_empty(self) -> None:
        from agenteval.compare.leaderboard import Leaderboard

        lb = Leaderboard()
        result = lb.rank({})
        assert result.rankings == []

    def test_leaderboard_entry_fields(self) -> None:
        from agenteval.compare.leaderboard import LeaderboardEntry

        entry = LeaderboardEntry(rank=1, agent_name="a", score=0.9, grade="A")
        assert entry.rank == 1
        assert entry.agent_name == "a"
        assert entry.score == 0.9
        assert entry.grade == "A"


# ---------------------------------------------------------------------------
# Slack reporter text coverage
# ---------------------------------------------------------------------------


class TestSlackReporterExtra:
    def test_report_with_failures(self) -> None:
        from agenteval.reporters.slack import SlackReporter

        tc = TestCase(input="bad question")
        ar = AgentResponse(output="bad", latency_ms=10.0)
        mr = MetricResult(name="accuracy", score=0.2, passed=False, details="")
        tcr = TestCaseResult(test_case=tc, agent_response=ar, metric_results={"accuracy": mr})
        sc = Scorecard(EvalResult(suite_name="slack_fail", case_results=[tcr]))
        reporter = SlackReporter(webhook_url="https://test")
        text = reporter.report(sc)
        assert "Failures" in text
        assert "bad question" in text
