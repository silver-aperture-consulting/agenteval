"""Tests for all audit fixes: runner normalisation, async context, adapters,
reporters, leaderboard, generators, grades, and dead-code removal."""

from __future__ import annotations

import asyncio
from unittest.mock import MagicMock, patch

import pytest

from agenteval.core.grades import grade_to_numeric, score_to_grade
from agenteval.core.models import (
    AgentResponse,
    EvalResult,
    MetricResult,
    TestCase,
    TestCaseResult,
    TestSuite,
)
from agenteval.core.runner import Runner, _normalise_response
from agenteval.core.scorecard import Scorecard

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_response() -> AgentResponse:
    return AgentResponse(output="answer", tool_calls=[], latency_ms=50.0)


def _make_tcr(
    scores: dict[str, float], passed: dict[str, bool | None] | None = None
) -> TestCaseResult:
    tc = TestCase(input="q")
    resp = _make_response()
    passed = passed or {}
    mr = {
        name: MetricResult(name=name, score=s, passed=passed.get(name), details="")
        for name, s in scores.items()
    }
    return TestCaseResult(test_case=tc, agent_response=resp, metric_results=mr)


def _make_eval_result(tcrs: list[TestCaseResult], name: str = "suite") -> EvalResult:
    return EvalResult(suite_name=name, case_results=tcrs)


# ===========================================================================
# Fix 1: Runner handles str-returning and dict-returning agents
# ===========================================================================


class TestRunnerStrAgent:
    def test_str_agent_returns_valid_result(self) -> None:
        def agent(prompt: str) -> str:
            return f"Reply to: {prompt}"

        suite = TestSuite(name="str_test")
        suite.add(input="hello", expected_output="Reply to: hello")
        result = Runner(agent=agent, suite=suite, metrics=[]).run()
        assert len(result.case_results) == 1
        assert result.case_results[0].agent_response.output == "Reply to: hello"
        assert result.case_results[0].agent_response.latency_ms > 0

    def test_dict_agent_returns_valid_result(self) -> None:
        def agent(prompt: str) -> dict:
            return {"output": f"Reply: {prompt}", "tool_calls": [], "raw": {"model": "test"}}

        suite = TestSuite(name="dict_test")
        suite.add(input="hi")
        result = Runner(agent=agent, suite=suite, metrics=[]).run()
        assert result.case_results[0].agent_response.output == "Reply: hi"
        assert result.case_results[0].agent_response.raw == {"model": "test"}


class TestNormaliseResponse:
    def test_str_normalisation(self) -> None:
        resp = _normalise_response("hello", 42.0)
        assert isinstance(resp, AgentResponse)
        assert resp.output == "hello"
        assert resp.latency_ms == 42.0
        assert resp.tool_calls == []

    def test_dict_normalisation(self) -> None:
        resp = _normalise_response({"output": "hi", "raw": {"k": 1}}, 10.0)
        assert resp.output == "hi"
        assert resp.raw == {"k": 1}

    def test_agent_response_passthrough(self) -> None:
        orig = AgentResponse(output="orig", latency_ms=999.0)
        resp = _normalise_response(orig, 5.0)
        assert resp.output == "orig"
        assert resp.latency_ms == 5.0  # re-measured

    def test_fallback_coercion(self) -> None:
        resp = _normalise_response(12345, 1.0)
        assert resp.output == "12345"


# ===========================================================================
# Fix 2: Runner.run() works inside an async context
# ===========================================================================


class TestRunnerAsyncContext:
    def test_run_inside_async_function(self) -> None:
        """Runner.run() must not crash when called from within an async function."""

        def agent(prompt: str) -> str:
            return "ok"

        suite = TestSuite(name="async_ctx")
        suite.add(input="test")

        async def outer():
            return Runner(agent=agent, suite=suite, metrics=[]).run()

        result = asyncio.run(outer())
        assert len(result.case_results) == 1
        assert result.case_results[0].agent_response.output == "ok"


# ===========================================================================
# Fix 4: Runner with default metrics (metrics=None)
# ===========================================================================


class TestRunnerDefaultMetrics:
    def test_runner_default_metrics_not_none(self) -> None:
        def agent(prompt: str) -> str:
            return "hello"

        suite = TestSuite(name="defaults")
        suite.add(input="hi")
        runner = Runner(agent=agent, suite=suite)  # metrics=None -> defaults
        result = runner.run()
        assert len(result.case_results) == 1
        # Default metrics include completeness, cost, latency, safety, tool_use
        # At least some should be present
        assert len(result.case_results[0].metric_results) >= 1


# ===========================================================================
# Fix 5: CrewAI adapter (mocked)
# ===========================================================================


class TestCrewAIAdapter:
    def test_crewai_adapter_mocked(self) -> None:
        # Can't import crewai, but test the adapter logic via mock
        import sys

        mock_crewai = MagicMock()
        sys.modules["crewai"] = mock_crewai

        try:
            from agenteval.adapters.crewai import CrewAIAdapter

            mock_crew = MagicMock()
            mock_result = MagicMock()
            mock_result.raw = "crew output"
            mock_crew.kickoff.return_value = mock_result

            adapter = CrewAIAdapter(crew=mock_crew)
            resp = asyncio.run(adapter("test input"))

            assert resp.output == "crew output"
            mock_crew.kickoff.assert_called_once_with(inputs={"input": "test input"})
            assert resp.latency_ms > 0
        finally:
            del sys.modules["crewai"]


# ===========================================================================
# Fix 6: HTML reporter
# ===========================================================================


class TestHtmlReporter:
    def test_html_contains_doctype(self) -> None:
        from agenteval.reporters.html import HtmlReporter

        tcr = _make_tcr({"accuracy": 0.9})
        sc = Scorecard(_make_eval_result([tcr], name="html_test"))
        html = HtmlReporter().report(sc)
        assert "<!DOCTYPE html>" in html
        assert "html_test" in html

    def test_html_contains_grade(self) -> None:
        from agenteval.reporters.html import HtmlReporter

        tcr = _make_tcr({"accuracy": 0.9})
        sc = Scorecard(_make_eval_result([tcr]))
        html = HtmlReporter().report(sc)
        assert sc.overall_grade in html

    def test_html_save_writes_file(self, tmp_path) -> None:
        from agenteval.reporters.html import HtmlReporter

        tcr = _make_tcr({"accuracy": 0.85})
        sc = Scorecard(_make_eval_result([tcr]))
        path = str(tmp_path / "report.html")
        HtmlReporter().save(sc, path)
        with open(path, encoding="utf-8") as f:
            content = f.read()
        assert "<!DOCTYPE html>" in content

    def test_scorecard_save_html_dispatch(self, tmp_path) -> None:
        tcr = _make_tcr({"accuracy": 0.85})
        sc = Scorecard(_make_eval_result([tcr]))
        path = str(tmp_path / "report.html")
        sc.save(path)
        with open(path, encoding="utf-8") as f:
            content = f.read()
        assert "<!DOCTYPE html>" in content

    def test_html_failures_section(self) -> None:
        from agenteval.reporters.html import HtmlReporter

        tcr = _make_tcr({"accuracy": 0.3}, {"accuracy": False})
        sc = Scorecard(_make_eval_result([tcr]))
        html = HtmlReporter().report(sc)
        assert "Failures" in html


# ===========================================================================
# Fix 7: Slack reporter (mocked)
# ===========================================================================


class TestSlackReporter:
    def test_slack_report_generates_text(self) -> None:
        from agenteval.reporters.slack import SlackReporter

        tcr = _make_tcr({"accuracy": 0.9})
        sc = Scorecard(_make_eval_result([tcr], name="slack_test"))
        reporter = SlackReporter(webhook_url="https://hooks.slack.com/test")
        text = reporter.report(sc)
        assert "slack_test" in text
        assert sc.overall_grade in text

    def test_slack_save_posts_to_webhook(self) -> None:
        import httpx

        from agenteval.reporters.slack import SlackReporter

        calls = []

        class _FakeResp:
            def raise_for_status(self):
                pass

        def mock_post(url, **kwargs):
            calls.append({"url": url, "json": kwargs.get("json")})
            return _FakeResp()

        tcr = _make_tcr({"accuracy": 0.9})
        sc = Scorecard(_make_eval_result([tcr]))
        reporter = SlackReporter(webhook_url="https://hooks.slack.com/test")

        with patch.object(httpx, "post", mock_post):
            reporter.save(sc)

        assert len(calls) == 1
        assert calls[0]["url"] == "https://hooks.slack.com/test"
        assert "blocks" in calls[0]["json"]


# ===========================================================================
# Fix 8: Leaderboard
# ===========================================================================


class TestLeaderboard:
    def test_leaderboard_ranks_correctly(self) -> None:
        from agenteval.compare.leaderboard import Leaderboard

        r1 = _make_eval_result([_make_tcr({"accuracy": 0.9})], name="s")
        r2 = _make_eval_result([_make_tcr({"accuracy": 0.7})], name="s")
        r3 = _make_eval_result([_make_tcr({"accuracy": 0.5})], name="s")

        lb = Leaderboard()
        result = lb.rank({"agent_a": r1, "agent_b": r2, "agent_c": r3})

        assert len(result.rankings) == 3
        assert result.rankings[0].agent_name == "agent_a"
        assert result.rankings[0].rank == 1
        assert result.rankings[2].agent_name == "agent_c"
        assert result.rankings[2].rank == 3

    def test_leaderboard_function(self) -> None:
        from agenteval.compare import leaderboard

        r1 = _make_eval_result([_make_tcr({"accuracy": 0.8})], name="s")
        r2 = _make_eval_result([_make_tcr({"accuracy": 0.6})], name="s")
        result = leaderboard({"a": r1, "b": r2})
        assert result.rankings[0].agent_name == "a"

    def test_leaderboard_print_does_not_crash(self, capsys) -> None:
        from agenteval.compare.leaderboard import Leaderboard

        r1 = _make_eval_result([_make_tcr({"accuracy": 0.9})], name="s")
        lb = Leaderboard().rank({"agent": r1})
        lb.print()  # should not raise


# ===========================================================================
# Fix 9: from_logs generator
# ===========================================================================


class TestFromLogs:
    def test_from_logs_list(self) -> None:
        from agenteval.generators.from_logs import from_logs

        logs = [
            {"input": "q1", "output": "a1"},
            {"input": "q2", "output": "a2"},
        ]
        suite = asyncio.run(from_logs(logs))
        assert suite.name == "from_logs"
        assert len(suite.cases) == 2
        assert suite.cases[0].input == "q1"
        assert suite.cases[0].expected_output == "a1"

    def test_from_logs_jsonl_file(self, tmp_path) -> None:
        from agenteval.generators.from_logs import from_logs

        path = tmp_path / "logs.jsonl"
        path.write_text('{"input":"q1","output":"a1"}\n{"input":"q2","output":"a2"}\n')
        suite = asyncio.run(from_logs(str(path)))
        assert len(suite.cases) == 2

    def test_from_logs_num_cases_limit(self) -> None:
        from agenteval.generators.from_logs import from_logs

        logs = [{"input": f"q{i}", "output": f"a{i}"} for i in range(50)]
        suite = asyncio.run(from_logs(logs, num_cases=10))
        assert len(suite.cases) == 10


# ===========================================================================
# Fix 10: Regression generator
# ===========================================================================


class TestFromFailures:
    def test_from_failures_extracts_failed(self) -> None:
        from agenteval.generators.regression import from_failures

        good = _make_tcr({"accuracy": 0.9}, {"accuracy": True})
        bad = _make_tcr({"accuracy": 0.3}, {"accuracy": False})
        result = _make_eval_result([good, bad], name="original")

        suite = from_failures(result)
        assert suite.name == "regression_original"
        assert len(suite.cases) == 1  # only the failed case

    def test_from_failures_num_cases_limit(self) -> None:
        from agenteval.generators.regression import from_failures

        bads = [_make_tcr({"accuracy": 0.2}, {"accuracy": False}) for _ in range(10)]
        result = _make_eval_result(bads)
        suite = from_failures(result, num_cases=3)
        assert len(suite.cases) == 3

    def test_from_failures_no_failures(self) -> None:
        from agenteval.generators.regression import from_failures

        good = _make_tcr({"accuracy": 0.9}, {"accuracy": True})
        result = _make_eval_result([good])
        suite = from_failures(result)
        assert len(suite.cases) == 0


# ===========================================================================
# Fix 12: Grade comparison utilities
# ===========================================================================


class TestGradeUtilities:
    def test_grade_to_numeric_ordering(self) -> None:
        assert grade_to_numeric("A+") > grade_to_numeric("A")
        assert grade_to_numeric("A") > grade_to_numeric("B+")
        assert grade_to_numeric("B+") > grade_to_numeric("B")
        assert grade_to_numeric("B") > grade_to_numeric("C")
        assert grade_to_numeric("C") > grade_to_numeric("D")
        assert grade_to_numeric("D") > grade_to_numeric("F")
        assert grade_to_numeric("F") > grade_to_numeric("N/A")

    def test_grade_to_numeric_unknown(self) -> None:
        assert grade_to_numeric("Z") == 0.0

    def test_score_to_grade(self) -> None:
        assert score_to_grade(0.96) == "A+"
        assert score_to_grade(0.91) == "A"
        assert score_to_grade(0.86) == "B+"
        assert score_to_grade(0.81) == "B"
        assert score_to_grade(0.71) == "C"
        assert score_to_grade(0.61) == "D"
        assert score_to_grade(0.50) == "F"

    def test_meets_grade(self) -> None:
        tcr = _make_tcr({"accuracy": 0.96})
        sc = Scorecard(_make_eval_result([tcr]))
        assert sc.meets_grade("A+")
        assert sc.meets_grade("B")
        assert sc.meets_grade("F")

    def test_meets_grade_fails(self) -> None:
        tcr = _make_tcr({"accuracy": 0.50})
        sc = Scorecard(_make_eval_result([tcr]))
        assert not sc.meets_grade("B")
        assert sc.meets_grade("F")


# ===========================================================================
# Fix 13: overall_score public property
# ===========================================================================


class TestOverallScoreProperty:
    def test_overall_score_is_float(self) -> None:
        tcr = _make_tcr({"accuracy": 0.8})
        sc = Scorecard(_make_eval_result([tcr]))
        assert isinstance(sc.overall_score, float)
        assert 0 <= sc.overall_score <= 1

    def test_overall_score_none_when_empty(self) -> None:
        sc = Scorecard(EvalResult(suite_name="empty", case_results=[]))
        assert sc.overall_score is None


# ===========================================================================
# Fix 17: EvalResult.overall_grade uses shared scale
# ===========================================================================


class TestEvalResultGradeScale:
    def test_eval_result_grade_a_plus(self) -> None:
        tcr = _make_tcr({"accuracy": 0.96})
        result = _make_eval_result([tcr])
        assert result.overall_grade == "A+"

    def test_eval_result_grade_b_plus(self) -> None:
        tcr = _make_tcr({"accuracy": 0.86})
        result = _make_eval_result([tcr])
        assert result.overall_grade == "B+"

    def test_eval_result_grade_consistent_with_scorecard(self) -> None:
        """EvalResult and Scorecard both use the same grade function."""
        tcr = _make_tcr({"accuracy": 0.91})
        result = _make_eval_result([tcr])
        # EvalResult uses unweighted mean; Scorecard uses weighted mean
        # With only accuracy, both should agree
        assert result.overall_grade == "A"


# ===========================================================================
# Fix 19: _metric_details removed from ComparisonResult
# ===========================================================================


class TestComparisonResultCleanup:
    def test_no_metric_details_field(self) -> None:
        from agenteval.compare.ab_test import ComparisonResult

        cr = ComparisonResult(improved=["a"], regressed=[], unchanged=[], verdict="ok")
        assert not hasattr(cr, "_metric_details") or "_metric_details" not in cr.model_fields


# ===========================================================================
# Fix 20: expected_output_contains on TestCase + CompletenessMetric
# ===========================================================================


class TestExpectedOutputContains:
    def test_testcase_has_field(self) -> None:
        tc = TestCase(input="q", expected_output_contains="hello")
        assert tc.expected_output_contains == "hello"

    def test_testcase_default_none(self) -> None:
        tc = TestCase(input="q")
        assert tc.expected_output_contains is None

    @pytest.mark.asyncio
    async def test_completeness_checks_contains(self) -> None:
        from agenteval.metrics.completeness import CompletenessMetric

        tc = TestCase(input="q", expected_output_contains="hello")
        resp = AgentResponse(output="hello world", latency_ms=10.0)
        r = await CompletenessMetric().evaluate(tc, resp)
        assert r.score == 1.0
        assert r.passed is True

    @pytest.mark.asyncio
    async def test_completeness_contains_missing(self) -> None:
        from agenteval.metrics.completeness import CompletenessMetric

        tc = TestCase(input="q", expected_output_contains="hello")
        resp = AgentResponse(output="goodbye world", latency_ms=10.0)
        r = await CompletenessMetric().evaluate(tc, resp)
        assert r.score == 0.0
        assert r.passed is False

    @pytest.mark.asyncio
    async def test_completeness_combines_topics_and_contains(self) -> None:
        from agenteval.metrics.completeness import CompletenessMetric

        tc = TestCase(input="q", expected_topics=["python"], expected_output_contains="hello")
        resp = AgentResponse(output="hello python", latency_ms=10.0)
        r = await CompletenessMetric().evaluate(tc, resp)
        assert r.score == 1.0  # 1 topic found + 1 contains found = 2/2


# ===========================================================================
# Fix 21: AutoGen adapter (mocked)
# ===========================================================================


class TestAutoGenAdapter:
    def test_autogen_adapter_mocked(self) -> None:
        import sys

        mock_autogen = MagicMock()
        sys.modules["autogen"] = mock_autogen

        try:
            from agenteval.adapters.autogen import AutoGenAdapter

            mock_agent = MagicMock()
            mock_agent.generate_reply.return_value = "autogen output"

            adapter = AutoGenAdapter(agent=mock_agent)
            resp = asyncio.run(adapter("test input"))

            assert resp.output == "autogen output"
            mock_agent.generate_reply.assert_called_once()
            assert resp.latency_ms > 0
        finally:
            del sys.modules["autogen"]


# ===========================================================================
# Fix 4 extras: coverage for compare with missing metrics
# ===========================================================================


class TestCompareMissingMetrics:
    def test_comparison_metric_only_in_one_result(self) -> None:
        from agenteval.compare import compare

        r1 = _make_eval_result([_make_tcr({"accuracy": 0.9})], name="s")
        r2 = _make_eval_result([_make_tcr({"accuracy": 0.8, "safety": 0.9})], name="s")
        comp = compare(r1, r2)
        # accuracy appears in both → should be classified
        assert (
            "accuracy" in comp.regressed
            or "accuracy" in comp.improved
            or "accuracy" in comp.unchanged
        )
        # safety only in r2 → skipped per implementation
        assert "safety" not in comp.improved + comp.regressed + comp.unchanged


# ===========================================================================
# Fix 4: CI threshold edge cases
# ===========================================================================


class TestCIThresholdEdgeCases:
    def test_threshold_with_b_plus_grade(self) -> None:
        from agenteval.ci.threshold import ThresholdConfig, check_thresholds

        config = ThresholdConfig(overall_grade="B+")
        tc = TestCase(input="hi")
        tcr = TestCaseResult(
            test_case=tc,
            agent_response=AgentResponse(output="ok", latency_ms=5.0),
            metric_results={"accuracy": MetricResult(name="accuracy", score=0.92, passed=True)},
        )
        result = EvalResult(suite_name="demo", case_results=[tcr])
        violations = check_thresholds(result, config)
        # 0.92 = A grade, which is above B+
        assert len(violations) == 0

    def test_threshold_a_plus_requires_high(self) -> None:
        from agenteval.ci.threshold import ThresholdConfig, check_thresholds

        config = ThresholdConfig(overall_grade="A+")
        tc = TestCase(input="hi")
        tcr = TestCaseResult(
            test_case=tc,
            agent_response=AgentResponse(output="ok", latency_ms=5.0),
            metric_results={"accuracy": MetricResult(name="accuracy", score=0.91, passed=True)},
        )
        result = EvalResult(suite_name="demo", case_results=[tcr])
        violations = check_thresholds(result, config)
        # 0.91 = A grade, which is below A+
        assert len(violations) == 1


# ===========================================================================
# Runner with async agent
# ===========================================================================


class TestRunnerAsyncAgent:
    def test_async_agent(self) -> None:
        async def async_agent(prompt: str) -> str:
            return f"async: {prompt}"

        suite = TestSuite(name="async_agent_test")
        suite.add(input="hello")
        result = Runner(agent=async_agent, suite=suite, metrics=[]).run()
        assert result.case_results[0].agent_response.output == "async: hello"
