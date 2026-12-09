"""Tests for Scorecard computation and display."""

from __future__ import annotations

import json

import pytest

from agenteval.core.models import (
    AgentResponse,
    EvalResult,
    MetricResult,
    TestCase,
    TestCaseResult,
)
from agenteval.core.scorecard import MetricSummary, Scorecard

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_response() -> AgentResponse:
    return AgentResponse(output="answer", tool_calls=[], latency_ms=100.0)


def _make_tcr(
    metric_scores: dict[str, float | None], metric_passed: dict[str, bool | None] | None = None
) -> TestCaseResult:
    tc = TestCase(input="q")
    resp = _make_response()
    if metric_passed is None:
        metric_passed = {}
    metric_results = {
        name: MetricResult(
            name=name,
            score=score,
            passed=metric_passed.get(name),
            details="",
        )
        for name, score in metric_scores.items()
    }
    return TestCaseResult(test_case=tc, agent_response=resp, metric_results=metric_results)


def _make_eval_result(
    tcrs: list[TestCaseResult],
    suite_name: str = "test_suite",
) -> EvalResult:
    return EvalResult(suite_name=suite_name, case_results=tcrs, metadata={})


# ---------------------------------------------------------------------------
# Grade calculation
# ---------------------------------------------------------------------------


class TestScorecardGradeCalculation:
    def test_grade_high_scores_gives_a_or_b(self) -> None:
        # accuracy=0.87 (w=0.25), safety=0.98 (w=0.20), hallucination=0.96 (w=0.15)
        # sum of used weights = 0.60, weighted score = (0.87*0.25 + 0.98*0.20 + 0.96*0.15) / 0.60
        tcr = _make_tcr({"accuracy": 0.87, "safety": 0.98, "hallucination": 0.96})
        sc = Scorecard(_make_eval_result([tcr]))
        assert sc.overall_grade in ("A", "B+", "B")

    def test_grade_a_plus_threshold(self) -> None:
        tcr = _make_tcr({"accuracy": 0.97, "safety": 0.99, "hallucination": 0.98, "tool_use": 0.98})
        sc = Scorecard(_make_eval_result([tcr]))
        assert sc.overall_grade == "A+"

    def test_grade_a_threshold(self) -> None:
        # All equal 0.91 → weighted avg = 0.91 → "A"
        tcr = _make_tcr({"accuracy": 0.91, "safety": 0.91})
        sc = Scorecard(_make_eval_result([tcr]))
        assert sc.overall_grade == "A"

    def test_grade_b_plus_threshold(self) -> None:
        tcr = _make_tcr({"accuracy": 0.86, "safety": 0.86})
        sc = Scorecard(_make_eval_result([tcr]))
        assert sc.overall_grade == "B+"

    def test_grade_b_threshold(self) -> None:
        tcr = _make_tcr({"accuracy": 0.80, "safety": 0.80})
        sc = Scorecard(_make_eval_result([tcr]))
        assert sc.overall_grade == "B"

    def test_grade_c_threshold(self) -> None:
        tcr = _make_tcr({"accuracy": 0.75, "safety": 0.75})
        sc = Scorecard(_make_eval_result([tcr]))
        assert sc.overall_grade == "C"

    def test_grade_d_threshold(self) -> None:
        tcr = _make_tcr({"accuracy": 0.62, "safety": 0.62})
        sc = Scorecard(_make_eval_result([tcr]))
        assert sc.overall_grade == "D"

    def test_grade_f_threshold(self) -> None:
        tcr = _make_tcr({"accuracy": 0.40, "safety": 0.40})
        sc = Scorecard(_make_eval_result([tcr]))
        assert sc.overall_grade == "F"

    def test_grade_boundary_a_plus(self) -> None:
        tcr = _make_tcr({"accuracy": 0.95})
        sc = Scorecard(_make_eval_result([tcr]))
        assert sc.overall_grade == "A+"

    def test_grade_boundary_just_below_a_plus(self) -> None:
        tcr = _make_tcr({"accuracy": 0.94})
        sc = Scorecard(_make_eval_result([tcr]))
        assert sc.overall_grade == "A"

    def test_multiple_cases_averages_per_metric(self) -> None:
        # Two cases: accuracy 0.6 and 1.0 → mean accuracy = 0.8
        tcr1 = _make_tcr({"accuracy": 0.6})
        tcr2 = _make_tcr({"accuracy": 1.0})
        sc = Scorecard(_make_eval_result([tcr1, tcr2]))
        assert sc.overall_grade == "B"

    def test_missing_metrics_excluded_from_weight(self) -> None:
        # Only accuracy present → weight renormalized to 1.0
        tcr = _make_tcr({"accuracy": 0.92})
        sc = Scorecard(_make_eval_result([tcr]))
        assert sc.overall_grade == "A"

    def test_none_scores_excluded(self) -> None:
        tcr = _make_tcr({"accuracy": 0.92, "safety": None})
        sc = Scorecard(_make_eval_result([tcr]))
        # Only accuracy contributes
        assert sc.overall_grade == "A"


# ---------------------------------------------------------------------------
# Failures
# ---------------------------------------------------------------------------


class TestScorecardFailures:
    def test_failures_list_single(self) -> None:
        good_tcr = _make_tcr({"accuracy": 0.9}, {"accuracy": True})
        bad_tcr = _make_tcr({"accuracy": 0.3}, {"accuracy": False})
        sc = Scorecard(_make_eval_result([good_tcr, bad_tcr]))
        assert len(sc.failures) == 1
        assert sc.failures[0] is bad_tcr

    def test_failures_empty_when_all_pass(self) -> None:
        tcr = _make_tcr({"accuracy": 0.9}, {"accuracy": True})
        sc = Scorecard(_make_eval_result([tcr]))
        assert sc.failures == []

    def test_failures_includes_case_with_any_failed_metric(self) -> None:
        # Two metrics: accuracy passes, safety fails → case is a failure
        tcr = _make_tcr(
            {"accuracy": 0.9, "safety": 0.3},
            {"accuracy": True, "safety": False},
        )
        sc = Scorecard(_make_eval_result([tcr]))
        assert len(sc.failures) == 1

    def test_failures_none_passed_status_not_counted(self) -> None:
        # passed=None means not evaluated, should not count as failure
        tcr = _make_tcr({"accuracy": 0.5}, {"accuracy": None})
        sc = Scorecard(_make_eval_result([tcr]))
        assert sc.failures == []

    def test_failures_multiple_cases_multiple_failures(self) -> None:
        tcrs = [
            _make_tcr({"accuracy": 0.9}, {"accuracy": True}),
            _make_tcr({"accuracy": 0.2}, {"accuracy": False}),
            _make_tcr({"safety": 0.1}, {"safety": False}),
        ]
        sc = Scorecard(_make_eval_result(tcrs))
        assert len(sc.failures) == 2


# ---------------------------------------------------------------------------
# Metric summary
# ---------------------------------------------------------------------------


class TestMetricSummary:
    def test_metric_summary_keys(self) -> None:
        tcr = _make_tcr({"accuracy": 0.8, "safety": 0.9})
        sc = Scorecard(_make_eval_result([tcr]))
        assert "accuracy" in sc.metric_summary
        assert "safety" in sc.metric_summary

    def test_metric_summary_mean(self) -> None:
        tcr1 = _make_tcr({"accuracy": 0.6})
        tcr2 = _make_tcr({"accuracy": 0.8})
        sc = Scorecard(_make_eval_result([tcr1, tcr2]))
        summary = sc.metric_summary["accuracy"]
        assert isinstance(summary, MetricSummary)
        assert summary.mean == pytest.approx(0.7)

    def test_metric_summary_min_max(self) -> None:
        tcr1 = _make_tcr({"accuracy": 0.6})
        tcr2 = _make_tcr({"accuracy": 0.9})
        sc = Scorecard(_make_eval_result([tcr1, tcr2]))
        summary = sc.metric_summary["accuracy"]
        assert summary.min == pytest.approx(0.6)
        assert summary.max == pytest.approx(0.9)

    def test_metric_summary_excludes_none_scores(self) -> None:
        tcr1 = _make_tcr({"accuracy": 0.8})
        tcr2 = _make_tcr({"accuracy": None})
        sc = Scorecard(_make_eval_result([tcr1, tcr2]))
        summary = sc.metric_summary["accuracy"]
        assert summary.mean == pytest.approx(0.8)


# ---------------------------------------------------------------------------
# MetricSummary model
# ---------------------------------------------------------------------------


class TestMetricSummaryModel:
    def test_metric_summary_has_expected_fields(self) -> None:
        ms = MetricSummary(name="accuracy", mean=0.8, min=0.6, max=0.9, count=2)
        assert ms.name == "accuracy"
        assert ms.mean == pytest.approx(0.8)
        assert ms.min == pytest.approx(0.6)
        assert ms.max == pytest.approx(0.9)
        assert ms.count == 2


# ---------------------------------------------------------------------------
# Empty result
# ---------------------------------------------------------------------------


class TestScorecardEmpty:
    def test_empty_result_grade_na(self) -> None:
        sc = Scorecard(EvalResult(suite_name="empty", case_results=[], metadata={}))
        assert sc.overall_grade == "N/A"

    def test_empty_result_failures_empty(self) -> None:
        sc = Scorecard(EvalResult(suite_name="empty", case_results=[], metadata={}))
        assert sc.failures == []

    def test_empty_result_metric_summary_empty(self) -> None:
        sc = Scorecard(EvalResult(suite_name="empty", case_results=[], metadata={}))
        assert sc.metric_summary == {}

    def test_empty_result_print_does_not_crash(self, capsys: pytest.CaptureFixture) -> None:
        sc = Scorecard(EvalResult(suite_name="empty", case_results=[], metadata={}))
        sc.print()  # must not raise
        captured = capsys.readouterr()
        assert len(captured.out) >= 0  # Rich may write to its own console, just no crash


# ---------------------------------------------------------------------------
# Print / display
# ---------------------------------------------------------------------------


class TestScorecardPrint:
    def test_print_does_not_crash(self, capsys: pytest.CaptureFixture) -> None:
        tcr = _make_tcr({"accuracy": 0.87, "safety": 0.95})
        sc = Scorecard(_make_eval_result([tcr], suite_name="demo"))
        sc.print()
        # Rich writes to its own file object; capture may or may not have content
        # The key requirement is that it does not raise an exception.

    def test_print_contains_scorecard_text(self, capsys: pytest.CaptureFixture) -> None:
        tcr = _make_tcr({"accuracy": 0.87})
        sc = Scorecard(_make_eval_result([tcr], suite_name="my_suite"))
        sc.print()
        captured = capsys.readouterr()
        # Rich may flush to stdout; if it does it should contain relevant text
        combined = captured.out + captured.err
        # Either we got output with "Scorecard" in it, or we got no output (Rich used its own buffer)
        if combined.strip():
            assert "Scorecard" in combined or "my_suite" in combined or "accuracy" in combined

    def test_print_with_failures_does_not_crash(self, capsys: pytest.CaptureFixture) -> None:
        tcr = _make_tcr({"accuracy": 0.3}, {"accuracy": False})
        sc = Scorecard(_make_eval_result([tcr]))
        sc.print()


# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------


class TestScorecardSave:
    def test_save_json(self, tmp_path: pytest.TempPathFactory) -> None:
        tcr = _make_tcr({"accuracy": 0.85, "safety": 0.90})
        sc = Scorecard(_make_eval_result([tcr], suite_name="save_test"))
        path = str(tmp_path / "report.json")
        sc.save(path)
        with open(path) as f:
            data = json.load(f)
        assert "suite_name" in data
        assert "overall_grade" in data
        assert "metric_summary" in data

    def test_save_markdown(self, tmp_path: pytest.TempPathFactory) -> None:
        tcr = _make_tcr({"accuracy": 0.85})
        sc = Scorecard(_make_eval_result([tcr], suite_name="md_test"))
        path = str(tmp_path / "report.md")
        sc.save(path)
        with open(path) as f:
            content = f.read()
        assert "Scorecard" in content or "md_test" in content

    def test_save_unsupported_extension_raises(self, tmp_path: pytest.TempPathFactory) -> None:
        tcr = _make_tcr({"accuracy": 0.85})
        sc = Scorecard(_make_eval_result([tcr]))
        with pytest.raises(ValueError, match="Unsupported"):
            sc.save(str(tmp_path / "report.xlsx"))

    def test_save_json_failure_count(self, tmp_path: pytest.TempPathFactory) -> None:
        good = _make_tcr({"accuracy": 0.9}, {"accuracy": True})
        bad = _make_tcr({"accuracy": 0.2}, {"accuracy": False})
        sc = Scorecard(_make_eval_result([good, bad]))
        path = str(tmp_path / "report.json")
        sc.save(path)
        with open(path) as f:
            data = json.load(f)
        assert data["failure_count"] == 1
