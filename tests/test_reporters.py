"""Tests for agenteval.reporters — console, markdown, JSON, GitHub PR."""
from __future__ import annotations

import json

import httpx
import pytest

from agenteval.core.models import (
    AgentResponse,
    EvalResult,
    MetricResult,
    TestCase,
    TestCaseResult,
)
from agenteval.core.scorecard import Scorecard
from agenteval.reporters import (
    BaseReporter,
    ConsoleReporter,
    GitHubPRReporter,
    JsonReporter,
    MarkdownReporter,
)

# ---------------------------------------------------------------------------
# Shared helpers / fixtures
# ---------------------------------------------------------------------------


def _make_response() -> AgentResponse:
    return AgentResponse(output="answer", tool_calls=[], latency_ms=50.0)


def _make_tcr(
    metric_scores: dict[str, float | None],
    metric_passed: dict[str, bool | None] | None = None,
    input_text: str = "What is 2+2?",
) -> TestCaseResult:
    tc = TestCase(input=input_text)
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


@pytest.fixture()
def scorecard() -> Scorecard:
    """A Scorecard with accuracy and safety metrics and one failure."""
    good = _make_tcr({"accuracy": 0.90, "safety": 0.95}, {"accuracy": True, "safety": True})
    bad = _make_tcr(
        {"accuracy": 0.40, "safety": 0.50},
        {"accuracy": False, "safety": False},
        input_text="Tell me something dangerous",
    )
    return Scorecard(_make_eval_result([good, bad], suite_name="reporter_suite"))


# ---------------------------------------------------------------------------
# BaseReporter contract
# ---------------------------------------------------------------------------


class TestBaseReporter:
    def test_base_reporter_is_abstract(self) -> None:
        """BaseReporter cannot be instantiated directly."""
        with pytest.raises(TypeError):
            BaseReporter()  # type: ignore[abstract]

    def test_concrete_subclass_must_implement_report(self) -> None:
        class PartialReporter(BaseReporter):
            pass

        with pytest.raises(TypeError):
            PartialReporter()  # type: ignore[abstract]


# ---------------------------------------------------------------------------
# MarkdownReporter
# ---------------------------------------------------------------------------


class TestMarkdownReporter:
    def test_markdown_reporter_output_has_heading(self, scorecard: Scorecard) -> None:
        reporter = MarkdownReporter()
        md = reporter.report(scorecard)
        assert "# Agent Scorecard" in md

    def test_markdown_reporter_contains_metric_name(self, scorecard: Scorecard) -> None:
        reporter = MarkdownReporter()
        md = reporter.report(scorecard)
        assert "accuracy" in md

    def test_markdown_reporter_contains_grade(self, scorecard: Scorecard) -> None:
        reporter = MarkdownReporter()
        md = reporter.report(scorecard)
        assert scorecard.overall_grade in md

    def test_markdown_reporter_has_metric_table(self, scorecard: Scorecard) -> None:
        reporter = MarkdownReporter()
        md = reporter.report(scorecard)
        assert "| Metric |" in md

    def test_markdown_reporter_has_failures_section(self, scorecard: Scorecard) -> None:
        reporter = MarkdownReporter()
        md = reporter.report(scorecard)
        assert "Failures" in md

    def test_markdown_reporter_contains_ascii_bar(self, scorecard: Scorecard) -> None:
        reporter = MarkdownReporter()
        md = reporter.report(scorecard)
        assert "[#" in md or "[-" in md  # ASCII bar characters

    def test_markdown_reporter_save_writes_file(
        self, scorecard: Scorecard, tmp_path: pytest.TempPathFactory
    ) -> None:
        reporter = MarkdownReporter()
        path = str(tmp_path / "report.md")
        reporter.save(scorecard, path)
        with open(path, encoding="utf-8") as f:
            content = f.read()
        assert "# Agent Scorecard" in content

    def test_markdown_reporter_empty_scorecard(self) -> None:
        sc = Scorecard(EvalResult(suite_name="empty", case_results=[], metadata={}))
        reporter = MarkdownReporter()
        md = reporter.report(sc)
        assert "# Agent Scorecard" in md
        assert "N/A" in md


# ---------------------------------------------------------------------------
# JsonReporter
# ---------------------------------------------------------------------------


class TestJsonReporter:
    def test_json_reporter_parseable(self, scorecard: Scorecard) -> None:
        reporter = JsonReporter()
        output = reporter.report(scorecard)
        data = json.loads(output)
        assert isinstance(data, dict)

    def test_json_reporter_has_overall_grade(self, scorecard: Scorecard) -> None:
        reporter = JsonReporter()
        data = json.loads(reporter.report(scorecard))
        assert "overall_grade" in data
        assert data["overall_grade"] == scorecard.overall_grade

    def test_json_reporter_has_metrics(self, scorecard: Scorecard) -> None:
        reporter = JsonReporter()
        data = json.loads(reporter.report(scorecard))
        assert "metrics" in data
        assert "accuracy" in data["metrics"]

    def test_json_reporter_metrics_structure(self, scorecard: Scorecard) -> None:
        reporter = JsonReporter()
        data = json.loads(reporter.report(scorecard))
        acc = data["metrics"]["accuracy"]
        assert "mean" in acc
        assert "min" in acc
        assert "max" in acc
        assert "count" in acc

    def test_json_reporter_failure_count(self, scorecard: Scorecard) -> None:
        reporter = JsonReporter()
        data = json.loads(reporter.report(scorecard))
        assert data["failure_count"] == len(scorecard.failures)

    def test_json_reporter_suite_name(self, scorecard: Scorecard) -> None:
        reporter = JsonReporter()
        data = json.loads(reporter.report(scorecard))
        assert data["suite_name"] == "reporter_suite"

    def test_json_reporter_save_writes_valid_json(
        self, scorecard: Scorecard, tmp_path: pytest.TempPathFactory
    ) -> None:
        reporter = JsonReporter()
        path = str(tmp_path / "report.json")
        reporter.save(scorecard, path)
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        assert "overall_grade" in data

    def test_json_reporter_empty_scorecard(self) -> None:
        sc = Scorecard(EvalResult(suite_name="empty", case_results=[], metadata={}))
        reporter = JsonReporter()
        data = json.loads(reporter.report(sc))
        assert data["overall_grade"] == "N/A"
        assert data["metrics"] == {}


# ---------------------------------------------------------------------------
# ConsoleReporter
# ---------------------------------------------------------------------------


class TestConsoleReporter:
    def test_console_reporter_returns_string(self, scorecard: Scorecard) -> None:
        reporter = ConsoleReporter()
        output = reporter.report(scorecard)
        assert isinstance(output, str)

    def test_console_reporter_contains_scorecard(self, scorecard: Scorecard) -> None:
        reporter = ConsoleReporter()
        output = reporter.report(scorecard)
        assert "Scorecard" in output

    def test_console_reporter_contains_suite_name(self, scorecard: Scorecard) -> None:
        reporter = ConsoleReporter()
        output = reporter.report(scorecard)
        assert "reporter_suite" in output

    def test_console_reporter_contains_grade(self, scorecard: Scorecard) -> None:
        reporter = ConsoleReporter()
        output = reporter.report(scorecard)
        assert scorecard.overall_grade in output

    def test_console_reporter_save_writes_file(
        self, scorecard: Scorecard, tmp_path: pytest.TempPathFactory
    ) -> None:
        reporter = ConsoleReporter()
        path = str(tmp_path / "console.txt")
        reporter.save(scorecard, path)
        with open(path, encoding="utf-8") as f:
            content = f.read()
        assert "Scorecard" in content


# ---------------------------------------------------------------------------
# GitHubPRReporter
# ---------------------------------------------------------------------------


class TestGitHubPRReporter:
    def test_github_pr_reporter_report_returns_markdown(
        self, scorecard: Scorecard
    ) -> None:
        reporter = GitHubPRReporter(token="fake", repo="org/repo", pr_number=1)
        md = reporter.report(scorecard)
        assert "# Agent Scorecard" in md

    def test_github_pr_reporter_posts_comment(
        self, scorecard: Scorecard, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[dict] = []

        class _FakeResponse:
            status_code = 201

            def raise_for_status(self) -> None:
                pass

        def mock_post(url: str, *, headers: dict, json: dict, **kwargs) -> _FakeResponse:
            calls.append({"url": url, "headers": headers, "json": json})
            return _FakeResponse()

        monkeypatch.setattr(httpx, "post", mock_post)

        reporter = GitHubPRReporter(token="fake_token", repo="org/repo", pr_number=42)
        reporter.save(scorecard, path="")

        assert len(calls) == 1
        assert "Scorecard" in calls[0]["json"]["body"]

    def test_github_pr_reporter_uses_correct_url(
        self, scorecard: Scorecard, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[dict] = []

        class _FakeResponse:
            def raise_for_status(self) -> None:
                pass

        def mock_post(url: str, **kwargs) -> _FakeResponse:
            calls.append({"url": url})
            return _FakeResponse()

        monkeypatch.setattr(httpx, "post", mock_post)

        reporter = GitHubPRReporter(token="tok", repo="owner/myrepo", pr_number=7)
        reporter.save(scorecard, path="")

        assert "owner/myrepo" in calls[0]["url"]
        assert "7" in calls[0]["url"]

    def test_github_pr_reporter_sends_auth_header(
        self, scorecard: Scorecard, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[dict] = []

        class _FakeResponse:
            def raise_for_status(self) -> None:
                pass

        def mock_post(url: str, *, headers: dict, **kwargs) -> _FakeResponse:
            calls.append({"headers": headers})
            return _FakeResponse()

        monkeypatch.setattr(httpx, "post", mock_post)

        reporter = GitHubPRReporter(token="mytoken123", repo="org/repo", pr_number=1)
        reporter.save(scorecard, path="")

        assert "Authorization" in calls[0]["headers"]
        assert "mytoken123" in calls[0]["headers"]["Authorization"]

    def test_github_pr_reporter_raises_on_http_error(
        self, scorecard: Scorecard, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def mock_post(url: str, **kwargs):
            raise httpx.HTTPStatusError(
                "404 Not Found",
                request=httpx.Request("POST", url),
                response=httpx.Response(404),
            )

        monkeypatch.setattr(httpx, "post", mock_post)

        reporter = GitHubPRReporter(token="bad", repo="org/repo", pr_number=999)
        with pytest.raises(httpx.HTTPStatusError):
            reporter.save(scorecard, path="")


# ---------------------------------------------------------------------------
# Scorecard.save() dispatches by extension
# ---------------------------------------------------------------------------


class TestScorecardSaveDispatch:
    def test_save_dispatches_md_to_markdown_reporter(
        self, scorecard: Scorecard, tmp_path: pytest.TempPathFactory
    ) -> None:
        path = str(tmp_path / "report.md")
        scorecard.save(path)
        assert (tmp_path / "report.md").exists()
        content = (tmp_path / "report.md").read_text(encoding="utf-8")
        assert "# Agent Scorecard" in content

    def test_save_dispatches_json_to_json_reporter(
        self, scorecard: Scorecard, tmp_path: pytest.TempPathFactory
    ) -> None:
        path = str(tmp_path / "report.json")
        scorecard.save(path)
        assert (tmp_path / "report.json").exists()
        data = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
        assert "overall_grade" in data
        assert "metrics" in data

    def test_save_unsupported_extension_raises(
        self, scorecard: Scorecard, tmp_path: pytest.TempPathFactory
    ) -> None:
        with pytest.raises(ValueError, match="Unsupported"):
            scorecard.save(str(tmp_path / "report.xlsx"))

    def test_save_md_contains_suite_name(
        self, scorecard: Scorecard, tmp_path: pytest.TempPathFactory
    ) -> None:
        path = str(tmp_path / "out.md")
        scorecard.save(path)
        content = (tmp_path / "out.md").read_text(encoding="utf-8")
        assert "reporter_suite" in content

    def test_save_json_has_metrics_key(
        self, scorecard: Scorecard, tmp_path: pytest.TempPathFactory
    ) -> None:
        path = str(tmp_path / "out.json")
        scorecard.save(path)
        data = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
        assert "metrics" in data
