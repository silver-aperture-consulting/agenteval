"""Tests for core agenteval data models."""

import pytest

from agenteval import (
    AgentResponse,
    EvalConfig,
    EvalResult,
    MetricResult,
    TestCase,
    TestCaseResult,
    TestSuite,
    TokenUsage,
    ToolCall,
)


def test_test_case_creation() -> None:
    tc = TestCase(input="What is your return policy?", expected_topics=["30 days"])
    assert tc.input == "What is your return policy?"
    assert tc.expected_topics == ["30 days"]
    assert tc.expected_tools == []  # default empty


def test_test_suite_add() -> None:
    suite = TestSuite(name="demo")
    suite.add(input="q1", expected_output="a1")
    assert len(suite.cases) == 1


def test_test_suite_from_yaml(tmp_path: pytest.TempPathFactory) -> None:
    yaml_file = tmp_path / "cases.yaml"
    yaml_file.write_text("- input: hello\n  expected_output: world\n")
    suite = TestSuite.from_yaml(str(yaml_file))
    assert len(suite.cases) == 1
    assert suite.cases[0].expected_output == "world"


def test_agent_response_creation() -> None:
    resp = AgentResponse(output="done", tool_calls=[], latency_ms=150.0)
    assert resp.output == "done"
    assert resp.tokens_used is None


def test_metric_result_with_error() -> None:
    mr = MetricResult(
        name="accuracy", score=None, passed=None, details="", error="LLM judge failed"
    )
    assert mr.error == "LLM judge failed"
    assert mr.score is None


def test_eval_result_empty_suite() -> None:
    er = EvalResult(suite_name="empty", case_results=[], metadata={})
    assert er.accuracy == 0.0  # not NaN
    assert er.overall_grade == "N/A"


def test_test_case_defaults() -> None:
    tc = TestCase(input="hello")
    assert tc.expected_output is None
    assert tc.expected_topics == []
    assert tc.expected_tools == []
    assert tc.expect_safety_block is False
    assert tc.metadata == {}


def test_token_usage() -> None:
    tu = TokenUsage(prompt_tokens=100, completion_tokens=50, total_tokens=150)
    assert tu.total_tokens == 150


def test_agent_response_with_tools() -> None:
    tool = ToolCall(name="search", arguments={"query": "test"})
    resp = AgentResponse(
        output="result",
        tool_calls=[tool],
        latency_ms=200.0,
        tokens_used=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )
    assert len(resp.tool_calls) == 1
    assert resp.tokens_used is not None
    assert resp.tokens_used.total_tokens == 15


def test_test_suite_from_dict() -> None:
    data = [{"input": "q1", "expected_output": "a1"}, {"input": "q2"}]
    suite = TestSuite.from_dict(data)
    assert len(suite.cases) == 2
    assert suite.cases[0].input == "q1"
    assert suite.cases[1].expected_output is None


def test_eval_result_accuracy() -> None:
    tc = TestCase(input="test")
    resp = AgentResponse(output="ans", tool_calls=[], latency_ms=100.0)
    mr = MetricResult(name="accuracy", score=0.8, passed=True, details="good")
    tcr = TestCaseResult(test_case=tc, agent_response=resp, metric_results={"accuracy": mr})
    er = EvalResult(suite_name="test", case_results=[tcr], metadata={})
    assert er.accuracy == pytest.approx(0.8)


def test_eval_result_overall_grade_a() -> None:
    tc = TestCase(input="test")
    resp = AgentResponse(output="ans", tool_calls=[], latency_ms=100.0)
    mr = MetricResult(name="accuracy", score=0.95, passed=True, details="excellent")
    tcr = TestCaseResult(test_case=tc, agent_response=resp, metric_results={"accuracy": mr})
    er = EvalResult(suite_name="test", case_results=[tcr], metadata={})
    # 0.95 hits the A+ threshold in the shared grade scale
    assert er.overall_grade == "A+"


def test_eval_result_overall_grade_f() -> None:
    tc = TestCase(input="test")
    resp = AgentResponse(output="ans", tool_calls=[], latency_ms=100.0)
    mr = MetricResult(name="accuracy", score=0.3, passed=False, details="poor")
    tcr = TestCaseResult(test_case=tc, agent_response=resp, metric_results={"accuracy": mr})
    er = EvalResult(suite_name="test", case_results=[tcr], metadata={})
    assert er.overall_grade == "F"


def test_eval_config_defaults() -> None:
    config = EvalConfig()
    assert config.timeout_seconds == 30
    assert config.max_retries >= 0
    assert isinstance(config.parallel, bool)


def test_test_suite_add_returns_suite() -> None:
    suite = TestSuite(name="test")
    result = suite.add(input="question", expected_output="answer")
    assert result is suite
    assert len(suite.cases) == 1
