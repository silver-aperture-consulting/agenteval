"""Tests for Enhancement 2: Tool Use Execution Trace Analysis — 35 tests."""

from __future__ import annotations

import pytest
from pydantic import ValidationError as PydanticFrozenError

from agenteval.core.models import AgentResponse, TestCase, ToolCall
from agenteval.tools.metrics import ToolEfficiencyMetric, ToolSequenceMetric
from agenteval.tools.models import ExpectedSequence, ToolCallTrace, ToolTrace
from agenteval.tools.params import ParameterValidator
from agenteval.tools.sequence import SequenceAnalyzer

# ===========================================================================
# ToolCallTrace model tests (4)
# ===========================================================================


class TestToolCallTrace:
    def test_creation_basic(self) -> None:
        tc = ToolCallTrace(name="search", arguments={"q": "test"})
        assert tc.name == "search"
        assert tc.arguments == {"q": "test"}

    def test_creation_with_all_fields(self) -> None:
        tc = ToolCallTrace(
            name="search",
            arguments={"q": "test"},
            result="found",
            duration_ms=100.0,
            error=None,
            timestamp=1234.0,
        )
        assert tc.duration_ms == 100.0
        assert tc.result == "found"

    def test_frozen(self) -> None:
        tc = ToolCallTrace(name="search")
        with pytest.raises(PydanticFrozenError):
            tc.name = "other"  # type: ignore[misc]

    def test_error_field(self) -> None:
        tc = ToolCallTrace(name="search", error="timeout")
        assert tc.error == "timeout"


# ===========================================================================
# ToolTrace model tests (4)
# ===========================================================================


class TestToolTrace:
    def test_unique_tools(self) -> None:
        trace = ToolTrace(
            calls=[
                ToolCallTrace(name="a"),
                ToolCallTrace(name="b"),
                ToolCallTrace(name="a"),
            ]
        )
        assert trace.unique_tools == {"a", "b"}

    def test_error_count(self) -> None:
        trace = ToolTrace(
            calls=[
                ToolCallTrace(name="a", error="fail"),
                ToolCallTrace(name="b"),
                ToolCallTrace(name="c", error="timeout"),
            ]
        )
        assert trace.error_count == 2

    def test_total_duration_ms(self) -> None:
        trace = ToolTrace(
            calls=[
                ToolCallTrace(name="a", duration_ms=100.0),
                ToolCallTrace(name="b", duration_ms=200.0),
                ToolCallTrace(name="c"),
            ]
        )
        assert trace.total_duration_ms == pytest.approx(300.0)

    def test_empty_trace(self) -> None:
        trace = ToolTrace()
        assert trace.unique_tools == set()
        assert trace.error_count == 0
        assert trace.total_duration_ms == pytest.approx(0.0)


# ===========================================================================
# ExpectedSequence model tests (3)
# ===========================================================================


class TestExpectedSequence:
    def test_defaults(self) -> None:
        es = ExpectedSequence()
        assert es.required_calls == []
        assert es.forbidden_calls == []
        assert es.order_matters is True

    def test_all_fields(self) -> None:
        es = ExpectedSequence(
            required_calls=["a", "b"],
            forbidden_calls=["c"],
            order_matters=False,
            max_calls=5,
        )
        assert es.max_calls == 5

    def test_frozen(self) -> None:
        es = ExpectedSequence()
        with pytest.raises(PydanticFrozenError):
            es.order_matters = False  # type: ignore[misc]


# ===========================================================================
# SequenceAnalyzer tests (10)
# ===========================================================================


class TestSequenceAnalyzer:
    @pytest.fixture
    def analyzer(self) -> SequenceAnalyzer:
        return SequenceAnalyzer()

    def test_correct_order(self, analyzer: SequenceAnalyzer) -> None:
        trace = ToolTrace(
            calls=[
                ToolCallTrace(name="search"),
                ToolCallTrace(name="compute"),
                ToolCallTrace(name="respond"),
            ]
        )
        expected = ExpectedSequence(required_calls=["search", "compute", "respond"])
        result = analyzer.analyze(trace, expected)
        assert result.correct_tools_called is True
        assert result.correct_order is True
        assert result.missing_calls == []

    def test_wrong_order(self, analyzer: SequenceAnalyzer) -> None:
        trace = ToolTrace(
            calls=[
                ToolCallTrace(name="compute"),
                ToolCallTrace(name="search"),
            ]
        )
        expected = ExpectedSequence(required_calls=["search", "compute"], order_matters=True)
        result = analyzer.analyze(trace, expected)
        assert result.correct_order is False

    def test_order_does_not_matter(self, analyzer: SequenceAnalyzer) -> None:
        trace = ToolTrace(
            calls=[
                ToolCallTrace(name="compute"),
                ToolCallTrace(name="search"),
            ]
        )
        expected = ExpectedSequence(required_calls=["search", "compute"], order_matters=False)
        result = analyzer.analyze(trace, expected)
        assert result.correct_tools_called is True
        assert result.correct_order is True  # order not checked

    def test_missing_calls(self, analyzer: SequenceAnalyzer) -> None:
        trace = ToolTrace(calls=[ToolCallTrace(name="search")])
        expected = ExpectedSequence(required_calls=["search", "compute"])
        result = analyzer.analyze(trace, expected)
        assert result.correct_tools_called is False
        assert result.missing_calls == ["compute"]

    def test_extra_calls(self, analyzer: SequenceAnalyzer) -> None:
        trace = ToolTrace(
            calls=[
                ToolCallTrace(name="search"),
                ToolCallTrace(name="log"),
                ToolCallTrace(name="compute"),
            ]
        )
        expected = ExpectedSequence(required_calls=["search", "compute"])
        result = analyzer.analyze(trace, expected)
        assert result.extra_calls == ["log"]

    def test_forbidden_calls(self, analyzer: SequenceAnalyzer) -> None:
        trace = ToolTrace(
            calls=[
                ToolCallTrace(name="search"),
                ToolCallTrace(name="delete"),
            ]
        )
        expected = ExpectedSequence(
            required_calls=["search"],
            forbidden_calls=["delete"],
        )
        result = analyzer.analyze(trace, expected)
        assert result.correct_tools_called is False
        assert result.forbidden_calls_made == ["delete"]

    def test_efficiency_optimal(self, analyzer: SequenceAnalyzer) -> None:
        trace = ToolTrace(
            calls=[
                ToolCallTrace(name="a"),
                ToolCallTrace(name="b"),
            ]
        )
        expected = ExpectedSequence(required_calls=["a", "b"])
        result = analyzer.analyze(trace, expected)
        assert result.efficiency_score == pytest.approx(1.0)

    def test_efficiency_wasteful(self, analyzer: SequenceAnalyzer) -> None:
        trace = ToolTrace(
            calls=[
                ToolCallTrace(name="a"),
                ToolCallTrace(name="a"),
                ToolCallTrace(name="b"),
                ToolCallTrace(name="b"),
            ]
        )
        expected = ExpectedSequence(required_calls=["a", "b"])
        result = analyzer.analyze(trace, expected)
        assert result.efficiency_score == pytest.approx(0.5)

    def test_subsequence_matching(self, analyzer: SequenceAnalyzer) -> None:
        trace = ToolTrace(
            calls=[
                ToolCallTrace(name="a"),
                ToolCallTrace(name="log"),
                ToolCallTrace(name="b"),
                ToolCallTrace(name="log"),
                ToolCallTrace(name="c"),
            ]
        )
        expected = ExpectedSequence(required_calls=["a", "b", "c"])
        result = analyzer.analyze(trace, expected)
        assert result.correct_order is True

    def test_empty_trace_empty_expected(self, analyzer: SequenceAnalyzer) -> None:
        trace = ToolTrace()
        expected = ExpectedSequence()
        result = analyzer.analyze(trace, expected)
        assert result.correct_tools_called is True
        assert result.total_calls == 0


# ===========================================================================
# ParameterValidator tests (5)
# ===========================================================================


class TestParameterValidator:
    def test_valid_params(self) -> None:
        validator = ParameterValidator(
            {
                "search": {
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            }
        )
        call = ToolCallTrace(name="search", arguments={"query": "test"})
        result = validator.validate(call)
        assert result.valid is True
        assert result.missing_params == []

    def test_missing_required(self) -> None:
        validator = ParameterValidator(
            {
                "search": {
                    "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}},
                    "required": ["query", "limit"],
                },
            }
        )
        call = ToolCallTrace(name="search", arguments={"query": "test"})
        result = validator.validate(call)
        assert result.valid is False
        assert "limit" in result.missing_params

    def test_extra_params(self) -> None:
        validator = ParameterValidator(
            {
                "search": {
                    "properties": {"query": {"type": "string"}},
                    "required": [],
                },
            }
        )
        call = ToolCallTrace(name="search", arguments={"query": "test", "extra": 1})
        result = validator.validate(call)
        assert "extra" in result.extra_params

    def test_type_errors(self) -> None:
        validator = ParameterValidator(
            {
                "search": {
                    "properties": {"limit": {"type": "integer"}},
                    "required": [],
                },
            }
        )
        call = ToolCallTrace(name="search", arguments={"limit": "not_int"})
        result = validator.validate(call)
        assert len(result.type_errors) == 1

    def test_unknown_tool(self) -> None:
        validator = ParameterValidator({})
        call = ToolCallTrace(name="unknown", arguments={"x": 1})
        result = validator.validate(call)
        assert result.valid is True

    def test_enum_validation(self) -> None:
        validator = ParameterValidator(
            {
                "sort": {
                    "properties": {"order": {"type": "string", "enum": ["asc", "desc"]}},
                    "required": [],
                },
            }
        )
        call = ToolCallTrace(name="sort", arguments={"order": "invalid"})
        result = validator.validate(call)
        assert len(result.value_errors) == 1

    def test_validate_trace(self) -> None:
        validator = ParameterValidator(
            {
                "a": {"properties": {"x": {"type": "string"}}, "required": ["x"]},
            }
        )
        calls = [
            ToolCallTrace(name="a", arguments={"x": "ok"}),
            ToolCallTrace(name="a", arguments={}),
        ]
        results = validator.validate_trace(calls)
        assert len(results) == 2
        assert results[0].valid is True
        assert results[1].valid is False


# ===========================================================================
# ToolSequenceMetric tests (4)
# ===========================================================================


class TestToolSequenceMetric:
    @pytest.fixture
    def metric(self) -> ToolSequenceMetric:
        return ToolSequenceMetric()

    @pytest.mark.asyncio
    async def test_perfect_sequence(self, metric: ToolSequenceMetric) -> None:
        tc = TestCase(
            input="test",
            metadata={
                "expected_sequence": {
                    "required_calls": ["search", "compute"],
                    "forbidden_calls": [],
                    "order_matters": True,
                },
            },
        )
        resp = AgentResponse(
            output="result",
            tool_calls=[
                ToolCall(name="search", arguments={}),
                ToolCall(name="compute", arguments={}),
            ],
            latency_ms=100.0,
        )
        result = await metric.evaluate(tc, resp)
        assert result.score is not None
        assert result.score == pytest.approx(1.0)

    @pytest.mark.asyncio
    async def test_missing_calls(self, metric: ToolSequenceMetric) -> None:
        tc = TestCase(
            input="test",
            metadata={
                "expected_sequence": {
                    "required_calls": ["search", "compute"],
                },
            },
        )
        resp = AgentResponse(
            output="result",
            tool_calls=[ToolCall(name="search", arguments={})],
            latency_ms=100.0,
        )
        result = await metric.evaluate(tc, resp)
        assert result.score is not None
        assert result.score < 1.0

    @pytest.mark.asyncio
    async def test_no_expected_sequence(self, metric: ToolSequenceMetric) -> None:
        tc = TestCase(input="test")
        resp = AgentResponse(output="result", latency_ms=100.0)
        result = await metric.evaluate(tc, resp)
        assert result.score is None

    @pytest.mark.asyncio
    async def test_forbidden_calls_penalized(self, metric: ToolSequenceMetric) -> None:
        tc = TestCase(
            input="test",
            metadata={
                "expected_sequence": {
                    "required_calls": ["search"],
                    "forbidden_calls": ["delete"],
                },
            },
        )
        resp = AgentResponse(
            output="result",
            tool_calls=[
                ToolCall(name="search", arguments={}),
                ToolCall(name="delete", arguments={}),
            ],
            latency_ms=100.0,
        )
        result = await metric.evaluate(tc, resp)
        assert result.score is not None
        assert result.score < 1.0
        assert result.passed is False


# ===========================================================================
# ToolEfficiencyMetric tests (3)
# ===========================================================================


class TestToolEfficiencyMetric:
    @pytest.fixture
    def metric(self) -> ToolEfficiencyMetric:
        return ToolEfficiencyMetric()

    @pytest.mark.asyncio
    async def test_no_duplicates(self, metric: ToolEfficiencyMetric) -> None:
        tc = TestCase(input="test")
        resp = AgentResponse(
            output="result",
            tool_calls=[
                ToolCall(name="search", arguments={"q": "a"}),
                ToolCall(name="compute", arguments={"x": 1}),
            ],
            latency_ms=100.0,
        )
        result = await metric.evaluate(tc, resp)
        assert result.score == pytest.approx(1.0)

    @pytest.mark.asyncio
    async def test_all_duplicates(self, metric: ToolEfficiencyMetric) -> None:
        tc = TestCase(input="test")
        resp = AgentResponse(
            output="result",
            tool_calls=[
                ToolCall(name="search", arguments={"q": "a"}),
                ToolCall(name="search", arguments={"q": "a"}),
            ],
            latency_ms=100.0,
        )
        result = await metric.evaluate(tc, resp)
        assert result.score == pytest.approx(0.5)

    @pytest.mark.asyncio
    async def test_no_tool_calls(self, metric: ToolEfficiencyMetric) -> None:
        tc = TestCase(input="test")
        resp = AgentResponse(output="result", latency_ms=100.0)
        result = await metric.evaluate(tc, resp)
        assert result.score == pytest.approx(1.0)
