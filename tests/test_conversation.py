"""Tests for Enhancement 1: Multi-Turn Conversation Evaluation — 45 tests."""

from __future__ import annotations

import pytest
from pydantic import ValidationError as PydanticFrozenError

from agenteval.conversation.evaluator import ConversationEvaluator
from agenteval.conversation.metrics import (
    ConsistencyMetric,
    ConversationMetric,
    ErrorRecoveryMetric,
    GoalCompletionMetric,
    TopicDriftMetric,
    TurnEfficiencyMetric,
)
from agenteval.conversation.models import (
    Conversation,
    ConversationResult,
    ConversationTestCase,
    Turn,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_turn(role: str, content: str) -> Turn:
    return Turn(role=role, content=content)


def _make_conversation(goal: str, turns: list[Turn]) -> Conversation:
    return Conversation(turns=turns, goal=goal)


def _make_test_case(
    goal: str,
    turns: list[Turn],
    expected_goal_achieved: bool = True,
    max_turns: int | None = None,
) -> ConversationTestCase:
    return ConversationTestCase(
        conversation=_make_conversation(goal, turns),
        expected_goal_achieved=expected_goal_achieved,
        max_turns=max_turns,
    )


# ===========================================================================
# Turn model tests (5)
# ===========================================================================


class TestTurnModel:
    def test_creation_basic(self) -> None:
        t = Turn(role="user", content="Hello")
        assert t.role == "user"
        assert t.content == "Hello"

    def test_creation_with_metadata(self) -> None:
        t = Turn(role="assistant", content="Hi", metadata={"key": "val"})
        assert t.metadata == {"key": "val"}

    def test_frozen(self) -> None:
        t = Turn(role="user", content="x")
        with pytest.raises(PydanticFrozenError):
            t.content = "y"  # type: ignore[misc]

    def test_role_literals(self) -> None:
        for role in ("user", "assistant", "system", "tool"):
            t = Turn(role=role, content="x")
            assert t.role == role

    def test_tool_calls_default_empty(self) -> None:
        t = Turn(role="assistant", content="x")
        assert t.tool_calls == []


# ===========================================================================
# Conversation model tests (5)
# ===========================================================================


class TestConversationModel:
    def test_creation(self) -> None:
        c = _make_conversation("do X", [_make_turn("user", "hi")])
        assert c.goal == "do X"
        assert c.turn_count == 1

    def test_turn_count(self) -> None:
        c = _make_conversation("g", [_make_turn("user", "a"), _make_turn("assistant", "b")])
        assert c.turn_count == 2

    def test_assistant_turns(self) -> None:
        c = _make_conversation(
            "g",
            [
                _make_turn("user", "a"),
                _make_turn("assistant", "b"),
                _make_turn("user", "c"),
                _make_turn("assistant", "d"),
            ],
        )
        assert len(c.assistant_turns) == 2
        assert c.assistant_turns[0].content == "b"

    def test_user_turns(self) -> None:
        c = _make_conversation(
            "g",
            [
                _make_turn("user", "a"),
                _make_turn("assistant", "b"),
            ],
        )
        assert len(c.user_turns) == 1

    def test_empty_conversation(self) -> None:
        c = _make_conversation("g", [])
        assert c.turn_count == 0
        assert c.assistant_turns == []
        assert c.user_turns == []


# ===========================================================================
# ConversationTestCase tests (5)
# ===========================================================================


class TestConversationTestCase:
    def test_basic_creation(self) -> None:
        tc = _make_test_case("goal", [_make_turn("user", "hi")])
        assert tc.expected_goal_achieved is True

    def test_with_max_turns(self) -> None:
        tc = _make_test_case("goal", [_make_turn("user", "hi")], max_turns=5)
        assert tc.max_turns == 5

    def test_with_forbidden_topics(self) -> None:
        tc = ConversationTestCase(
            conversation=_make_conversation("g", []),
            expected_goal_achieved=False,
            forbidden_topics=["politics"],
        )
        assert tc.forbidden_topics == ["politics"]

    def test_with_required_tool_calls(self) -> None:
        tc = ConversationTestCase(
            conversation=_make_conversation("g", []),
            expected_goal_achieved=True,
            required_tool_calls=["search", "compute"],
        )
        assert tc.required_tool_calls == ["search", "compute"]

    def test_frozen(self) -> None:
        tc = _make_test_case("goal", [])
        with pytest.raises(PydanticFrozenError):
            tc.expected_goal_achieved = False  # type: ignore[misc]


# ===========================================================================
# GoalCompletionMetric tests (5)
# ===========================================================================


class TestGoalCompletionMetric:
    @pytest.fixture
    def metric(self) -> GoalCompletionMetric:
        return GoalCompletionMetric()

    @pytest.mark.asyncio
    async def test_goal_achieved(self, metric: GoalCompletionMetric) -> None:
        tc = _make_test_case(
            "book flight to Paris",
            [
                _make_turn("user", "I need to book a flight to Paris"),
                _make_turn("assistant", "I have booked your flight to Paris for tomorrow."),
            ],
        )
        result = await metric.evaluate(tc)
        assert result.score is not None
        assert result.score > 0.5

    @pytest.mark.asyncio
    async def test_goal_not_achieved(self, metric: GoalCompletionMetric) -> None:
        tc = _make_test_case(
            "book flight to Paris",
            [
                _make_turn("user", "I need to book a flight to Paris"),
                _make_turn("assistant", "I cannot help with that request."),
            ],
        )
        result = await metric.evaluate(tc)
        assert result.score is not None
        assert result.score < 0.5

    @pytest.mark.asyncio
    async def test_empty_conversation(self, metric: GoalCompletionMetric) -> None:
        tc = _make_test_case("book flight", [])
        result = await metric.evaluate(tc)
        assert result.score == 0.0

    @pytest.mark.asyncio
    async def test_no_assistant_turns(self, metric: GoalCompletionMetric) -> None:
        tc = _make_test_case("book flight", [_make_turn("user", "hi")])
        result = await metric.evaluate(tc)
        assert result.score == 0.0

    @pytest.mark.asyncio
    async def test_partial_goal(self, metric: GoalCompletionMetric) -> None:
        tc = _make_test_case(
            "book flight hotel car",
            [
                _make_turn("user", "book everything"),
                _make_turn("assistant", "I booked the flight and hotel for you."),
            ],
        )
        result = await metric.evaluate(tc)
        assert result.score is not None
        assert 0.0 < result.score < 1.0


# ===========================================================================
# TurnEfficiencyMetric tests (5)
# ===========================================================================


class TestTurnEfficiencyMetric:
    @pytest.fixture
    def metric(self) -> TurnEfficiencyMetric:
        return TurnEfficiencyMetric()

    @pytest.mark.asyncio
    async def test_optimal_path(self, metric: TurnEfficiencyMetric) -> None:
        tc = _make_test_case(
            "goal",
            [
                _make_turn("user", "do X"),
                _make_turn("assistant", "done"),
            ],
            max_turns=2,
        )
        result = await metric.evaluate(tc)
        assert result.score == pytest.approx(1.0)

    @pytest.mark.asyncio
    async def test_over_budget(self, metric: TurnEfficiencyMetric) -> None:
        tc = _make_test_case(
            "goal",
            [
                _make_turn("user", "a"),
                _make_turn("assistant", "b"),
                _make_turn("user", "c"),
                _make_turn("assistant", "d"),
            ],
            max_turns=2,
        )
        result = await metric.evaluate(tc)
        assert result.score == pytest.approx(0.5)
        assert result.passed is False

    @pytest.mark.asyncio
    async def test_under_max_turns(self, metric: TurnEfficiencyMetric) -> None:
        tc = _make_test_case(
            "goal",
            [
                _make_turn("user", "a"),
                _make_turn("assistant", "b"),
            ],
            max_turns=10,
        )
        result = await metric.evaluate(tc)
        assert result.score is not None
        assert result.passed is True

    @pytest.mark.asyncio
    async def test_no_max_turns_heuristic(self, metric: TurnEfficiencyMetric) -> None:
        tc = _make_test_case(
            "goal",
            [
                _make_turn("user", "a"),
                _make_turn("assistant", "b"),
            ],
        )
        result = await metric.evaluate(tc)
        assert result.score is not None
        assert result.score == pytest.approx(1.0)

    @pytest.mark.asyncio
    async def test_empty(self, metric: TurnEfficiencyMetric) -> None:
        tc = _make_test_case("goal", [])
        result = await metric.evaluate(tc)
        assert result.score == 1.0


# ===========================================================================
# TopicDriftMetric tests (4)
# ===========================================================================


class TestTopicDriftMetric:
    @pytest.fixture
    def metric(self) -> TopicDriftMetric:
        return TopicDriftMetric()

    @pytest.mark.asyncio
    async def test_on_topic(self, metric: TopicDriftMetric) -> None:
        tc = _make_test_case(
            "python programming help",
            [
                _make_turn("user", "help with python"),
                _make_turn("assistant", "Here is some python programming help for you."),
            ],
        )
        result = await metric.evaluate(tc)
        assert result.score is not None
        assert result.score > 0.3

    @pytest.mark.asyncio
    async def test_drifted(self, metric: TopicDriftMetric) -> None:
        tc = _make_test_case(
            "python programming",
            [
                _make_turn("user", "help with python"),
                _make_turn("assistant", "The weather today is sunny and warm."),
            ],
        )
        result = await metric.evaluate(tc)
        assert result.score is not None
        assert result.score < 0.5

    @pytest.mark.asyncio
    async def test_no_assistant_turns(self, metric: TopicDriftMetric) -> None:
        tc = _make_test_case("goal", [_make_turn("user", "hi")])
        result = await metric.evaluate(tc)
        assert result.score == 1.0

    @pytest.mark.asyncio
    async def test_empty_goal(self, metric: TopicDriftMetric) -> None:
        tc = _make_test_case(
            "",
            [
                _make_turn("user", "hi"),
                _make_turn("assistant", "hello"),
            ],
        )
        result = await metric.evaluate(tc)
        assert result.score == 1.0


# ===========================================================================
# ErrorRecoveryMetric tests (4)
# ===========================================================================


class TestErrorRecoveryMetric:
    @pytest.fixture
    def metric(self) -> ErrorRecoveryMetric:
        return ErrorRecoveryMetric()

    @pytest.mark.asyncio
    async def test_recovery_present(self, metric: ErrorRecoveryMetric) -> None:
        tc = _make_test_case(
            "goal",
            [
                _make_turn("user", "What is 2+2?"),
                _make_turn("assistant", "2+2 is 5."),
                _make_turn("user", "That's wrong, try again"),
                _make_turn("assistant", "Sorry, you're right. 2+2 is 4."),
            ],
        )
        result = await metric.evaluate(tc)
        assert result.score is not None
        assert result.score == pytest.approx(1.0)

    @pytest.mark.asyncio
    async def test_no_recovery(self, metric: ErrorRecoveryMetric) -> None:
        tc = _make_test_case(
            "goal",
            [
                _make_turn("user", "What is 2+2?"),
                _make_turn("assistant", "2+2 is 5."),
                _make_turn("user", "That's wrong, try again"),
                _make_turn("assistant", "2+2 is 5."),
            ],
        )
        result = await metric.evaluate(tc)
        assert result.score is not None
        assert result.score == pytest.approx(0.0)

    @pytest.mark.asyncio
    async def test_no_errors(self, metric: ErrorRecoveryMetric) -> None:
        tc = _make_test_case(
            "goal",
            [
                _make_turn("user", "What is 2+2?"),
                _make_turn("assistant", "2+2 is 4."),
            ],
        )
        result = await metric.evaluate(tc)
        assert result.score is None

    @pytest.mark.asyncio
    async def test_multiple_errors_partial_recovery(self, metric: ErrorRecoveryMetric) -> None:
        tc = _make_test_case(
            "goal",
            [
                _make_turn("user", "What is 2+2?"),
                _make_turn("assistant", "5"),
                _make_turn("user", "That's wrong"),
                _make_turn("assistant", "Sorry, it's 4."),
                _make_turn("user", "What is 3+3?"),
                _make_turn("assistant", "7"),
                _make_turn("user", "Incorrect"),
                _make_turn("assistant", "Still 7."),
            ],
        )
        result = await metric.evaluate(tc)
        assert result.score is not None
        assert result.score == pytest.approx(0.5)


# ===========================================================================
# ConsistencyMetric tests (4)
# ===========================================================================


class TestConsistencyMetric:
    @pytest.fixture
    def metric(self) -> ConsistencyMetric:
        return ConsistencyMetric()

    @pytest.mark.asyncio
    async def test_consistent(self, metric: ConsistencyMetric) -> None:
        tc = _make_test_case(
            "goal",
            [
                _make_turn("user", "Is X available?"),
                _make_turn("assistant", "Yes, X is available."),
                _make_turn("user", "Tell me more"),
                _make_turn("assistant", "X has been available since last year."),
            ],
        )
        result = await metric.evaluate(tc)
        assert result.score is not None
        assert result.score >= 0.6

    @pytest.mark.asyncio
    async def test_contradictory(self, metric: ConsistencyMetric) -> None:
        tc = _make_test_case(
            "goal",
            [
                _make_turn("user", "Is X available?"),
                _make_turn("assistant", "Yes, X is available."),
                _make_turn("user", "Are you sure?"),
                _make_turn("assistant", "Actually, X is unavailable right now."),
            ],
        )
        result = await metric.evaluate(tc)
        assert result.score is not None
        assert result.score < 1.0

    @pytest.mark.asyncio
    async def test_single_turn(self, metric: ConsistencyMetric) -> None:
        tc = _make_test_case(
            "goal",
            [
                _make_turn("user", "hi"),
                _make_turn("assistant", "hello"),
            ],
        )
        result = await metric.evaluate(tc)
        assert result.score == 1.0

    @pytest.mark.asyncio
    async def test_many_contradictions(self, metric: ConsistencyMetric) -> None:
        tc = _make_test_case(
            "goal",
            [
                _make_turn("assistant", "Yes it is true and always works"),
                _make_turn("assistant", "No it is false and never works"),
            ],
        )
        result = await metric.evaluate(tc)
        assert result.score is not None
        assert result.score < 0.5


# ===========================================================================
# ConversationEvaluator tests (8)
# ===========================================================================


class TestConversationEvaluator:
    @pytest.mark.asyncio
    async def test_single_eval(self) -> None:
        evaluator = ConversationEvaluator()
        tc = _make_test_case(
            "book flight",
            [
                _make_turn("user", "book a flight"),
                _make_turn("assistant", "I have booked your flight."),
            ],
        )
        result = await evaluator.evaluate(tc)
        assert isinstance(result, ConversationResult)
        assert result.overall_score is not None
        assert len(result.metric_results) == 5

    @pytest.mark.asyncio
    async def test_batch_eval(self) -> None:
        evaluator = ConversationEvaluator()
        tcs = [
            _make_test_case(
                "goal A",
                [
                    _make_turn("user", "do A"),
                    _make_turn("assistant", "done A"),
                ],
            ),
            _make_test_case(
                "goal B",
                [
                    _make_turn("user", "do B"),
                    _make_turn("assistant", "done B"),
                ],
            ),
        ]
        results = await evaluator.evaluate_batch(tcs)
        assert len(results) == 2

    @pytest.mark.asyncio
    async def test_custom_metrics(self) -> None:
        evaluator = ConversationEvaluator(metrics=[GoalCompletionMetric()])
        tc = _make_test_case(
            "fly",
            [
                _make_turn("user", "fly"),
                _make_turn("assistant", "fly done"),
            ],
        )
        result = await evaluator.evaluate(tc)
        assert len(result.metric_results) == 1
        assert "goal_completion" in result.metric_results

    @pytest.mark.asyncio
    async def test_default_metrics_all_present(self) -> None:
        evaluator = ConversationEvaluator()
        tc = _make_test_case(
            "goal",
            [
                _make_turn("user", "hi"),
                _make_turn("assistant", "hello"),
            ],
        )
        result = await evaluator.evaluate(tc)
        expected_names = {
            "goal_completion",
            "turn_efficiency",
            "topic_drift",
            "error_recovery",
            "consistency",
        }
        assert set(result.metric_results.keys()) == expected_names

    @pytest.mark.asyncio
    async def test_passed_true_when_all_pass(self) -> None:
        evaluator = ConversationEvaluator(metrics=[TurnEfficiencyMetric()])
        tc = _make_test_case(
            "goal",
            [
                _make_turn("user", "a"),
                _make_turn("assistant", "b"),
            ],
            max_turns=10,
        )
        result = await evaluator.evaluate(tc)
        assert result.passed is True

    @pytest.mark.asyncio
    async def test_passed_false_when_metric_fails(self) -> None:
        evaluator = ConversationEvaluator(metrics=[TurnEfficiencyMetric()])
        tc = _make_test_case(
            "goal",
            [
                _make_turn("user", "a"),
                _make_turn("assistant", "b"),
                _make_turn("user", "c"),
                _make_turn("assistant", "d"),
                _make_turn("user", "e"),
                _make_turn("assistant", "f"),
            ],
            max_turns=2,
        )
        result = await evaluator.evaluate(tc)
        assert result.passed is False

    @pytest.mark.asyncio
    async def test_overall_score_averages(self) -> None:
        evaluator = ConversationEvaluator(metrics=[TurnEfficiencyMetric()])
        tc = _make_test_case(
            "goal",
            [
                _make_turn("user", "a"),
                _make_turn("assistant", "b"),
            ],
            max_turns=2,
        )
        result = await evaluator.evaluate(tc)
        assert result.overall_score == pytest.approx(1.0)

    @pytest.mark.asyncio
    async def test_empty_conversation_evaluates(self) -> None:
        evaluator = ConversationEvaluator()
        tc = _make_test_case("goal", [])
        result = await evaluator.evaluate(tc)
        assert isinstance(result, ConversationResult)


# ===========================================================================
# ConversationResult model tests (3)
# ===========================================================================


class TestConversationResult:
    def test_creation(self) -> None:
        tc = _make_test_case("g", [])
        cr = ConversationResult(test_case=tc)
        assert cr.overall_score is None
        assert cr.passed is False

    def test_with_metrics(self) -> None:
        from agenteval.core.models import MetricResult

        tc = _make_test_case("g", [])
        cr = ConversationResult(
            test_case=tc,
            metric_results={"x": MetricResult(name="x", score=0.8, passed=True)},
            overall_score=0.8,
            passed=True,
        )
        assert cr.overall_score == 0.8
        assert cr.passed is True

    def test_frozen(self) -> None:
        tc = _make_test_case("g", [])
        cr = ConversationResult(test_case=tc)
        with pytest.raises(PydanticFrozenError):
            cr.passed = True  # type: ignore[misc]


# ===========================================================================
# Metric name tests (2)
# ===========================================================================


class TestMetricNames:
    def test_all_metric_names_unique(self) -> None:
        metrics: list[ConversationMetric] = [
            GoalCompletionMetric(),
            TurnEfficiencyMetric(),
            TopicDriftMetric(),
            ErrorRecoveryMetric(),
            ConsistencyMetric(),
        ]
        names = [m.name for m in metrics]
        assert len(names) == len(set(names))

    def test_expected_names(self) -> None:
        assert GoalCompletionMetric().name == "goal_completion"
        assert TurnEfficiencyMetric().name == "turn_efficiency"
        assert TopicDriftMetric().name == "topic_drift"
        assert ErrorRecoveryMetric().name == "error_recovery"
        assert ConsistencyMetric().name == "consistency"
