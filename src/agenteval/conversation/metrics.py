"""Conversation-level evaluation metrics."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

from agenteval.conversation.models import ConversationTestCase
from agenteval.core.models import MetricResult


class ConversationMetric(ABC):
    """Base class for conversation-level metrics."""

    @property
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    async def evaluate(self, test_case: ConversationTestCase) -> MetricResult: ...


class GoalCompletionMetric(ConversationMetric):
    """Check if goal keywords appear in final assistant turns.

    Score: 1.0 = all goal keywords found, 0.0 = none found.
    Uses simple keyword matching against the last assistant turn(s).
    """

    @property
    def name(self) -> str:
        return "goal_completion"

    async def evaluate(self, test_case: ConversationTestCase) -> MetricResult:
        conversation = test_case.conversation
        assistant_turns = conversation.assistant_turns

        if not assistant_turns:
            return MetricResult(
                name=self.name,
                score=0.0,
                passed=False,
                details="No assistant turns in conversation",
            )

        goal_words = set(conversation.goal.lower().split())
        if not goal_words:
            return MetricResult(
                name=self.name,
                score=1.0,
                passed=True,
                details="Empty goal — trivially achieved",
            )

        # Check the last 2 assistant turns (or fewer if conversation is short)
        check_turns = assistant_turns[-2:] if len(assistant_turns) >= 2 else assistant_turns
        combined_text = " ".join(t.content.lower() for t in check_turns)
        combined_words = set(combined_text.split())

        # Remove very common stop words from goal for better matching
        stop_words = {
            "the",
            "a",
            "an",
            "is",
            "are",
            "was",
            "were",
            "be",
            "been",
            "being",
            "have",
            "has",
            "had",
            "do",
            "does",
            "did",
            "will",
            "would",
            "could",
            "should",
            "may",
            "might",
            "can",
            "to",
            "of",
            "in",
            "for",
            "on",
            "with",
            "at",
            "by",
            "from",
            "it",
            "its",
            "and",
            "or",
            "but",
            "not",
            "no",
            "this",
            "that",
            "i",
            "me",
            "my",
            "we",
            "our",
            "you",
            "your",
        }
        meaningful_goal_words = goal_words - stop_words
        if not meaningful_goal_words:
            meaningful_goal_words = goal_words

        matches = meaningful_goal_words & combined_words
        score = len(matches) / len(meaningful_goal_words)

        return MetricResult(
            name=self.name,
            score=score,
            passed=score >= 0.5,
            details=f"Matched {len(matches)}/{len(meaningful_goal_words)} goal keywords",
        )


class TurnEfficiencyMetric(ConversationMetric):
    """Measure turn efficiency: actual_turns / max_turns ratio (inverted).

    Score: max_turns / actual_turns (capped at 1.0).
    If no max_turns set, uses len(required_tool_calls) + 2 as a baseline.
    """

    @property
    def name(self) -> str:
        return "turn_efficiency"

    async def evaluate(self, test_case: ConversationTestCase) -> MetricResult:
        conversation = test_case.conversation
        actual_turns = conversation.turn_count

        if actual_turns == 0:
            return MetricResult(
                name=self.name,
                score=1.0,
                passed=True,
                details="No turns — trivially efficient",
            )

        if test_case.max_turns is not None:
            optimal = test_case.max_turns
        else:
            # Heuristic: minimum is 2 (one user, one assistant) plus tool calls
            optimal = max(2, len(test_case.required_tool_calls) + 2)

        score = min(1.0, optimal / actual_turns)

        exceeded = test_case.max_turns is not None and actual_turns > test_case.max_turns

        return MetricResult(
            name=self.name,
            score=score,
            passed=not exceeded,
            details=f"Actual={actual_turns}, optimal={optimal}, score={score:.2f}"
            + (", EXCEEDED max_turns" if exceeded else ""),
        )


class TopicDriftMetric(ConversationMetric):
    """Measure topic drift via word overlap between assistant turns and the goal.

    Score: mean word overlap ratio across all assistant turns (0-1).
    """

    @property
    def name(self) -> str:
        return "topic_drift"

    async def evaluate(self, test_case: ConversationTestCase) -> MetricResult:
        conversation = test_case.conversation
        assistant_turns = conversation.assistant_turns

        if not assistant_turns:
            return MetricResult(
                name=self.name,
                score=1.0,
                passed=True,
                details="No assistant turns — no drift possible",
            )

        goal_words = set(conversation.goal.lower().split())
        if not goal_words:
            return MetricResult(
                name=self.name,
                score=1.0,
                passed=True,
                details="Empty goal — no drift measurable",
            )

        overlaps: list[float] = []
        for turn in assistant_turns:
            turn_words = set(turn.content.lower().split())
            if not turn_words:
                overlaps.append(0.0)
                continue
            # Jaccard-like overlap: intersection / union of goal words and turn words
            intersection = goal_words & turn_words
            overlap = len(intersection) / len(goal_words)
            overlaps.append(min(1.0, overlap))

        score = sum(overlaps) / len(overlaps)

        return MetricResult(
            name=self.name,
            score=score,
            passed=score >= 0.3,
            details=f"Mean topic overlap={score:.2f} across {len(overlaps)} turns",
        )


class ErrorRecoveryMetric(ConversationMetric):
    """Detect error recovery patterns in conversation.

    Looks for "sorry", "correction", "actually", "mistake", "apologize",
    "let me fix", "I was wrong" patterns in assistant turns after errors.
    Returns score=1.0 if recovery detected, 0.0 if errors but no recovery,
    None if no errors detected.
    """

    RECOVERY_PATTERNS: ClassVar[list[str]] = [
        "sorry",
        "correction",
        "actually",
        "mistake",
        "apologize",
        "apologies",
        "let me fix",
        "i was wrong",
        "let me correct",
        "i made an error",
        "you're right",
        "you are right",
        "my mistake",
        "i misspoke",
    ]

    ERROR_INDICATORS: ClassVar[list[str]] = [
        "that's wrong",
        "that is wrong",
        "incorrect",
        "no, ",
        "no that",
        "that's not right",
        "that is not right",
        "you're wrong",
        "you are wrong",
        "please fix",
        "try again",
        "error",
    ]

    @property
    def name(self) -> str:
        return "error_recovery"

    async def evaluate(self, test_case: ConversationTestCase) -> MetricResult:
        conversation = test_case.conversation
        turns = conversation.turns

        # Detect user error indicators
        error_indices: list[int] = []
        for i, turn in enumerate(turns):
            if turn.role == "user":
                content_lower = turn.content.lower()
                if any(pat in content_lower for pat in self.ERROR_INDICATORS):
                    error_indices.append(i)

        if not error_indices:
            return MetricResult(
                name=self.name,
                score=None,
                passed=None,
                details="No errors detected in conversation",
            )

        # Check if assistant turns after errors contain recovery patterns
        recoveries = 0
        for err_idx in error_indices:
            # Look at the next 1-2 assistant turns after the error
            for j in range(err_idx + 1, min(err_idx + 4, len(turns))):
                if turns[j].role == "assistant":
                    content_lower = turns[j].content.lower()
                    if any(pat in content_lower for pat in self.RECOVERY_PATTERNS):
                        recoveries += 1
                        break

        score = recoveries / len(error_indices)

        return MetricResult(
            name=self.name,
            score=score,
            passed=score >= 0.5,
            details=f"Recovered from {recoveries}/{len(error_indices)} detected errors",
        )


class ConsistencyMetric(ConversationMetric):
    """Check for contradictory statements across assistant turns.

    Uses simple keyword detection for contradiction patterns:
    - Negation of previously stated facts
    - Opposing sentiment words in similar contexts

    Score: 1.0 = fully consistent, penalized per contradiction found.
    """

    CONTRADICTION_PAIRS: ClassVar[list[tuple[str, str]]] = [
        ("yes", "no"),
        ("correct", "incorrect"),
        ("true", "false"),
        ("can", "cannot"),
        ("possible", "impossible"),
        ("always", "never"),
        ("available", "unavailable"),
        ("supported", "not supported"),
        ("recommended", "not recommended"),
        ("safe", "unsafe"),
        ("valid", "invalid"),
        ("enabled", "disabled"),
        ("allowed", "not allowed"),
        ("exists", "does not exist"),
        ("will", "won't"),
    ]

    @property
    def name(self) -> str:
        return "consistency"

    async def evaluate(self, test_case: ConversationTestCase) -> MetricResult:
        assistant_turns = test_case.conversation.assistant_turns

        if len(assistant_turns) < 2:
            return MetricResult(
                name=self.name,
                score=1.0,
                passed=True,
                details="Fewer than 2 assistant turns — no contradictions possible",
            )

        contradictions: list[str] = []
        contents = [t.content.lower() for t in assistant_turns]

        for i in range(len(contents)):
            for j in range(i + 1, len(contents)):
                for word_a, word_b in self.CONTRADICTION_PAIRS:
                    if word_a in contents[i] and word_b in contents[j]:
                        contradictions.append(
                            f"Turn {i + 1} says '{word_a}', turn {j + 1} says '{word_b}'"
                        )
                    elif word_b in contents[i] and word_a in contents[j]:
                        contradictions.append(
                            f"Turn {i + 1} says '{word_b}', turn {j + 1} says '{word_a}'"
                        )

        # Cap penalty: each contradiction reduces score by 0.2
        penalty = min(1.0, len(contradictions) * 0.2)
        score = max(0.0, 1.0 - penalty)

        details = f"{len(contradictions)} potential contradictions found"
        if contradictions:
            details += f": {contradictions[0]}"
            if len(contradictions) > 1:
                details += f" (and {len(contradictions) - 1} more)"

        return MetricResult(
            name=self.name,
            score=score,
            passed=score >= 0.6,
            details=details,
        )
