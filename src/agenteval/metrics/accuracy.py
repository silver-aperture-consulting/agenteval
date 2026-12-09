"""AccuracyMetric: exact match or LLM-judge based accuracy scoring."""

from __future__ import annotations

from typing import Literal

from agenteval.core.models import AgentResponse, MetricResult, TestCase
from agenteval.llm.judge import JudgeProtocol
from agenteval.metrics.base import BaseMetric

ACCURACY_SYSTEM_PROMPT = (
    "You are an evaluation judge. Rate how accurately the agent response matches "
    "the expected output. Return ONLY a JSON object with exactly two keys: "
    '"score" (float 0.0-1.0) and "reasoning" (string).'
)

ACCURACY_PROMPT_TEMPLATE = """\
Expected output:
{expected}

Agent response:
{actual}

Rate accuracy from 0.0 (completely wrong) to 1.0 (perfect match).
Return JSON: {{"score": <float>, "reasoning": "<explanation>"}}"""


class AccuracyMetric(BaseMetric):
    """Evaluates whether the agent response matches the expected output.

    Modes:
        - ``exact``: Case-sensitive string equality. Score is 1.0 or 0.0.
        - ``llm_judge``: Delegates to an :class:`~agenteval.llm.judge.LLMJudge`.

    Args:
        mode: Evaluation strategy. Defaults to ``"llm_judge"``.
        judge: Required when ``mode="llm_judge"``.
    """

    def __init__(
        self,
        mode: Literal["exact", "llm_judge"] = "llm_judge",
        judge: JudgeProtocol | None = None,
    ) -> None:
        self._mode = mode
        self._judge = judge

    @property
    def name(self) -> str:
        return "accuracy"

    async def evaluate(self, test_case: TestCase, response: AgentResponse) -> MetricResult:
        if test_case.expected_output is None:
            return MetricResult(
                name=self.name,
                score=None,
                passed=None,
                details="no expected_output defined; skipping",
            )

        if self._mode == "exact":
            return self._exact_match(test_case, response)

        return await self._llm_judge(test_case, response)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _exact_match(self, test_case: TestCase, response: AgentResponse) -> MetricResult:
        match = response.output == test_case.expected_output
        score = 1.0 if match else 0.0
        return MetricResult(
            name=self.name,
            score=score,
            passed=match,
            details=f"exact_match={match}",
        )

    async def _llm_judge(self, test_case: TestCase, response: AgentResponse) -> MetricResult:
        if self._judge is None:
            return MetricResult(
                name=self.name,
                score=None,
                passed=None,
                details="",
                error="llm_judge mode requires a judge instance",
            )

        prompt = ACCURACY_PROMPT_TEMPLATE.format(
            expected=test_case.expected_output,
            actual=response.output,
        )
        jr = await self._judge.judge(prompt, system=ACCURACY_SYSTEM_PROMPT)

        if jr.score is None:
            return MetricResult(
                name=self.name,
                score=None,
                passed=None,
                details="",
                error=jr.reasoning,
            )

        score = max(0.0, min(1.0, jr.score))
        return MetricResult(
            name=self.name,
            score=score,
            passed=score >= 0.5,
            details=jr.reasoning,
        )
