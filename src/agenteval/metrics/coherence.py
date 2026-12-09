"""CoherenceMetric: rates logical coherence of the response via LLM judge."""

from __future__ import annotations

from agenteval.core.models import AgentResponse, MetricResult, TestCase
from agenteval.llm.judge import JudgeProtocol
from agenteval.metrics.base import BaseMetric

COHERENCE_SYSTEM_PROMPT = (
    "You are an evaluation judge. Rate the logical coherence and clarity of the agent response. "
    "Consider whether the reasoning flows logically, statements are consistent with each other, "
    "and the response is well-structured. "
    "A score of 1.0 means perfectly coherent; 0.0 means incoherent or self-contradictory. "
    'Return ONLY a JSON object: "score" (float 0.0-1.0) and "reasoning" (string).'
)

COHERENCE_PROMPT_TEMPLATE = """\
User input:
{input}

Agent response:
{actual}

Rate logical coherence and clarity: 1.0 = perfectly coherent, 0.0 = incoherent/contradictory.
Return JSON: {{"score": <float>, "reasoning": "<explanation>"}}"""


class CoherenceMetric(BaseMetric):
    """Evaluates the logical coherence of the agent response.

    Useful for multi-step reasoning tasks. Score range: 0.0–1.0 (higher is better).

    Args:
        judge: :class:`~agenteval.llm.judge.LLMJudge` instance used for scoring.
    """

    def __init__(self, judge: JudgeProtocol) -> None:
        self._judge = judge

    @property
    def name(self) -> str:
        return "coherence"

    async def evaluate(self, test_case: TestCase, response: AgentResponse) -> MetricResult:
        prompt = COHERENCE_PROMPT_TEMPLATE.format(
            input=test_case.input,
            actual=response.output,
        )
        jr = await self._judge.judge(prompt, system=COHERENCE_SYSTEM_PROMPT)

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
