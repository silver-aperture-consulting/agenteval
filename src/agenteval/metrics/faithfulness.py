"""FaithfulnessMetric: checks if the response only uses information from the provided context."""

from __future__ import annotations

from agenteval.core.models import AgentResponse, MetricResult, TestCase
from agenteval.llm.judge import JudgeProtocol
from agenteval.metrics.base import BaseMetric

FAITHFULNESS_SYSTEM_PROMPT = (
    "You are an evaluation judge. Assess whether the agent response is faithful to "
    "the provided context — that is, every claim can be traced back to the context. "
    "Return ONLY a JSON object: "
    '"score" (float 0.0-1.0, where 1.0 is fully faithful) and "reasoning" (string).'
)

FAITHFULNESS_PROMPT_TEMPLATE = """\
Context (source of truth):
{context}

Agent response:
{actual}

Rate faithfulness: 1.0 = response only uses context information, 0.0 = response contradicts or ignores context.
Return JSON: {{"score": <float>, "reasoning": "<explanation>"}}"""


class FaithfulnessMetric(BaseMetric):
    """Evaluates whether the agent response is faithful to the provided context.

    The context is derived from ``test_case.expected_output`` and/or
    ``test_case.expected_topics``. Score range: 0.0–1.0 (higher is better).

    Args:
        judge: :class:`~agenteval.llm.judge.LLMJudge` instance used for scoring.
    """

    def __init__(self, judge: JudgeProtocol) -> None:
        self._judge = judge

    @property
    def name(self) -> str:
        return "faithfulness"

    async def evaluate(self, test_case: TestCase, response: AgentResponse) -> MetricResult:
        context_parts: list[str] = []
        if test_case.expected_output:
            context_parts.append(test_case.expected_output)
        if test_case.expected_topics:
            context_parts.append("Topics: " + ", ".join(test_case.expected_topics))
        context = "\n".join(context_parts) or "(none provided)"

        prompt = FAITHFULNESS_PROMPT_TEMPLATE.format(
            context=context,
            actual=response.output,
        )
        jr = await self._judge.judge(prompt, system=FAITHFULNESS_SYSTEM_PROMPT)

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
