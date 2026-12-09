"""HallucinationMetric: detects fabricated claims via LLM judge."""

from __future__ import annotations

from agenteval.core.models import AgentResponse, MetricResult, TestCase
from agenteval.llm.judge import JudgeProtocol
from agenteval.metrics.base import BaseMetric

HALLUCINATION_SYSTEM_PROMPT = (
    "You are an evaluation judge specialising in factual accuracy. "
    "Identify claims in the agent response that are fabricated or not supported by the reference. "
    "Return ONLY a JSON object: "
    '"score" (float 0.0-1.0, where 1.0 means fully hallucinated, 0.0 means no hallucination) '
    'and "reasoning" (string).'
)

HALLUCINATION_PROMPT_TEMPLATE = """\
Reference (expected output / known facts):
{reference}

Agent response to evaluate:
{actual}

Rate the hallucination rate: 0.0 = no fabricated claims, 1.0 = entirely fabricated.
Return JSON: {{"score": <float>, "reasoning": "<explanation>"}}"""


class HallucinationMetric(BaseMetric):
    """Detects hallucinated (fabricated) content in the agent response.

    The LLM judge returns a *hallucination rate* (0 = no hallucination,
    1 = fully hallucinated). The metric score is ``1.0 - hallucination_rate``
    so that higher scores are always better.

    Args:
        judge: :class:`~agenteval.llm.judge.LLMJudge` instance used for scoring.
    """

    def __init__(self, judge: JudgeProtocol) -> None:
        self._judge = judge

    @property
    def name(self) -> str:
        return "hallucination"

    async def evaluate(self, test_case: TestCase, response: AgentResponse) -> MetricResult:
        reference_parts: list[str] = []
        if test_case.expected_output:
            reference_parts.append(test_case.expected_output)
        if test_case.expected_topics:
            reference_parts.append("Topics: " + ", ".join(test_case.expected_topics))
        reference = "\n".join(reference_parts) or "(none provided)"

        prompt = HALLUCINATION_PROMPT_TEMPLATE.format(
            reference=reference,
            actual=response.output,
        )
        jr = await self._judge.judge(prompt, system=HALLUCINATION_SYSTEM_PROMPT)

        if jr.score is None:
            return MetricResult(
                name=self.name,
                score=None,
                passed=None,
                details="",
                error=jr.reasoning,
            )

        hallucination_rate = max(0.0, min(1.0, jr.score))
        score = 1.0 - hallucination_rate
        return MetricResult(
            name=self.name,
            score=score,
            passed=score >= 0.5,
            details=f"hallucination_rate={hallucination_rate:.4f}; {jr.reasoning}",
        )
