"""RelevanceMetric: rates response relevance to the input via LLM judge."""

from __future__ import annotations

from agenteval.core.models import AgentResponse, MetricResult, TestCase
from agenteval.llm.judge import JudgeProtocol
from agenteval.metrics.base import BaseMetric

RELEVANCE_SYSTEM_PROMPT = (
    "You are an evaluation judge. Rate how relevant the agent response is to the user input. "
    "A score of 1.0 means the response directly and completely addresses the input. "
    "A score of 0.0 means the response is entirely off-topic. "
    'Return ONLY a JSON object: "score" (float 0.0-1.0) and "reasoning" (string).'
)

RELEVANCE_PROMPT_TEMPLATE = """\
User input:
{input}

Agent response:
{actual}

Rate relevance: 1.0 = perfectly on-topic, 0.0 = completely off-topic.
Return JSON: {{"score": <float>, "reasoning": "<explanation>"}}"""


class RelevanceMetric(BaseMetric):
    """Evaluates how relevant the agent response is to the test case input.

    Score range: 0.0–1.0 (higher is better).

    Args:
        judge: :class:`~agenteval.llm.judge.LLMJudge` instance used for scoring.
    """

    def __init__(self, judge: JudgeProtocol) -> None:
        self._judge = judge

    @property
    def name(self) -> str:
        return "relevance"

    async def evaluate(self, test_case: TestCase, response: AgentResponse) -> MetricResult:
        prompt = RELEVANCE_PROMPT_TEMPLATE.format(
            input=test_case.input,
            actual=response.output,
        )
        jr = await self._judge.judge(prompt, system=RELEVANCE_SYSTEM_PROMPT)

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
