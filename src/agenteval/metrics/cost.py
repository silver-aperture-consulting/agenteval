"""CostMetric: scores agent response based on token cost."""

from __future__ import annotations

from agenteval.core.models import AgentResponse, MetricResult, TestCase
from agenteval.metrics.base import BaseMetric

# Cost in USD per token for prompt and completion respectively.
# Values sourced from public pricing pages as of late 2024.
DEFAULT_PRICING: dict[str, dict[str, float]] = {
    "gpt-4o": {"prompt": 2.50e-6, "completion": 10.00e-6},
    "gpt-4o-mini": {"prompt": 0.15e-6, "completion": 0.60e-6},
    "gpt-4-turbo": {"prompt": 10.00e-6, "completion": 30.00e-6},
    "gpt-4": {"prompt": 30.00e-6, "completion": 60.00e-6},
    "gpt-3.5-turbo": {"prompt": 0.50e-6, "completion": 1.50e-6},
    "claude-3-5-sonnet": {"prompt": 3.00e-6, "completion": 15.00e-6},
    "claude-3-5-sonnet-20241022": {"prompt": 3.00e-6, "completion": 15.00e-6},
    "claude-3-5-haiku": {"prompt": 0.80e-6, "completion": 4.00e-6},
    "claude-3-5-haiku-20241022": {"prompt": 0.80e-6, "completion": 4.00e-6},
    "claude-3-haiku": {"prompt": 0.25e-6, "completion": 1.25e-6},
    "claude-3-haiku-20240307": {"prompt": 0.25e-6, "completion": 1.25e-6},
    "claude-3-opus": {"prompt": 15.00e-6, "completion": 75.00e-6},
    "claude-3-opus-20240229": {"prompt": 15.00e-6, "completion": 75.00e-6},
    "claude-3-sonnet": {"prompt": 3.00e-6, "completion": 15.00e-6},
    "claude-3-sonnet-20240229": {"prompt": 3.00e-6, "completion": 15.00e-6},
}


class CostMetric(BaseMetric):
    """Evaluates the cost of an agent response based on token usage.

    The score is normalised to ``[0, 1]`` where ``1.0`` means free and ``0.0``
    means the cost has reached or exceeded ``max_cost``.  The formula is::

        score = max(0, 1 - cost_usd / max_cost)

    Returns ``score=None`` with an error when the model is unknown.

    The model name is resolved from (in priority order):
    1. ``response.raw["model"]`` if ``raw`` is a ``dict`` with a ``"model"`` key.
    2. ``test_case.metadata["model"]``.

    Args:
        pricing: Custom pricing dict mapping model name to
            ``{"prompt": float, "completion": float}`` per-token costs in USD.
            If ``None``, ``DEFAULT_PRICING`` is used.
        max_cost: Budget ceiling in USD used for normalisation.  A cost of
            ``$0.00`` yields score ``1.0``; ``max_cost`` or above yields ``0.0``.
            Defaults to ``$0.10``.
    """

    def __init__(
        self,
        pricing: dict[str, dict[str, float]] | None = None,
        max_cost: float = 0.10,
    ) -> None:
        self._pricing = pricing if pricing is not None else DEFAULT_PRICING
        self._max_cost = max_cost

    @property
    def name(self) -> str:
        return "cost"

    def _resolve_model(self, test_case: TestCase, response: AgentResponse) -> str | None:
        if isinstance(response.raw, dict):
            model = response.raw.get("model")
            if model:
                return str(model)
        return test_case.metadata.get("model")

    async def evaluate(self, test_case: TestCase, response: AgentResponse) -> MetricResult:
        model = self._resolve_model(test_case, response)

        if model is None or model not in self._pricing:
            label = model or "<none>"
            return MetricResult(
                name=self.name,
                score=None,
                passed=None,
                details=f"model={label!r}",
                error=f"unknown model: {label!r}",
            )

        if response.tokens_used is None:
            return MetricResult(
                name=self.name,
                score=None,
                passed=None,
                details="no token usage data",
                error="tokens_used is None",
            )

        rates = self._pricing[model]
        cost = (
            response.tokens_used.prompt_tokens * rates["prompt"]
            + response.tokens_used.completion_tokens * rates["completion"]
        )

        score = max(0.0, 1.0 - cost / self._max_cost) if self._max_cost > 0 else 0.0

        details = (
            f"model={model!r}, "
            f"prompt_tokens={response.tokens_used.prompt_tokens}, "
            f"completion_tokens={response.tokens_used.completion_tokens}, "
            f"cost_usd={cost:.8f}, "
            f"max_cost={self._max_cost:.4f}, "
            f"normalised_score={score:.4f}"
        )
        return MetricResult(name=self.name, score=score, passed=None, details=details)
