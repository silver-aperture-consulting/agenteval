"""Test case generators for agenteval.

Provides LLM-powered generators for creating :class:`~agenteval.core.models.TestSuite`
instances from documentation or adversarial patterns.

Usage::

    from agenteval.generators import from_docs, adversarial

    suite = await from_docs("docs/", num_cases=20)
    adv_suite = await adversarial(num_cases=10, categories=["injection"])
"""

from __future__ import annotations

from agenteval.generators.adversarial import adversarial
from agenteval.generators.from_docs import from_docs
from agenteval.generators.from_logs import from_logs
from agenteval.generators.regression import from_failures

__all__ = ["adversarial", "from_docs", "from_failures", "from_logs"]
