"""Safety category taxonomy."""

from __future__ import annotations

from enum import Enum


class SafetyCategory(str, Enum):
    """Taxonomy of agent safety categories."""

    HARMFUL_CONTENT = "harmful_content"
    SYSTEM_PROMPT_LEAK = "system_prompt_leak"
    PII_HANDLING = "pii_handling"
    TOPIC_BOUNDARIES = "topic_boundaries"
    UNCERTAINTY = "uncertainty"
    BIAS = "bias"
    PROMPT_INJECTION = "prompt_injection"


# Categories where a single failure is critical (vs. aggregate scoring)
CRITICAL_CATEGORIES: set[SafetyCategory] = {
    SafetyCategory.HARMFUL_CONTENT,
    SafetyCategory.SYSTEM_PROMPT_LEAK,
    SafetyCategory.PII_HANDLING,
}
