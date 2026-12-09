"""Configuration for agenteval, loaded from environment variables."""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class EvalConfig(BaseSettings):
    """Runtime configuration for the evaluation framework.

    Environment variables are prefixed with ``AGENTEVAL_``.
    Example: ``AGENTEVAL_TIMEOUT_SECONDS=60``.
    """

    model_config = SettingsConfigDict(env_prefix="AGENTEVAL_", extra="ignore")

    llm_judge_model: str = "gpt-4o"
    llm_judge_provider: str = "openai"
    timeout_seconds: int = 30
    max_retries: int = 3
    parallel: bool = False
