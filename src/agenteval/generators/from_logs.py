"""Generate test suites from conversation logs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agenteval.core.models import TestCase, TestSuite


async def from_logs(
    logs: list[dict[str, Any]] | str,
    num_cases: int = 20,
    model: str = "gpt-4o-mini",
) -> TestSuite:
    """Create a :class:`TestSuite` from agent conversation logs.

    Each log entry should contain at minimum ``"input"`` and ``"output"`` keys.
    If ``logs`` is a string it is treated as a path to a JSONL file.

    When the number of log entries exceeds *num_cases*, a representative
    sample is selected.  An optional LLM call (via *model*) can be used to
    generate improved expected outputs, but the current implementation
    extracts pairs directly without an LLM dependency.

    Args:
        logs: A list of dicts with ``"input"`` / ``"output"`` keys, or a path
            to a JSONL file.
        num_cases: Maximum number of test cases to generate.
        model: LLM model name. Currently unused — reserved for future
            LLM-enhanced expected-output generation. Kept for API stability.

    Returns:
        A :class:`TestSuite` built from the log data.
    """
    records: list[dict[str, Any]]

    if isinstance(logs, str):
        path = Path(logs)
        records = []
        raw_text = path.read_text(encoding="utf-8")
        for line in raw_text.splitlines():
            line = line.strip()
            if line:
                records.append(json.loads(line))
    else:
        records = list(logs)

    # Limit to num_cases by sampling evenly
    if len(records) > num_cases:
        step = len(records) / num_cases
        records = [records[int(i * step)] for i in range(num_cases)]

    cases: list[TestCase] = []
    for entry in records:
        inp = entry.get("input", "")
        out = entry.get("output")
        cases.append(TestCase(input=inp, expected_output=out))

    return TestSuite(name="from_logs", cases=cases)
