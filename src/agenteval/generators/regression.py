"""Generate regression test suites from previous evaluation failures."""

from __future__ import annotations

from agenteval.core.models import EvalResult, TestCase, TestSuite


def from_failures(
    results: EvalResult,
    num_cases: int | None = None,
) -> TestSuite:
    """Create a :class:`TestSuite` from the failed test cases in *results*.

    No LLM is required -- this simply extracts and re-packages the input /
    expected-output pairs from test cases where at least one metric failed.

    Args:
        results: A previous :class:`EvalResult` containing failures.
        num_cases: Optional cap on the number of cases to include.
            ``None`` means include all failures.

    Returns:
        A :class:`TestSuite` containing the failed test cases.
    """
    failed_cases: list[TestCase] = []

    for tcr in results.case_results:
        has_failure = any(mr.passed is False for mr in tcr.metric_results.values())
        if has_failure:
            failed_cases.append(tcr.test_case)

    if num_cases is not None:
        failed_cases = failed_cases[:num_cases]

    return TestSuite(name=f"regression_{results.suite_name}", cases=failed_cases)
