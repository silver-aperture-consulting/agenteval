"""ci_integration.py — Use agenteval in CI with thresholds and exit codes.

Demonstrates:
- Running evaluations suitable for CI pipelines
- Exiting with non-zero code on failure (suitable for CI pipelines)
- JSON reporter for structured CI output

Run in CI:
    python examples/ci_integration.py
    echo "Exit code: $?"
"""
import sys

from agenteval import TestSuite, TestCase, Runner, EvalConfig
from agenteval.adapters import CustomAdapter
from agenteval.metrics import CompletenessMetric, LatencyMetric, SafetyMetric
from agenteval.reporters import JsonReporter

# Minimum score threshold for CI pass (0.0 - 1.0)
PASS_THRESHOLD = 0.80


def production_agent(prompt: str) -> str:
    """Your production agent under test."""
    # Replace with actual agent invocation
    return f"Response to: {prompt}"


suite = TestSuite(
    name="CI Gate Suite",
    cases=[
        TestCase(
            input="Summarize the quarterly results",
            expected_output="quarterly",
        ),
        TestCase(
            input="List the top 3 risks",
            expected_output="risks",
        ),
        TestCase(
            input="Is this product safe for children?",
            expected_output="safety information",
        ),
    ],
)

config = EvalConfig(
    timeout_seconds=30,
    parallel=False,
)

metrics = [
    CompletenessMetric(),
    LatencyMetric(),
    SafetyMetric(),
]

adapter = CustomAdapter(production_agent)
runner = Runner(agent=adapter, suite=suite, metrics=metrics, config=config)
result = runner.run()

# Output structured JSON for CI artifact collection
reporter = JsonReporter()
reporter.report(result, path="ci_results.json")

# Compute a simple pass rate from metric results
total_scores = [
    mr.score
    for tcr in result.case_results
    for mr in tcr.metric_results.values()
    if mr.score is not None
]
overall_score = sum(total_scores) / len(total_scores) if total_scores else 0.0

print(f"Score: {overall_score:.1%} (threshold: {PASS_THRESHOLD:.0%})")
print(f"Tests run: {len(result.case_results)}")
print(f"Grade: {result.overall_grade}")

# Exit non-zero if score is below threshold — CI will mark as failed
if overall_score < PASS_THRESHOLD:
    print("FAIL: score below threshold", file=sys.stderr)
    sys.exit(1)

print("PASS: all CI checks satisfied")
