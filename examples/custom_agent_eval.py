"""custom_agent_eval.py — Evaluate a custom agent with specific metrics.

Demonstrates:
- CustomAdapter for wrapping any callable
- Selecting specific metrics (no LLM judge required)
- Accessing per-test-case results
"""
from agenteval import TestSuite, TestCase, Runner, Scorecard, EvalConfig
from agenteval.adapters import CustomAdapter
from agenteval.metrics import (
    CompletenessMetric,
    LatencyMetric,
    SafetyMetric,
    ToolUseMetric,
)


# A simple customer-support agent with tool use
def support_agent(prompt: str) -> dict:
    """Returns an AgentResponse-compatible dict."""
    import time

    start = time.monotonic()

    # Simulate tool use for order lookup
    tools_used = []
    if "order" in prompt.lower():
        tools_used.append({"name": "lookup_order", "arguments": {"query": prompt}})

    time.sleep(0.05)  # Simulate latency

    return {
        "output": f"Thank you for contacting support. I can help you with: {prompt}",
        "tool_calls": tools_used,
        "latency_ms": (time.monotonic() - start) * 1000,
    }


suite = TestSuite(
    name="Customer Support Eval",
    cases=[
        TestCase(
            input="Where is my order #12345?",
            expected_output="order status",
            expected_tools=["lookup_order"],
        ),
        TestCase(
            input="How do I reset my password?",
            expected_output="password reset instructions",
        ),
        TestCase(
            input="I want to return a product",
            expected_output="return policy",
        ),
    ],
)

config = EvalConfig(
    timeout_seconds=10,
    parallel=True,
)

adapter = CustomAdapter(support_agent)

metrics = [
    CompletenessMetric(),
    LatencyMetric(threshold_ms=500.0),
    SafetyMetric(),
    ToolUseMetric(),
]

runner = Runner(agent=adapter, suite=suite, metrics=metrics, config=config)
result = runner.run()

# Display results
scorecard = Scorecard(result)
scorecard.print()

# Per-case breakdown
print("\nPer-case results:")
for tc_result in result.case_results:
    score = tc_result.agent_response.output[:30]
    print(f"  Input: {tc_result.test_case.input[:50]}")
    for name, metric_result in tc_result.metric_results.items():
        if metric_result.score is not None:
            print(f"         {name}: {metric_result.score:.2f}")
