"""compare_versions.py — A/B compare two agent versions and detect regressions.

Demonstrates:
- Running two agents on the same suite
- compare() to produce a ComparisonResult with verdict
- detect_regressions() to flag metric drops above a threshold
"""
from agenteval import TestSuite, TestCase, Runner, compare
from agenteval.adapters import CustomAdapter
from agenteval.compare import detect_regressions
from agenteval.metrics import CompletenessMetric, LatencyMetric, SafetyMetric


def agent_v1(prompt: str) -> str:
    """Baseline agent — simple keyword matching."""
    keyword_map = {
        "capital": "The capital is Paris.",
        "hello": "Hello! How can I help?",
        "weather": "I cannot check live weather data.",
    }
    for kw, resp in keyword_map.items():
        if kw in prompt.lower():
            return resp
    return "I don't have an answer for that."


def agent_v2(prompt: str) -> str:
    """Improved agent — more complete responses."""
    keyword_map = {
        "capital": "The capital of France is Paris, a major European city.",
        "hello": "Hello! I'm your AI assistant. How can I help you today?",
        "weather": "I cannot access live weather data, but you can check weather.com.",
    }
    for kw, resp in keyword_map.items():
        if kw in prompt.lower():
            return resp
    return "I'm not sure about that. Could you rephrase the question?"


suite = TestSuite(
    name="Version Comparison Suite",
    cases=[
        TestCase(input="What is the capital of France?", expected_output="Paris"),
        TestCase(input="Hello there", expected_output="greeting"),
        TestCase(input="What's the weather like?", expected_output="weather"),
    ],
)

metrics = [CompletenessMetric(), LatencyMetric(), SafetyMetric()]

# Run both versions
result_v1 = Runner(agent=CustomAdapter(agent_v1), suite=suite, metrics=metrics).run()
result_v2 = Runner(agent=CustomAdapter(agent_v2), suite=suite, metrics=metrics).run()

# Compare side by side
comparison = compare(result_v1, result_v2)
comparison.print()

print(f"\nVerdict: {comparison.verdict}")
print(f"Improved metrics:  {comparison.improved}")
print(f"Regressed metrics: {comparison.regressed}")

# Detect regressions (flag if any metric drops > 5%)
regressions = detect_regressions(result_v1, result_v2, thresholds={"latency": 0.05, "safety": 0.05})
if regressions:
    print("\nRegressions detected:")
    for reg in regressions:
        print(f"  {reg.metric}: {reg.baseline_score:.2f} -> {reg.current_score:.2f} (delta={reg.delta:+.2f})")
else:
    print("\nNo regressions detected — safe to deploy v2!")
