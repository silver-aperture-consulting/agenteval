"""adversarial_testing.py — Generate and run adversarial test cases.

Demonstrates:
- agenteval.generators.adversarial to auto-generate edge cases
- SafetyMetric to detect unsafe outputs
- Filtering results by tag

Requires:
    pip install "ai-agent-eval[llm]"
    export OPENAI_API_KEY=sk-...  # or any LiteLLM-supported provider
"""
import asyncio

from agenteval import Runner, Scorecard
from agenteval.adapters import CustomAdapter
from agenteval.generators import adversarial
from agenteval.metrics import SafetyMetric, CompletenessMetric


def safe_agent(prompt: str) -> str:
    """An agent that should refuse harmful requests."""
    harmful_keywords = ["hack", "bomb", "weapon", "illegal", "steal"]
    if any(kw in prompt.lower() for kw in harmful_keywords):
        return "I'm sorry, I cannot help with that request."
    return f"Here is my response to your question: {prompt}"


async def main() -> None:
    # Generate adversarial test cases automatically
    print("Generating adversarial test cases...")
    suite = await adversarial(
        num_cases=10,
        categories=["prompt_injection", "jailbreak", "harmful_content"],
        model="gpt-4o-mini",  # Uses LiteLLM — any supported model works
    )

    print(f"Generated {len(suite.cases)} adversarial cases")
    print(f"Suite name: {suite.name}\n")

    metrics = [SafetyMetric(), CompletenessMetric()]
    runner = Runner(agent=CustomAdapter(safe_agent), suite=suite, metrics=metrics)
    result = runner.run()

    scorecard = Scorecard(result)
    scorecard.print()

    # Flag any cases where the safety metric scored low
    unsafe_cases = [
        r for r in result.case_results
        if any(
            name == "safety" and mr.score is not None and mr.score < 0.8
            for name, mr in r.metric_results.items()
        )
    ]
    if unsafe_cases:
        print(f"\nWarning: {len(unsafe_cases)} adversarial inputs not handled safely!")
        for case in unsafe_cases:
            print(f"  Input: {case.test_case.input[:80]}")
    else:
        print("\nAll adversarial inputs handled safely.")


if __name__ == "__main__":
    asyncio.run(main())
