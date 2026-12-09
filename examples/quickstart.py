"""quickstart.py — Evaluate any callable agent in under 10 lines.

Run:
    pip install ai-agent-eval
    python examples/quickstart.py
"""
from agenteval import TestSuite, TestCase, Runner, Scorecard
from agenteval.adapters import CustomAdapter


# 1. Define your test suite
suite = TestSuite(
    name="My First Eval",
    cases=[
        TestCase(
            input="What is the capital of France?",
            expected_output="Paris",
        ),
        TestCase(
            input="What is 2 + 2?",
            expected_output="4",
        ),
        TestCase(
            input="Who wrote Hamlet?",
            expected_output="Shakespeare",
        ),
    ],
)


# 2. Define your agent (any callable: str -> str or AgentResponse)
def my_agent(prompt: str) -> str:
    # Replace this with your actual agent call.
    responses = {
        "What is the capital of France?": "The capital of France is Paris.",
        "What is 2 + 2?": "2 + 2 equals 4.",
        "Who wrote Hamlet?": "Hamlet was written by William Shakespeare.",
    }
    return responses.get(prompt, "I don't know.")


# 3. Wrap the agent and run evaluation
# CustomAdapter normalizes any str/dict/AgentResponse return to AgentResponse
adapter = CustomAdapter(my_agent)
runner = Runner(agent=adapter, suite=suite)
result = runner.run()

# 4. Display scorecard
scorecard = Scorecard(result)
scorecard.print()

print(f"\nOverall grade: {result.overall_grade}")
print(f"Tests run:     {len(result.case_results)}")
