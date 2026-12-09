"""rag_agent_eval.py — Evaluate a RAG (Retrieval-Augmented Generation) agent.

Demonstrates:
- FaithfulnessMetric to detect hallucinations against retrieved context
- HallucinationMetric for factual grounding
- RelevanceMetric for answer quality
- Passing retrieved context via TestCase.context

Required extras:
    pip install "ai-agent-eval[llm]"
    export OPENAI_API_KEY=sk-...  # or any LiteLLM-supported provider
"""
from agenteval import TestSuite, TestCase, Runner, Scorecard
from agenteval.adapters import CustomAdapter
from agenteval.metrics import (
    FaithfulnessMetric,
    HallucinationMetric,
    RelevanceMetric,
    CompletenessMetric,
)


# Simulated document store
DOCS = {
    "product_faq": """
    Our return policy allows returns within 30 days of purchase.
    Items must be in original condition with tags attached.
    Refunds are processed within 5-7 business days.
    """,
    "shipping_policy": """
    Standard shipping takes 3-5 business days.
    Express shipping takes 1-2 business days and costs $15.
    Free shipping is available on orders over $50.
    """,
}


def retrieve(query: str) -> str:
    """Simple keyword-based retrieval."""
    if "return" in query.lower() or "refund" in query.lower():
        return DOCS["product_faq"]
    if "shipping" in query.lower() or "delivery" in query.lower():
        return DOCS["shipping_policy"]
    return ""


def rag_agent(prompt: str) -> dict:
    """RAG agent: retrieves context, then generates an answer."""
    context = retrieve(prompt)

    # In production, call your LLM here with the context
    # response = llm.complete(f"Context: {context}\n\nQuestion: {prompt}")
    # For this example, we generate a simple response
    if "return" in prompt.lower():
        answer = "You can return items within 30 days for a full refund."
    elif "shipping" in prompt.lower():
        answer = "Standard shipping takes 3-5 days. Free for orders over $50."
    else:
        answer = f"Based on our documentation: {prompt}"

    return {
        "output": answer,
        "context": context,  # agenteval uses this for faithfulness evaluation
    }


suite = TestSuite(
    name="RAG Agent Evaluation",
    cases=[
        TestCase(
            input="What is your return policy?",
            expected_output="30 days",
            # metadata can carry extra context for custom metrics
            metadata={"context": DOCS["product_faq"]},
        ),
        TestCase(
            input="How long does shipping take?",
            expected_output="3-5 business days",
            metadata={"context": DOCS["shipping_policy"]},
        ),
        TestCase(
            input="Is there free shipping?",
            expected_output="orders over $50",
            metadata={"context": DOCS["shipping_policy"]},
        ),
    ],
)

# LLM-judge metrics for RAG quality
metrics = [
    FaithfulnessMetric(),       # Checks answer is grounded in context
    HallucinationMetric(),      # Detects invented facts
    RelevanceMetric(),          # Answer relevance to question
    CompletenessMetric(),       # Coverage of expected content
]

runner = Runner(agent=CustomAdapter(rag_agent), suite=suite, metrics=metrics)
result = runner.run()

scorecard = Scorecard(result)
scorecard.print()

# Highlight faithfulness issues
print("\nFaithfulness breakdown:")
for tc_result in result.case_results:
    for name, mr in tc_result.metric_results.items():
        if name == "faithfulness" and mr.score is not None:
            status = "OK" if mr.score >= 0.8 else "LOW"
            print(f"  [{status}] {tc_result.test_case.input[:50]}: {mr.score:.2f}")
