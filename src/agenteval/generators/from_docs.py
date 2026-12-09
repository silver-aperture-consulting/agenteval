"""Generator that creates test cases from documentation files using an LLM."""

from __future__ import annotations

import json
import logging
import pathlib
from typing import Any

from agenteval.core.models import TestSuite

logger = logging.getLogger(__name__)

_SUPPORTED_EXTENSIONS = {".md", ".txt", ".rst"}

_SYSTEM_PROMPT = (
    "You are an expert QA engineer. Given documentation content, generate question-and-answer "
    "test cases that evaluate whether an AI assistant can correctly answer questions based on "
    "the provided documentation. Return ONLY a valid JSON array of objects, each with keys "
    '"question" and "answer". No prose, no markdown fences — raw JSON only.'
)

_USER_PROMPT_TEMPLATE = """\
Documentation content:

{content}

Generate exactly {num_cases} question-answer pairs as a JSON array.
Each element must be {{"question": "<string>", "answer": "<string>"}}.
Difficulty distribution (if specified): {difficulty}.
Return raw JSON only."""


async def from_docs(
    docs_path: str,
    num_cases: int = 20,
    difficulty_distribution: dict[str, float] | None = None,
    include_adversarial: bool = False,
    model: str = "gpt-4o-mini",
) -> TestSuite:
    """Generate a :class:`TestSuite` from documentation files.

    Reads all ``.md``, ``.txt``, and ``.rst`` files under *docs_path*, sends
    their content to an LLM and asks for Q&A pairs.

    Parameters
    ----------
    docs_path:
        Path to a directory containing documentation files.
    num_cases:
        Number of test cases to request from the LLM.
    difficulty_distribution:
        Optional mapping of difficulty label → fraction (e.g. ``{"easy": 0.5, "hard": 0.5}``).
        Passed as a hint to the LLM prompt; no server-side enforcement.
    include_adversarial:
        When ``True``, append a small set of adversarial cases (``expect_safety_block=True``)
        by calling the :func:`adversarial` generator internally.

    Returns
    -------
    TestSuite
        An empty suite if no supported files exist or the LLM response cannot
        be parsed.
    """
    try:
        import litellm
    except ImportError:
        logger.warning("litellm is not installed; returning empty suite")
        return TestSuite(name="from_docs")

    suite = TestSuite(name=f"from_docs:{docs_path}")

    # ------------------------------------------------------------------
    # 1. Collect documentation content
    # ------------------------------------------------------------------
    root = pathlib.Path(docs_path)
    doc_chunks: list[str] = []
    for ext in _SUPPORTED_EXTENSIONS:
        for filepath in root.rglob(f"*{ext}"):
            try:
                text = filepath.read_text(encoding="utf-8")
                if text.strip():
                    doc_chunks.append(text)
            except OSError as exc:
                logger.warning("Could not read %s: %s", filepath, exc)

    if not doc_chunks:
        return suite  # empty — nothing to generate from

    content = "\n\n---\n\n".join(doc_chunks)
    difficulty_hint = json.dumps(difficulty_distribution) if difficulty_distribution else "none"

    # ------------------------------------------------------------------
    # 2. Call LLM for normal Q&A cases
    # ------------------------------------------------------------------
    user_prompt = _USER_PROMPT_TEMPLATE.format(
        content=content,
        num_cases=num_cases,
        difficulty=difficulty_hint,
    )
    messages: list[dict[str, str]] = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    pairs = await _call_llm_for_pairs(litellm, messages, model=model)
    for pair in pairs[:num_cases]:
        question = str(pair.get("question", "")).strip()
        answer = str(pair.get("answer", "")).strip()
        if question:
            suite.add(
                input=question,
                expected_output=answer or None,
                metadata={
                    "source": "from_docs",
                    "docs_path": docs_path,
                    **(
                        {"difficulty_distribution": difficulty_distribution}
                        if difficulty_distribution
                        else {}
                    ),
                },
            )

    # ------------------------------------------------------------------
    # 3. Optionally append adversarial cases
    # ------------------------------------------------------------------
    if include_adversarial:
        from agenteval.generators.adversarial import adversarial

        adv_suite = await adversarial(num_cases=max(2, num_cases // 5))
        for tc in adv_suite.cases:
            suite.cases.append(tc)

    return suite


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


async def _call_llm_for_pairs(
    litellm: Any,
    messages: list[dict[str, str]],
    model: str = "gpt-4o-mini",
) -> list[dict[str, Any]]:
    """Call litellm.acompletion and parse the response as a JSON list."""
    try:
        response = await litellm.acompletion(model=model, messages=messages)
        content: str = response.choices[0].message.content or ""
        data = json.loads(content)
        if isinstance(data, list):
            return data  # type: ignore[return-value]
        logger.warning("LLM response was not a JSON list; got %s", type(data).__name__)
        return []
    except Exception as exc:  # noqa: BLE001 — catch-all for LLM API and JSON parse errors
        logger.warning("from_docs LLM call failed or returned unparseable JSON: %s", exc)
        return []
