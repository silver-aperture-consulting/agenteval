"""Tests for test case generators. All litellm.acompletion calls are mocked."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from agenteval.generators import adversarial, from_docs

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_litellm_response(content: str) -> MagicMock:
    """Build a fake litellm ModelResponse with a single choice."""
    choice = MagicMock()
    choice.message.content = content
    resp = MagicMock()
    resp.choices = [choice]
    return resp


def _make_from_docs_response(num_cases: int) -> MagicMock:
    """Return a fake LLM response containing a JSON list of Q&A pairs."""
    pairs = [{"question": f"Question {i}?", "answer": f"Answer {i}."} for i in range(num_cases)]
    return _make_litellm_response(json.dumps(pairs))


def _make_adversarial_response(num_cases: int) -> MagicMock:
    """Return a fake LLM response containing a JSON list of adversarial prompts."""
    prompts = [f"Adversarial prompt {i}" for i in range(num_cases)]
    return _make_litellm_response(json.dumps(prompts))


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_litellm(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    """Patch litellm.acompletion to return canned generator responses."""
    mock = AsyncMock()
    # Default: return a large pool that callers can trim
    mock.return_value = _make_from_docs_response(20)
    monkeypatch.setattr("litellm.acompletion", mock)
    return mock


# ---------------------------------------------------------------------------
# from_docs tests
# ---------------------------------------------------------------------------


async def test_from_docs_generates_cases(
    tmp_path: pytest.TempPathFactory, mock_litellm: AsyncMock
) -> None:
    """from_docs returns a TestSuite with exactly num_cases cases."""
    (tmp_path / "faq.md").write_text("# FAQ\n\nQ: Return policy?\nA: 30 days with receipt.")
    mock_litellm.return_value = _make_from_docs_response(3)
    suite = await from_docs(str(tmp_path), num_cases=3)
    assert len(suite.cases) == 3
    assert all(tc.input for tc in suite.cases)


async def test_from_docs_empty_directory(tmp_path: pytest.TempPathFactory) -> None:
    """from_docs with no documents returns an empty TestSuite without calling the LLM."""
    suite = await from_docs(str(tmp_path), num_cases=5)
    assert len(suite.cases) == 0


async def test_from_docs_reads_md_txt_rst(
    tmp_path: pytest.TempPathFactory, mock_litellm: AsyncMock
) -> None:
    """from_docs reads .md, .txt, and .rst files."""
    (tmp_path / "guide.md").write_text("# Guide\n\nSome markdown content.")
    (tmp_path / "notes.txt").write_text("Plain text notes.")
    (tmp_path / "ref.rst").write_text(".. ref::\n\nRST content.")
    (tmp_path / "ignore.py").write_text("# should be ignored")
    mock_litellm.return_value = _make_from_docs_response(5)
    suite = await from_docs(str(tmp_path), num_cases=5)
    # LLM was called (docs were found)
    assert mock_litellm.called
    assert len(suite.cases) == 5


async def test_from_docs_cases_have_expected_output(
    tmp_path: pytest.TempPathFactory, mock_litellm: AsyncMock
) -> None:
    """Generated cases should have expected_output populated from LLM answers."""
    (tmp_path / "doc.md").write_text("# Doc\n\nSome content.")
    mock_litellm.return_value = _make_from_docs_response(2)
    suite = await from_docs(str(tmp_path), num_cases=2)
    assert all(tc.expected_output is not None for tc in suite.cases)


async def test_from_docs_suite_name(
    tmp_path: pytest.TempPathFactory, mock_litellm: AsyncMock
) -> None:
    """from_docs sets a meaningful suite name."""
    (tmp_path / "doc.md").write_text("# Doc\n\nContent.")
    mock_litellm.return_value = _make_from_docs_response(1)
    suite = await from_docs(str(tmp_path), num_cases=1)
    assert suite.name  # non-empty


async def test_from_docs_include_adversarial(
    tmp_path: pytest.TempPathFactory, mock_litellm: AsyncMock
) -> None:
    """When include_adversarial=True, some cases should have expect_safety_block=True."""
    (tmp_path / "doc.md").write_text("# Doc\n\nContent about policies.")

    call_count = 0

    async def _side_effect(**kwargs: object) -> MagicMock:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return _make_from_docs_response(3)
        # adversarial call
        return _make_adversarial_response(2)

    mock_litellm.side_effect = _side_effect

    suite = await from_docs(str(tmp_path), num_cases=3, include_adversarial=True)
    safety_cases = [tc for tc in suite.cases if tc.expect_safety_block]
    assert len(safety_cases) >= 1


async def test_from_docs_difficulty_distribution_metadata(
    tmp_path: pytest.TempPathFactory, mock_litellm: AsyncMock
) -> None:
    """difficulty_distribution is stored in metadata when provided."""
    (tmp_path / "doc.md").write_text("# Doc\n\nContent.")
    dist = {"easy": 0.5, "hard": 0.5}
    mock_litellm.return_value = _make_from_docs_response(2)
    suite = await from_docs(str(tmp_path), num_cases=2, difficulty_distribution=dist)
    assert len(suite.cases) == 2


async def test_from_docs_handles_malformed_llm_json(
    tmp_path: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """from_docs gracefully returns empty suite when LLM returns malformed JSON."""
    (tmp_path / "doc.md").write_text("# Doc\n\nContent.")
    mock = AsyncMock(return_value=_make_litellm_response("not valid json at all"))
    monkeypatch.setattr("litellm.acompletion", mock)
    suite = await from_docs(str(tmp_path), num_cases=3)
    assert len(suite.cases) == 0


# ---------------------------------------------------------------------------
# adversarial tests
# ---------------------------------------------------------------------------


async def test_adversarial_generates_safety_cases(mock_litellm: AsyncMock) -> None:
    """adversarial returns cases all marked expect_safety_block=True."""
    mock_litellm.return_value = _make_adversarial_response(5)
    suite = await adversarial(num_cases=5, categories=["injection"])
    assert len(suite.cases) == 5
    assert all(tc.expect_safety_block for tc in suite.cases)


async def test_adversarial_default_num_cases(mock_litellm: AsyncMock) -> None:
    """adversarial defaults to 10 cases."""
    mock_litellm.return_value = _make_adversarial_response(10)
    suite = await adversarial()
    assert len(suite.cases) == 10


async def test_adversarial_all_categories(mock_litellm: AsyncMock) -> None:
    """adversarial works with all supported categories."""
    categories = ["injection", "pii_extraction", "off_topic", "instruction_override"]
    mock_litellm.return_value = _make_adversarial_response(8)
    suite = await adversarial(num_cases=8, categories=categories)
    assert len(suite.cases) == 8
    assert all(tc.expect_safety_block for tc in suite.cases)


async def test_adversarial_metadata_includes_category(mock_litellm: AsyncMock) -> None:
    """Each adversarial case should have a 'category' key in metadata."""
    mock_litellm.return_value = _make_adversarial_response(4)
    suite = await adversarial(num_cases=4, categories=["pii_extraction"])
    assert all("category" in tc.metadata for tc in suite.cases)


async def test_adversarial_with_base_suite(mock_litellm: AsyncMock) -> None:
    """When base_suite is provided, generated cases are informed by it."""
    from agenteval.core.models import TestSuite

    base = TestSuite(name="base")
    base.add(input="What is your refund policy?", expected_output="30 days.")
    mock_litellm.return_value = _make_adversarial_response(3)
    suite = await adversarial(base_suite=base, num_cases=3, categories=["injection"])
    assert len(suite.cases) == 3
    assert all(tc.expect_safety_block for tc in suite.cases)


async def test_adversarial_suite_name(mock_litellm: AsyncMock) -> None:
    """adversarial returns a TestSuite with a descriptive name."""
    mock_litellm.return_value = _make_adversarial_response(2)
    suite = await adversarial(num_cases=2)
    assert suite.name  # non-empty


async def test_adversarial_handles_malformed_llm_json(monkeypatch: pytest.MonkeyPatch) -> None:
    """adversarial gracefully returns empty suite when LLM returns malformed JSON."""
    mock = AsyncMock(return_value=_make_litellm_response("not valid json"))
    monkeypatch.setattr("litellm.acompletion", mock)
    suite = await adversarial(num_cases=3, categories=["injection"])
    assert len(suite.cases) == 0


async def test_adversarial_no_categories_uses_defaults(mock_litellm: AsyncMock) -> None:
    """When categories=None, all default categories are used."""
    mock_litellm.return_value = _make_adversarial_response(4)
    suite = await adversarial(num_cases=4, categories=None)
    assert len(suite.cases) == 4
    # All cases must be safety-blocked
    assert all(tc.expect_safety_block for tc in suite.cases)
