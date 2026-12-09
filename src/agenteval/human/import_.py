"""Import human annotations from CSV/JSON files."""

from __future__ import annotations

from agenteval.human.tasks import TaskBatch


def import_annotations(path: str) -> TaskBatch:
    """Import annotations from a file, auto-detecting format by extension.

    Supports .csv and .json files.

    Args:
        path: Path to the annotation file.

    Returns:
        A TaskBatch with tasks and any annotations found.

    Raises:
        ValueError: If the file extension is not supported.
    """
    lower = path.lower()
    if lower.endswith(".csv"):
        return TaskBatch.from_csv(path)
    if lower.endswith(".json"):
        return TaskBatch.from_json(path)
    raise ValueError(f"Unsupported file extension for {path!r}. Supported: .csv, .json")
