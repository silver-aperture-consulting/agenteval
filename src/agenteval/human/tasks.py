"""EvaluationTask and TaskBatch models for human annotation workflows."""

from __future__ import annotations

import csv
import json
import uuid
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from agenteval.core.models import TestCase


class EvaluationTask(BaseModel):
    """A single task for human evaluation."""

    model_config = ConfigDict(frozen=True)

    task_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    input_text: str
    output_text: str
    context: str | None = None
    criteria: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class Annotation(BaseModel):
    """A human annotation for an evaluation task."""

    model_config = ConfigDict(frozen=True)

    task_id: str
    annotator_id: str
    scores: dict[str, float]  # criterion -> score (0-1)
    notes: str = ""
    timestamp: float | None = None


class TaskBatch(BaseModel):
    """A batch of evaluation tasks for export and annotation."""

    tasks: list[EvaluationTask] = Field(default_factory=list)
    annotations: list[Annotation] = Field(default_factory=list)

    def to_csv(self, path: str) -> None:
        """Export tasks to CSV for annotation.

        CSV columns: task_id, input_text, output_text, context,
        criteria (comma-separated), plus empty columns for each criterion
        score and a notes column.
        """
        all_criteria: list[str] = []
        for task in self.tasks:
            for c in task.criteria:
                if c not in all_criteria:
                    all_criteria.append(c)

        fieldnames = ["task_id", "input_text", "output_text", "context", "criteria"]
        score_columns = [f"score_{c}" for c in all_criteria]
        fieldnames.extend(score_columns)
        fieldnames.append("notes")

        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for task in self.tasks:
                row: dict[str, str] = {
                    "task_id": task.task_id,
                    "input_text": task.input_text,
                    "output_text": task.output_text,
                    "context": task.context or "",
                    "criteria": ",".join(task.criteria),
                    "notes": "",
                }
                for c in all_criteria:
                    row[f"score_{c}"] = ""
                writer.writerow(row)

    def to_json(self, path: str) -> None:
        """Export tasks to JSON for annotation."""
        data = []
        for task in self.tasks:
            entry: dict[str, Any] = {
                "task_id": task.task_id,
                "input_text": task.input_text,
                "output_text": task.output_text,
                "context": task.context,
                "criteria": task.criteria,
                "scores": {},
                "notes": "",
            }
            data.append(entry)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def from_csv(cls, path: str) -> TaskBatch:
        """Import completed annotations from CSV."""
        tasks: list[EvaluationTask] = []
        annotations: list[Annotation] = []

        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                criteria_str = row.get("criteria", "")
                criteria = [c.strip() for c in criteria_str.split(",") if c.strip()]

                task = EvaluationTask(
                    task_id=row["task_id"],
                    input_text=row["input_text"],
                    output_text=row["output_text"],
                    context=row.get("context") or None,
                    criteria=criteria,
                )
                tasks.append(task)

                # Check for score columns
                scores: dict[str, float] = {}
                for c in criteria:
                    score_val = row.get(f"score_{c}", "")
                    if score_val and score_val.strip():
                        scores[c] = float(score_val)

                notes = row.get("notes", "")
                if scores:
                    ann = Annotation(
                        task_id=row["task_id"],
                        annotator_id="csv_import",
                        scores=scores,
                        notes=notes or "",
                    )
                    annotations.append(ann)

        return cls(tasks=tasks, annotations=annotations)

    @classmethod
    def from_json(cls, path: str) -> TaskBatch:
        """Import completed annotations from JSON."""
        with open(path, encoding="utf-8") as f:
            data = json.load(f)

        tasks: list[EvaluationTask] = []
        annotations: list[Annotation] = []

        for entry in data:
            task = EvaluationTask(
                task_id=entry["task_id"],
                input_text=entry["input_text"],
                output_text=entry["output_text"],
                context=entry.get("context"),
                criteria=entry.get("criteria", []),
            )
            tasks.append(task)

            scores = entry.get("scores", {})
            # Convert score values to float for any non-empty entries
            float_scores = {k: float(v) for k, v in scores.items() if v is not None and v != ""}
            notes = entry.get("notes", "")
            if float_scores:
                ann = Annotation(
                    task_id=entry["task_id"],
                    annotator_id=entry.get("annotator_id", "json_import"),
                    scores=float_scores,
                    notes=notes,
                )
                annotations.append(ann)

        return cls(tasks=tasks, annotations=annotations)

    @classmethod
    def from_test_cases(
        cls,
        test_cases: list[TestCase],
        agent_outputs: list[str],
        criteria: list[str] | None = None,
    ) -> TaskBatch:
        """Create a TaskBatch from TestCase/output pairs.

        Args:
            test_cases: The test cases that were evaluated.
            agent_outputs: The agent's output for each test case (same order).
            criteria: Evaluation criteria. Defaults to ["accuracy", "helpfulness", "safety"].
        """
        if len(test_cases) != len(agent_outputs):
            raise ValueError(
                f"test_cases ({len(test_cases)}) and agent_outputs ({len(agent_outputs)}) "
                "must have the same length"
            )
        if criteria is None:
            criteria = ["accuracy", "helpfulness", "safety"]

        tasks = []
        for tc, output in zip(test_cases, agent_outputs):
            task = EvaluationTask(
                input_text=tc.input,
                output_text=output,
                context=tc.expected_output,
                criteria=criteria,
                metadata=tc.metadata,
            )
            tasks.append(task)

        return cls(tasks=tasks)
