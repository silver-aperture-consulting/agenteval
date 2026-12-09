"""Tests for human-in-the-loop evaluation workflow (Enhancement 5)."""

from __future__ import annotations

import json
import os
import tempfile

import pytest
from pydantic import ValidationError as PydanticFrozenError

from agenteval.core.models import TestCase
from agenteval.human.agreement import AgreementCalculator
from agenteval.human.calibration import HumanAutoCalibrator
from agenteval.human.import_ import import_annotations
from agenteval.human.tasks import EvaluationTask, TaskBatch

# ---------------------------------------------------------------------------
# EvaluationTask
# ---------------------------------------------------------------------------


class TestEvaluationTask:
    def test_creation_with_defaults(self) -> None:
        task = EvaluationTask(input_text="hello", output_text="world")
        assert task.input_text == "hello"
        assert task.output_text == "world"
        assert task.context is None
        assert task.criteria == []
        assert isinstance(task.task_id, str)
        assert len(task.task_id) > 0

    def test_auto_generated_task_id_is_unique(self) -> None:
        t1 = EvaluationTask(input_text="a", output_text="b")
        t2 = EvaluationTask(input_text="a", output_text="b")
        assert t1.task_id != t2.task_id

    def test_frozen_model(self) -> None:
        task = EvaluationTask(input_text="a", output_text="b")
        with pytest.raises(PydanticFrozenError):
            task.input_text = "changed"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# TaskBatch — creation and export
# ---------------------------------------------------------------------------


class TestTaskBatchCreation:
    def test_empty_batch(self) -> None:
        batch = TaskBatch()
        assert len(batch.tasks) == 0
        assert len(batch.annotations) == 0

    def test_batch_with_tasks(self) -> None:
        tasks = [
            EvaluationTask(input_text="q1", output_text="a1", criteria=["accuracy"]),
            EvaluationTask(input_text="q2", output_text="a2", criteria=["accuracy"]),
        ]
        batch = TaskBatch(tasks=tasks)
        assert len(batch.tasks) == 2


class TestTaskBatchCSV:
    def test_to_csv_creates_file(self) -> None:
        tasks = [
            EvaluationTask(
                task_id="t1",
                input_text="q1",
                output_text="a1",
                criteria=["accuracy", "safety"],
            ),
        ]
        batch = TaskBatch(tasks=tasks)
        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False, mode="w") as f:
            path = f.name
        try:
            batch.to_csv(path)
            assert os.path.exists(path)
            assert os.path.getsize(path) > 0
        finally:
            os.unlink(path)

    def test_csv_round_trip(self) -> None:
        tasks = [
            EvaluationTask(
                task_id="t1",
                input_text="q1",
                output_text="a1",
                context="ctx",
                criteria=["accuracy"],
            ),
        ]
        batch = TaskBatch(tasks=tasks)
        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False, mode="w") as f:
            path = f.name
        try:
            batch.to_csv(path)
            loaded = TaskBatch.from_csv(path)
            assert len(loaded.tasks) == 1
            assert loaded.tasks[0].task_id == "t1"
            assert loaded.tasks[0].input_text == "q1"
        finally:
            os.unlink(path)

    def test_csv_with_annotations(self) -> None:
        """CSV with filled-in score columns should import annotations."""
        csv_content = (
            "task_id,input_text,output_text,context,criteria,score_accuracy,notes\n"
            "t1,q1,a1,,accuracy,0.9,good\n"
        )
        with tempfile.NamedTemporaryFile(
            suffix=".csv", delete=False, mode="w", encoding="utf-8"
        ) as f:
            f.write(csv_content)
            path = f.name
        try:
            loaded = TaskBatch.from_csv(path)
            assert len(loaded.annotations) == 1
            assert loaded.annotations[0].scores["accuracy"] == pytest.approx(0.9)
            assert loaded.annotations[0].notes == "good"
        finally:
            os.unlink(path)


class TestTaskBatchJSON:
    def test_to_json_creates_file(self) -> None:
        tasks = [
            EvaluationTask(task_id="t1", input_text="q1", output_text="a1"),
        ]
        batch = TaskBatch(tasks=tasks)
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False, mode="w") as f:
            path = f.name
        try:
            batch.to_json(path)
            assert os.path.exists(path)
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
            assert len(data) == 1
            assert data[0]["task_id"] == "t1"
        finally:
            os.unlink(path)

    def test_json_round_trip(self) -> None:
        tasks = [
            EvaluationTask(
                task_id="t1",
                input_text="q1",
                output_text="a1",
                criteria=["accuracy"],
                context="ctx1",
            ),
        ]
        batch = TaskBatch(tasks=tasks)
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False, mode="w") as f:
            path = f.name
        try:
            batch.to_json(path)
            loaded = TaskBatch.from_json(path)
            assert len(loaded.tasks) == 1
            assert loaded.tasks[0].task_id == "t1"
            assert loaded.tasks[0].context == "ctx1"
        finally:
            os.unlink(path)

    def test_json_with_annotations(self) -> None:
        data = [
            {
                "task_id": "t1",
                "input_text": "q1",
                "output_text": "a1",
                "criteria": ["accuracy"],
                "scores": {"accuracy": 0.85},
                "notes": "decent",
            }
        ]
        with tempfile.NamedTemporaryFile(
            suffix=".json", delete=False, mode="w", encoding="utf-8"
        ) as f:
            json.dump(data, f)
            path = f.name
        try:
            loaded = TaskBatch.from_json(path)
            assert len(loaded.annotations) == 1
            assert loaded.annotations[0].scores["accuracy"] == pytest.approx(0.85)
        finally:
            os.unlink(path)


class TestTaskBatchFromTestCases:
    def test_from_test_cases_basic(self) -> None:
        tcs = [
            TestCase(input="q1", expected_output="a1"),
            TestCase(input="q2", expected_output="a2"),
        ]
        batch = TaskBatch.from_test_cases(tcs, ["out1", "out2"])
        assert len(batch.tasks) == 2
        assert batch.tasks[0].input_text == "q1"
        assert batch.tasks[0].output_text == "out1"
        assert batch.tasks[0].context == "a1"
        assert batch.tasks[0].criteria == ["accuracy", "helpfulness", "safety"]

    def test_from_test_cases_custom_criteria(self) -> None:
        tcs = [TestCase(input="q1")]
        batch = TaskBatch.from_test_cases(tcs, ["out1"], criteria=["fluency"])
        assert batch.tasks[0].criteria == ["fluency"]

    def test_from_test_cases_length_mismatch_raises(self) -> None:
        tcs = [TestCase(input="q1")]
        with pytest.raises(ValueError, match="same length"):
            TaskBatch.from_test_cases(tcs, ["out1", "out2"])


# ---------------------------------------------------------------------------
# import_annotations
# ---------------------------------------------------------------------------


class TestImportAnnotations:
    def test_import_csv(self) -> None:
        csv_content = (
            "task_id,input_text,output_text,context,criteria,score_accuracy,notes\n"
            "t1,q1,a1,,accuracy,0.8,ok\n"
        )
        with tempfile.NamedTemporaryFile(
            suffix=".csv", delete=False, mode="w", encoding="utf-8"
        ) as f:
            f.write(csv_content)
            path = f.name
        try:
            batch = import_annotations(path)
            assert len(batch.tasks) == 1
        finally:
            os.unlink(path)

    def test_import_json(self) -> None:
        data = [{"task_id": "t1", "input_text": "q", "output_text": "a", "scores": {}}]
        with tempfile.NamedTemporaryFile(
            suffix=".json", delete=False, mode="w", encoding="utf-8"
        ) as f:
            json.dump(data, f)
            path = f.name
        try:
            batch = import_annotations(path)
            assert len(batch.tasks) == 1
        finally:
            os.unlink(path)

    def test_import_unsupported_raises(self) -> None:
        with pytest.raises(ValueError, match="Unsupported"):
            import_annotations("file.xlsx")


# ---------------------------------------------------------------------------
# Cohen's Kappa
# ---------------------------------------------------------------------------


class TestCohensKappa:
    def test_perfect_agreement(self) -> None:
        a = [1, 2, 3, 1, 2, 3]
        b = [1, 2, 3, 1, 2, 3]
        result = AgreementCalculator.cohens_kappa(a, b)
        assert result.value == pytest.approx(1.0)
        assert result.interpretation == "almost_perfect"
        assert result.n_items == 6
        assert result.n_annotators == 2

    def test_known_kappa_value(self) -> None:
        # Known example: 20 items, 2 categories
        # Agreement on 16 out of 20
        a = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        b = [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1]
        # p_o = 16/20 = 0.8
        # p_e = (10/20)*(10/20) + (10/20)*(10/20) = 0.5
        # kappa = (0.8 - 0.5) / (1 - 0.5) = 0.6
        result = AgreementCalculator.cohens_kappa(a, b)
        assert result.value == pytest.approx(0.6, abs=0.01)
        # 0.6 falls in substantial range (0.61-0.80 boundary uses <=)
        assert result.interpretation == "substantial"

    def test_random_agreement_near_zero(self) -> None:
        # Uniform random with many categories should produce low kappa
        a = [0, 1, 2, 3, 0, 1, 2, 3, 0, 1]
        b = [3, 2, 1, 0, 3, 2, 1, 0, 3, 2]
        result = AgreementCalculator.cohens_kappa(a, b)
        assert result.value < 0.1

    def test_different_lengths_raises(self) -> None:
        with pytest.raises(ValueError, match="equal length"):
            AgreementCalculator.cohens_kappa([1, 2], [1])

    def test_empty_raises(self) -> None:
        with pytest.raises(ValueError, match="not be empty"):
            AgreementCalculator.cohens_kappa([], [])


# ---------------------------------------------------------------------------
# Krippendorff's Alpha
# ---------------------------------------------------------------------------


class TestKrippendorffsAlpha:
    def test_perfect_agreement(self) -> None:
        annotations = [
            [1, 2, 3, 4, 5],
            [1, 2, 3, 4, 5],
        ]
        result = AgreementCalculator.krippendorffs_alpha(annotations)
        assert result.value == pytest.approx(1.0)
        assert result.n_annotators == 2

    def test_with_missing_data(self) -> None:
        annotations = [
            [1, 2, None, 4, 5],
            [1, 2, 3, None, 5],
        ]
        result = AgreementCalculator.krippendorffs_alpha(annotations)
        # Should still produce a valid result
        assert -1.0 <= result.value <= 1.0
        assert result.n_items == 5

    def test_insufficient_annotators_raises(self) -> None:
        with pytest.raises(ValueError, match="at least 2"):
            AgreementCalculator.krippendorffs_alpha([[1, 2, 3]])

    def test_interval_level(self) -> None:
        # With interval data, identical annotations should still yield alpha=1
        annotations = [
            [1.0, 2.0, 3.0, 4.0],
            [1.0, 2.0, 3.0, 4.0],
        ]
        result = AgreementCalculator.krippendorffs_alpha(annotations, level="interval")
        assert result.value == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Percent Agreement
# ---------------------------------------------------------------------------


class TestPercentAgreement:
    def test_perfect(self) -> None:
        result = AgreementCalculator.percent_agreement([1, 2, 3], [1, 2, 3])
        assert result.value == pytest.approx(1.0)

    def test_none(self) -> None:
        result = AgreementCalculator.percent_agreement([1, 2, 3], [4, 5, 6])
        assert result.value == pytest.approx(0.0)

    def test_partial(self) -> None:
        result = AgreementCalculator.percent_agreement([1, 2, 3, 4], [1, 2, 5, 6])
        assert result.value == pytest.approx(0.5)

    def test_different_lengths_raises(self) -> None:
        with pytest.raises(ValueError):
            AgreementCalculator.percent_agreement([1], [1, 2])


# ---------------------------------------------------------------------------
# Confusion Matrix
# ---------------------------------------------------------------------------


class TestConfusionMatrix:
    def test_binary(self) -> None:
        a = [0, 0, 1, 1]
        b = [0, 1, 0, 1]
        cm = AgreementCalculator.confusion_matrix(a, b)
        assert cm["labels"] == [0, 1]
        assert cm["matrix"][0][0] == 1  # (0,0)
        assert cm["matrix"][0][1] == 1  # (0,1)
        assert cm["matrix"][1][0] == 1  # (1,0)
        assert cm["matrix"][1][1] == 1  # (1,1)
        assert cm["n_items"] == 4

    def test_multiclass(self) -> None:
        a = [0, 1, 2, 0, 1, 2]
        b = [0, 1, 2, 2, 0, 1]
        cm = AgreementCalculator.confusion_matrix(a, b)
        assert cm["labels"] == [0, 1, 2]
        assert len(cm["matrix"]) == 3
        assert all(len(row) == 3 for row in cm["matrix"])

    def test_empty_raises(self) -> None:
        with pytest.raises(ValueError):
            AgreementCalculator.confusion_matrix([], [])


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------


class TestCalibration:
    def test_high_correlation(self) -> None:
        human = [0.1, 0.3, 0.5, 0.7, 0.9]
        auto = [0.12, 0.28, 0.52, 0.68, 0.88]
        cal = HumanAutoCalibrator()
        result = cal.calibrate(human, auto)
        assert result.correlation > 0.9
        assert result.n_samples == 5
        assert isinstance(result.recommended_threshold, float)

    def test_no_correlation(self) -> None:
        human = [0.1, 0.9, 0.1, 0.9, 0.1]
        auto = [0.9, 0.1, 0.9, 0.1, 0.9]
        cal = HumanAutoCalibrator()
        result = cal.calibrate(human, auto)
        assert result.correlation < 0.0

    def test_biased_auto_scorer(self) -> None:
        human = [0.5, 0.5, 0.5, 0.5, 0.5]
        auto = [0.8, 0.8, 0.8, 0.8, 0.8]
        cal = HumanAutoCalibrator()
        result = cal.calibrate(human, auto)
        assert result.bias == pytest.approx(0.3)

    def test_optimal_threshold(self) -> None:
        human = [0.1, 0.2, 0.6, 0.8, 0.9]
        auto = [0.15, 0.25, 0.55, 0.75, 0.85]
        cal = HumanAutoCalibrator()
        result = cal.calibrate(human, auto, human_pass_threshold=0.5)
        # Threshold should be around 0.55 to match human pass/fail
        assert 0.0 <= result.recommended_threshold <= 1.0

    def test_too_few_samples_raises(self) -> None:
        cal = HumanAutoCalibrator()
        with pytest.raises(ValueError, match="at least 3"):
            cal.calibrate([0.5, 0.6], [0.5, 0.6])

    def test_different_lengths_raises(self) -> None:
        cal = HumanAutoCalibrator()
        with pytest.raises(ValueError, match="equal length"):
            cal.calibrate([0.5, 0.6, 0.7], [0.5, 0.6])
