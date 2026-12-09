"""Inter-annotator agreement metrics: Cohen's kappa, Krippendorff's alpha, percent agreement."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict


class AgreementResult(BaseModel):
    """Result of inter-annotator agreement calculation."""

    model_config = ConfigDict(frozen=True)

    metric: str
    value: float
    interpretation: str
    n_items: int
    n_annotators: int


def _interpret_kappa(value: float) -> str:
    """Interpret kappa using Landis & Koch (1977) thresholds."""
    if value < 0.00:
        return "poor"
    if value <= 0.20:
        return "slight"
    if value <= 0.40:
        return "fair"
    if value <= 0.60:
        return "moderate"
    if value <= 0.80:
        return "substantial"
    return "almost_perfect"


class AgreementCalculator:
    """Calculate inter-annotator agreement metrics.

    All methods are static/pure — no state needed.
    """

    @staticmethod
    def cohens_kappa(
        annotations_a: list[int],
        annotations_b: list[int],
    ) -> AgreementResult:
        """Cohen's kappa for two annotators with categorical labels.

        kappa = (p_o - p_e) / (1 - p_e)
        where p_o = observed agreement, p_e = expected agreement by chance.

        Raises:
            ValueError: If lists have different lengths or are empty.
        """
        if len(annotations_a) != len(annotations_b):
            raise ValueError(
                f"Annotation lists must have equal length, "
                f"got {len(annotations_a)} and {len(annotations_b)}"
            )
        if len(annotations_a) == 0:
            raise ValueError("Annotation lists must not be empty")

        n = len(annotations_a)
        labels = sorted(set(annotations_a) | set(annotations_b))

        # Observed agreement
        p_o = sum(1 for a, b in zip(annotations_a, annotations_b) if a == b) / n

        # Expected agreement by chance
        p_e = 0.0
        for label in labels:
            count_a = sum(1 for x in annotations_a if x == label)
            count_b = sum(1 for x in annotations_b if x == label)
            p_e += (count_a / n) * (count_b / n)

        if abs(1.0 - p_e) < 1e-15:
            # Perfect expected agreement — kappa is undefined, treat as perfect
            kappa = 1.0 if p_o == 1.0 else 0.0
        else:
            kappa = (p_o - p_e) / (1.0 - p_e)

        return AgreementResult(
            metric="cohens_kappa",
            value=kappa,
            interpretation=_interpret_kappa(kappa),
            n_items=n,
            n_annotators=2,
        )

    @staticmethod
    def krippendorffs_alpha(
        annotations: list[list[int | float | None]],
        level: str = "nominal",
    ) -> AgreementResult:
        """Krippendorff's alpha for multiple annotators.

        Handles any number of annotators (>= 2), missing data (None values),
        and multiple measurement levels: "nominal", "ordinal", "interval", "ratio".

        Raises:
            ValueError: If fewer than 2 annotators or no overlapping annotations.
        """
        if len(annotations) < 2:
            raise ValueError("Need at least 2 annotators")

        n_items = len(annotations[0])
        for ann in annotations:
            if len(ann) != n_items:
                raise ValueError("All annotator lists must have the same length")

        # Distance function based on level
        def _distance(a: float, b: float) -> float:
            if level == "nominal":
                return 0.0 if a == b else 1.0
            if level in ("interval", "ratio"):
                return float((a - b) ** 2)
            if level == "ordinal":
                return float((a - b) ** 2)
            raise ValueError(f"Unknown level: {level}")

        # Collect value-pairs per item (only where both annotators coded)
        # Compute observed and expected disagreement
        # Using the coincidence matrix approach

        # Build all coded values per item
        items_coded: list[list[int | float]] = []
        for i in range(n_items):
            coded = [
                annotations[u][i] for u in range(len(annotations)) if annotations[u][i] is not None
            ]
            items_coded.append(coded)

        # Total number of pairable values
        total_pairs = 0.0
        observed_disagreement = 0.0
        value_counts: dict[int | float, float] = {}

        for coded in items_coded:
            m = len(coded)
            if m < 2:
                continue
            # For this item, pairs contribute 1/(m-1)
            for vi in coded:
                value_counts[vi] = value_counts.get(vi, 0.0) + 1.0
            for idx_a in range(m):
                for idx_b in range(idx_a + 1, m):
                    d = _distance(coded[idx_a], coded[idx_b])
                    weight = 2.0 / (m - 1)
                    observed_disagreement += d * weight
                    total_pairs += weight

        if total_pairs == 0.0:
            raise ValueError("No overlapping annotations found")

        d_o = observed_disagreement / total_pairs

        # Expected disagreement: across all values
        n_total = sum(value_counts.values())
        if n_total < 2:
            raise ValueError("Not enough values for expected disagreement")

        expected_disagreement = 0.0
        values = list(value_counts.keys())
        for i, vi in enumerate(values):
            for j, vj in enumerate(values):
                if i >= j and i != j:
                    continue
                if i == j:
                    continue
                d = _distance(vi, vj)
                expected_disagreement += value_counts[vi] * value_counts[vj] * d

        d_e = expected_disagreement / (n_total * (n_total - 1) / 2)

        if abs(d_e) < 1e-15:
            alpha = 1.0
        else:
            alpha = 1.0 - d_o / d_e

        return AgreementResult(
            metric="krippendorffs_alpha",
            value=alpha,
            interpretation=_interpret_kappa(alpha),  # same thresholds are conventional
            n_items=n_items,
            n_annotators=len(annotations),
        )

    @staticmethod
    def percent_agreement(
        annotations_a: list[Any],
        annotations_b: list[Any],
    ) -> AgreementResult:
        """Simple percent agreement between two annotators.

        Raises:
            ValueError: If lists have different lengths or are empty.
        """
        if len(annotations_a) != len(annotations_b):
            raise ValueError(
                f"Annotation lists must have equal length, "
                f"got {len(annotations_a)} and {len(annotations_b)}"
            )
        if len(annotations_a) == 0:
            raise ValueError("Annotation lists must not be empty")

        n = len(annotations_a)
        agree = sum(1 for a, b in zip(annotations_a, annotations_b) if a == b)
        pct = agree / n

        return AgreementResult(
            metric="percent_agreement",
            value=pct,
            interpretation=_interpret_kappa(pct),
            n_items=n,
            n_annotators=2,
        )

    @staticmethod
    def confusion_matrix(
        annotations_a: list[int],
        annotations_b: list[int],
    ) -> dict[str, Any]:
        """Build a confusion matrix between two annotators.

        Raises:
            ValueError: If lists have different lengths or are empty.
        """
        if len(annotations_a) != len(annotations_b):
            raise ValueError(
                f"Annotation lists must have equal length, "
                f"got {len(annotations_a)} and {len(annotations_b)}"
            )
        if len(annotations_a) == 0:
            raise ValueError("Annotation lists must not be empty")

        labels = sorted(set(annotations_a) | set(annotations_b))
        label_idx = {label: i for i, label in enumerate(labels)}
        n_labels = len(labels)

        matrix = [[0] * n_labels for _ in range(n_labels)]
        for a, b in zip(annotations_a, annotations_b):
            matrix[label_idx[a]][label_idx[b]] += 1

        return {
            "matrix": matrix,
            "labels": labels,
            "n_items": len(annotations_a),
        }
