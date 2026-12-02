from dataclasses import dataclass
from statistics import mean
from typing import Literal


MetricAvailability = Literal["available", "not_applicable", "missing_data"]


@dataclass(frozen=True)
class ClassificationMetrics:
    status: MetricAvailability
    labels: tuple[str, ...]
    predicted_labels: tuple[str | None, ...]
    confusion_matrix: tuple[tuple[int, ...], ...]
    accuracy: float | None
    precision: dict[str, float | None]
    recall: dict[str, float | None]
    f1: dict[str, float | None]
    total_predictions: int
    valid_predictions: int
    invalid_predictions: int
    reason: str | None = None


def normalize_label(value: str) -> str:
    return value.strip().casefold()


def calculate_classification_metrics(
    task_type: str | None,
    positive_label: str | None,
    cases: list[tuple[str | None, str | None]],
) -> ClassificationMetrics:
    if task_type != "classification":
        return _unavailable("not_applicable", "Dataset is not a classification task.")
    if not cases:
        return _unavailable("missing_data", "No classification cases are available.")
    if any(expected is None or not normalize_label(expected) for expected, _ in cases):
        return _unavailable(
            "missing_data",
            "Every classification case requires a ground-truth label.",
        )

    labels = tuple(sorted({normalize_label(expected or "") for expected, _ in cases}))
    normalized_positive = (
        normalize_label(positive_label) if positive_label is not None else ""
    )
    expected_labels = [normalize_label(expected or "") for expected, _ in cases]
    predicted_labels = tuple(
        normalized
        if (normalized := normalize_label(prediction or "")) in labels
        else None
        for _, prediction in cases
    )

    confusion_matrix = [[0 for _ in range(len(labels) + 1)] for _ in labels]
    for expected, predicted in zip(expected_labels, predicted_labels):
        confusion_matrix[labels.index(expected)][
            labels.index(predicted) if predicted is not None else len(labels)
        ] += 1

    correct = sum(
        expected == predicted
        for expected, predicted in zip(expected_labels, predicted_labels)
    )
    total = len(cases)
    accuracy = correct / total
    supports = {
        label: expected_labels.count(label)
        for label in labels
    }
    per_label: dict[str, dict[str, float]] = {}
    for label in labels:
        true_positive = sum(
            expected == label and predicted == label
            for expected, predicted in zip(expected_labels, predicted_labels)
        )
        false_positive = sum(
            expected != label and predicted == label
            for expected, predicted in zip(expected_labels, predicted_labels)
        )
        false_negative = sum(
            expected == label and predicted != label
            for expected, predicted in zip(expected_labels, predicted_labels)
        )
        precision = _ratio(true_positive, true_positive + false_positive)
        recall = _ratio(true_positive, true_positive + false_negative)
        per_label[label] = {
            "precision": precision,
            "recall": recall,
            "f1": _ratio(
                2 * precision * recall,
                precision + recall,
            ),
        }

    total_true_positive = sum(
        supports[label] * per_label[label]["recall"]
        for label in labels
    )
    wrong_predictions = total - correct
    micro_precision = _ratio(
        total_true_positive,
        total_true_positive + wrong_predictions,
    )
    micro_recall = _ratio(total_true_positive, total)
    micro_f1 = _ratio(
        2 * micro_precision * micro_recall,
        micro_precision + micro_recall,
    )
    macro = {
        metric: mean(per_label[label][metric] for label in labels)
        for metric in ("precision", "recall", "f1")
    }
    weighted = {
        metric: sum(
            supports[label] * per_label[label][metric]
            for label in labels
        )
        / total
        for metric in ("precision", "recall", "f1")
    }
    binary = {metric: None for metric in ("precision", "recall", "f1")}
    if len(labels) == 2 and normalized_positive in labels:
        true_positive = sum(
            expected == normalized_positive and predicted == normalized_positive
            for expected, predicted in zip(expected_labels, predicted_labels)
        )
        false_positive = sum(
            expected != normalized_positive
            and (
                predicted == normalized_positive
                or predicted is None
            )
            for expected, predicted in zip(expected_labels, predicted_labels)
        )
        false_negative = sum(
            expected == normalized_positive and predicted != normalized_positive
            for expected, predicted in zip(expected_labels, predicted_labels)
        )
        binary_precision = _ratio(
            true_positive,
            true_positive + false_positive,
        )
        binary_recall = _ratio(
            true_positive,
            true_positive + false_negative,
        )
        binary.update(
            {
                "precision": binary_precision,
                "recall": binary_recall,
                "f1": _ratio(
                    2 * binary_precision * binary_recall,
                    binary_precision + binary_recall,
                ),
            }
        )

    return ClassificationMetrics(
        status="available",
        labels=labels,
        predicted_labels=predicted_labels,
        confusion_matrix=tuple(tuple(row) for row in confusion_matrix),
        accuracy=accuracy,
        precision={
            "binary": binary["precision"],
            "micro": micro_precision,
            "macro": macro["precision"],
            "weighted": weighted["precision"],
        },
        recall={
            "binary": binary["recall"],
            "micro": micro_recall,
            "macro": macro["recall"],
            "weighted": weighted["recall"],
        },
        f1={
            "binary": binary["f1"],
            "micro": micro_f1,
            "macro": macro["f1"],
            "weighted": weighted["f1"],
        },
        total_predictions=total,
        valid_predictions=sum(prediction is not None for prediction in predicted_labels),
        invalid_predictions=sum(prediction is None for prediction in predicted_labels),
        reason=(
            None
            if len(labels) == 2 and normalized_positive in labels
            else (
                "Binary averages require exactly two labels and a configured "
                "positive label."
            )
        ),
    )


def _ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def _unavailable(status: MetricAvailability, reason: str) -> ClassificationMetrics:
    return ClassificationMetrics(
        status=status,
        labels=(),
        predicted_labels=(),
        confusion_matrix=(),
        accuracy=None,
        precision={"binary": None, "micro": None, "macro": None, "weighted": None},
        recall={"binary": None, "micro": None, "macro": None, "weighted": None},
        f1={"binary": None, "micro": None, "macro": None, "weighted": None},
        total_predictions=0,
        valid_predictions=0,
        invalid_predictions=0,
        reason=reason,
    )
