from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class EvaluationMetric:
    name: str
    label: str
    description: str
    required_dataset_fields: tuple[str, ...]


SUPPORTED_EVALUATION_METRICS = (
    EvaluationMetric(
        name="answer_relevancy",
        label="Answer Relevancy",
        description="Checks whether the response directly addresses the input.",
        required_dataset_fields=("input",),
    ),
    EvaluationMetric(
        name="correctness",
        label="Correctness",
        description="Checks the response for correctness against the expected output.",
        required_dataset_fields=("expected_output",),
    ),
    EvaluationMetric(
        name="completeness",
        label="Completeness",
        description="Checks whether the response covers important expected information.",
        required_dataset_fields=("expected_output",),
    ),
    EvaluationMetric(
        name="faithfulness",
        label="Faithfulness",
        description="Checks whether claims in the response are grounded in context.",
        required_dataset_fields=("context",),
    ),
    EvaluationMetric(
        name="hallucination_detection",
        label="Hallucination Detection",
        description="Checks for claims that are unsupported by the supplied context.",
        required_dataset_fields=("context",),
    ),
    EvaluationMetric(
        name="contextual_recall",
        label="Contextual Recall",
        description="Checks whether the response uses relevant context needed by the expected answer.",
        required_dataset_fields=("context", "expected_output"),
    ),
)

SUPPORTED_METRIC_NAMES = tuple(
    metric.name for metric in SUPPORTED_EVALUATION_METRICS
)
SUPPORTED_METRICS_BY_NAME = {
    metric.name: metric for metric in SUPPORTED_EVALUATION_METRICS
}
LEGACY_METRIC_NAMES = (*SUPPORTED_METRIC_NAMES, "contextual_precision")
WINNER_METRIC_NAMES = ("answer_relevancy", "correctness")


def metric_names_for_run(
    metric_names: Sequence[str] | None,
    *,
    include_legacy: bool = False,
) -> tuple[str, ...]:
    if metric_names is not None:
        return tuple(metric_names)
    if include_legacy:
        return LEGACY_METRIC_NAMES
    return SUPPORTED_METRIC_NAMES
