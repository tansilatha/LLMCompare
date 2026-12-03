from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict

MetricAvailabilityStatus = Literal[
    "available",
    "not_applicable",
    "missing_data",
]
CostAvailabilityStatus = Literal[
    "available",
    "free",
    "not_applicable",
    "missing_data",
]


class ModelMetricAggregateResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    classification_status: MetricAvailabilityStatus
    classification_reason: str | None
    classification_accuracy: float | None
    classification_precision: dict[str, float | None] | None
    classification_recall: dict[str, float | None] | None
    classification_f1: dict[str, float | None] | None
    classification_labels: list[str] | None
    classification_confusion_columns: list[str | None] | None
    classification_confusion_matrix: list[list[int]] | None
    classification_total_predictions: int
    classification_valid_predictions: int
    classification_invalid_predictions: int
    execution_status: MetricAvailabilityStatus
    execution_reason: str | None
    successful_requests: int
    failed_requests: int
    pending_requests: int
    success_rate: float | None
    failure_rate: float | None
    average_latency_status: MetricAvailabilityStatus
    total_latency_status: MetricAvailabilityStatus
    latency_reason: str | None
    average_latency_ms: float | None
    total_latency_ms: float | None
    token_usage_status: MetricAvailabilityStatus
    token_usage_reason: str | None
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    cached_input_tokens: int | None
    cache_creation_input_tokens: int | None
    reasoning_tokens: int | None
    cost_status: CostAvailabilityStatus
    cost_reason: str | None
    input_cost_status: CostAvailabilityStatus
    output_cost_status: CostAvailabilityStatus
    input_cost: Decimal | None
    output_cost: Decimal | None
    cached_input_cost: Decimal | None
    cache_creation_input_cost: Decimal | None
    reasoning_cost: Decimal | None
    total_cost: Decimal | None
    average_successful_cost_status: CostAvailabilityStatus
    average_successful_cost_reason: str | None
    average_cost_per_successful_request: Decimal | None
    currency: str


class EvaluationCostTotal(BaseModel):
    currency: str
    status: CostAvailabilityStatus
    total_cost: Decimal | None
    model_count: int
