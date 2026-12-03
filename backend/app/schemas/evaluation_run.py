from datetime import datetime
from decimal import Decimal
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.evaluation_metrics import SUPPORTED_METRIC_NAMES

RunStatus = Literal[
    "pending",
    "running",
    "completed",
    "completed_with_failures",
    "failed",
]
ModelExecutionStatus = RunStatus
ExecutionResultStatus = Literal["pending", "running", "succeeded", "failed"]


class EvaluationRunCreate(BaseModel):
    dataset_id: int = Field(gt=0)
    model_config_ids: list[int] = Field(min_length=1)
    metric_names: list[str] = Field(
        default_factory=lambda: list(SUPPORTED_METRIC_NAMES)
    )

    @field_validator("model_config_ids")
    @classmethod
    def validate_model_config_ids(cls, value: list[int]) -> list[int]:
        if any(model_config_id <= 0 for model_config_id in value):
            raise ValueError("Model configuration IDs must be positive integers.")
        if len(value) != len(set(value)):
            raise ValueError("Model configuration IDs must not contain duplicates.")
        return value

    @field_validator("metric_names")
    @classmethod
    def validate_metric_names(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("Select at least one evaluation metric.")
        if len(value) != len(set(value)):
            raise ValueError("Duplicate metric names are not allowed.")
        unsupported = [
            name for name in value if name not in SUPPORTED_METRIC_NAMES
        ]
        if unsupported:
            supported = ", ".join(SUPPORTED_METRIC_NAMES)
            raise ValueError(
                f"Unsupported metric name(s): {', '.join(unsupported)}. "
                f"Supported metrics are: {supported}."
            )
        return value


class ModelExecutionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    evaluation_run_id: int
    model_config_id: int | None
    model_config_id_snapshot: int
    model_name_snapshot: str
    provider_snapshot: str
    model_identifier_snapshot: str
    pricing_source_snapshot: str | None
    pricing_snapshot: dict[str, Any] | None
    status: ModelExecutionStatus
    total_test_cases: int
    completed_executions: int
    failed_executions: int
    started_at: datetime | None
    completed_at: datetime | None
    created_at: datetime


class EvaluationRunSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    project_id: int
    dataset_id: int
    metric_names: list[str] | None = None
    status: RunStatus
    total_test_cases: int
    total_models: int
    total_executions: int
    completed_executions: int
    failed_executions: int
    created_at: datetime
    started_at: datetime | None
    completed_at: datetime | None


class EvaluationRunResponse(EvaluationRunSummary):
    model_executions: list[ModelExecutionResponse]


class ExecutionResultResponse(BaseModel):
    id: int
    evaluation_run_id: int
    model_execution_id: int
    model_config_id: int | None
    model_config_id_snapshot: int
    test_case_id: int
    model_identifier: str
    input: str
    expected_output: str | None
    actual_output: str | None
    input_tokens: int | None
    output_tokens: int | None
    total_tokens: int | None
    cached_input_tokens: int | None
    cache_creation_input_tokens: int | None
    reasoning_tokens: int | None
    provider_reported_cost: Decimal | None
    input_cost: Decimal | None
    output_cost: Decimal | None
    cached_input_cost: Decimal | None
    cache_creation_input_cost: Decimal | None
    reasoning_cost: Decimal | None
    request_cost: Decimal | None
    cost_currency: str | None
    cost_status: str
    cost_source: str | None
    cost_reason: str | None
    duration_ms: float | None
    status: ExecutionResultStatus
    error_code: str | None
    error_message: str | None
    created_at: datetime
    started_at: datetime | None
    completed_at: datetime | None
