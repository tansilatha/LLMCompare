from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict

EvaluationJobStatus = Literal[
    "pending",
    "running",
    "completed",
    "completed_with_failures",
    "failed",
]
ResponseEvaluationStatus = EvaluationJobStatus
MetricResultStatus = Literal[
    "pending",
    "completed",
    "skipped",
    "not_applicable",
    "missing_data",
    "failed",
]


class EvaluationJobResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    evaluation_run_id: int
    status: EvaluationJobStatus
    total_responses: int
    processed_responses: int
    failed_responses: int
    created_at: datetime
    started_at: datetime | None
    completed_at: datetime | None


class MetricResultResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    metric_name: str
    score: float | None
    status: MetricResultStatus
    reason: str | None
    error_code: str | None
    error_message: str | None
    created_at: datetime
    started_at: datetime | None
    completed_at: datetime | None


class ResponseEvaluationResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    evaluation_job_id: int
    execution_result_id: int
    status: ResponseEvaluationStatus
    created_at: datetime
    started_at: datetime | None
    completed_at: datetime | None
    metric_results: list[MetricResultResponse]


class MetricAggregate(BaseModel):
    metric_name: str
    average_score: float | None
    scored_responses: int
    skipped_responses: int
    not_applicable_responses: int
    missing_data_responses: int
    failed_responses: int
    pending_responses: int


class EvaluationSummaryResponse(BaseModel):
    evaluation_id: int
    metrics: list[MetricAggregate]


class EvaluationMetricCatalogItem(BaseModel):
    name: str
    label: str
    description: str
