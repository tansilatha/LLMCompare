from decimal import Decimal
from typing import Literal

from pydantic import BaseModel

from app.schemas.model_metric_aggregate import (
    EvaluationCostTotal,
    ModelMetricAggregateResponse,
)

ComparisonStatus = Literal["ready", "partial", "no_scores"]
TerminalEvaluationStatus = Literal[
    "completed",
    "completed_with_failures",
    "failed",
]
MetricScoreStatus = Literal[
    "completed",
    "skipped",
    "not_applicable",
    "missing_data",
    "failed",
    "pending",
    "not_evaluated",
]
ModelExecutionResultStatus = Literal[
    "pending",
    "running",
    "succeeded",
    "failed",
    "missing",
]


class MetricComparisonStats(BaseModel):
    average_score: float | None
    scored_responses: int
    skipped_results: int
    not_applicable_results: int
    missing_data_results: int
    failed_results: int
    pending_or_missing_results: int


class ResponseEvaluationCounts(BaseModel):
    total: int
    completed: int
    partial: int
    failed: int
    pending: int


class ModelComparison(BaseModel):
    model_execution_id: int
    model_config_id_snapshot: int
    model_name: str
    model_identifier: str
    planned_test_cases: int
    successful_generations: int
    failed_generations: int
    pending_generations: int
    responses_in_job: int
    responses_with_scores: int
    response_evaluations: ResponseEvaluationCounts
    metrics: dict[str, MetricComparisonStats]
    aggregates: ModelMetricAggregateResponse | None


class MetricWinner(BaseModel):
    model_execution_ids: list[int]
    score: float | None


class ComparisonTotals(BaseModel):
    planned_model_responses: int
    successful_generations: int
    failed_generations: int
    pending_generations: int
    responses_in_job: int
    responses_with_scores: int
    scored_metric_results: int
    skipped_metric_results: int
    not_applicable_metric_results: int
    missing_data_metric_results: int
    failed_metric_results: int
    pending_or_missing_metric_results: int


class ModelComparisonResponse(BaseModel):
    evaluation_id: int
    evaluation_run_id: int
    evaluation_status: TerminalEvaluationStatus
    comparison_status: ComparisonStatus
    totals: ComparisonTotals
    models: list[ModelComparison]
    evaluation_costs: list[EvaluationCostTotal]
    best_by_metric: dict[str, MetricWinner]
    overall_winner: None = None


class TestCaseMetricResult(BaseModel):
    metric_name: str
    status: MetricScoreStatus
    score: float | None
    reason: str | None
    error_code: str | None
    error_message: str | None


class TestCaseModelResult(BaseModel):
    model_execution_id: int
    model_config_id_snapshot: int
    model_name: str
    model_identifier: str
    execution_result_id: int | None
    execution_status: ModelExecutionResultStatus
    actual_output: str | None
    error_code: str | None
    error_message: str | None
    input_cost: Decimal | None
    output_cost: Decimal | None
    provider_reported_cost: Decimal | None
    request_cost: Decimal | None
    cost_currency: str | None
    cost_status: str
    cost_source: str | None
    cost_reason: str | None
    response_evaluation_status: str | None
    metrics: list[TestCaseMetricResult]


class TestCaseComparison(BaseModel):
    test_case_id: int
    input: str | None
    expected_output: str | None
    models: list[TestCaseModelResult]
    best_by_metric: dict[str, MetricWinner]


class TestCaseComparisonPage(BaseModel):
    evaluation_id: int
    evaluation_run_id: int
    metric_name: str | None
    total_test_cases: int
    limit: int
    offset: int
    items: list[TestCaseComparison]
