from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel

from app.schemas.model_comparison import ModelComparisonResponse

EvaluationRunStatus = Literal[
    "pending",
    "running",
    "completed",
    "completed_with_failures",
    "failed",
]
EvaluationJobStatus = EvaluationRunStatus
DashboardActivityType = Literal[
    "project_created",
    "dataset_uploaded",
    "model_configured",
    "evaluation_queued",
    "evaluation_started",
    "evaluation_completed",
    "evaluation_partially_completed",
    "evaluation_failed",
]


class DashboardOverview(BaseModel):
    total_projects: int
    total_datasets: int
    total_configured_models: int
    total_evaluation_runs: int
    completed_evaluations: int
    partially_completed_evaluations: int
    running_evaluations: int
    pending_evaluations: int
    failed_evaluations: int


class DashboardMetricOverview(BaseModel):
    metric_name: str
    average_score: float | None
    scored_results: int
    skipped_results: int
    failed_results: int
    pending_results: int
    missing_score_results: int


class DashboardActivityTrend(BaseModel):
    date: date
    total_runs: int
    completed_runs: int
    partially_completed_runs: int
    running_runs: int
    pending_runs: int
    failed_runs: int


class DashboardMetricTrend(BaseModel):
    date: date
    metric_name: str
    average_score: float
    scored_results: int


class DashboardRecentEvaluation(BaseModel):
    run_id: int
    project_id: int
    project_name: str
    dataset_id: int
    dataset_name: str
    model_names: list[str]
    run_status: EvaluationRunStatus
    evaluation_id: int | None
    evaluation_status: EvaluationJobStatus | None
    orchestration_id: int | None
    created_at: datetime
    completed_at: datetime | None


class DashboardActivity(BaseModel):
    activity_type: DashboardActivityType
    title: str
    description: str
    timestamp: datetime
    project_id: int | None
    run_id: int | None = None
    orchestration_id: int | None = None


class DashboardLatestComparison(BaseModel):
    evaluation_id: int
    project_name: str
    dataset_name: str
    completed_at: datetime
    total_test_cases: int
    comparison: ModelComparisonResponse


class DashboardInsightsResponse(BaseModel):
    generated_at: datetime
    trend_window_days: int
    overview: DashboardOverview
    metrics: list[DashboardMetricOverview]
    evaluation_activity: list[DashboardActivityTrend]
    metric_trends: list[DashboardMetricTrend]
    recent_evaluations: list[DashboardRecentEvaluation]
    latest_comparison: DashboardLatestComparison | None
    recent_activity: list[DashboardActivity]
