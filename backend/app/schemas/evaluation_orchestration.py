from datetime import datetime
from typing import Literal

from pydantic import BaseModel

from app.schemas.evaluation import EvaluationJobResponse
from app.schemas.evaluation_run import EvaluationRunResponse
from app.schemas.model_comparison import ModelComparisonResponse

OrchestrationStatus = Literal[
    "pending",
    "running",
    "evaluation_running",
    "completed",
    "partially_completed",
    "failed",
]
OrchestrationStage = Literal[
    "pending",
    "execution",
    "evaluation",
    "completed",
    "failed",
]


class OrchestrationProgress(BaseModel):
    total_models: int
    completed_models: int
    failed_models: int
    total_execution_cases: int
    completed_execution_cases: int
    failed_execution_cases: int
    execution_progress_percent: float
    total_evaluation_responses: int
    completed_evaluation_responses: int
    failed_evaluation_responses: int
    failed_metrics: int
    evaluation_progress_percent: float
    overall_progress_percent: float


class EvaluationOrchestrationResponse(BaseModel):
    id: int
    evaluation_run_id: int
    evaluation_job_id: int | None
    status: OrchestrationStatus
    current_stage: OrchestrationStage
    error_code: str | None
    error_message: str | None
    created_at: datetime
    started_at: datetime | None
    completed_at: datetime | None
    progress: OrchestrationProgress


class EvaluationOrchestrationResults(BaseModel):
    orchestration: EvaluationOrchestrationResponse
    evaluation_run: EvaluationRunResponse
    evaluation_job: EvaluationJobResponse | None
    comparison: ModelComparisonResponse | None
