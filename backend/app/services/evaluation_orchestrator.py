import logging
from collections import Counter
from collections.abc import Callable
from datetime import datetime, timezone
from threading import Lock
from typing import Protocol

from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, selectinload

from app.database import SessionLocal
from app.models import (
    EvaluationJob,
    EvaluationOrchestration,
    EvaluationRun,
    ExecutionResult,
    MetricResult,
    ModelExecution,
    ResponseEvaluation,
)
from app.schemas.evaluation import EvaluationJobResponse
from app.schemas.evaluation_orchestration import (
    EvaluationOrchestrationResponse,
    EvaluationOrchestrationResults,
    OrchestrationProgress,
    OrchestrationStage,
    OrchestrationStatus,
)
from app.schemas.evaluation_run import EvaluationRunResponse
from app.services.evaluation_engine import EvaluationEngine
from app.services.model_comparison import ModelComparisonService
from app.services.model_runner import ModelRunner

logger = logging.getLogger(__name__)

TERMINAL_ORCHESTRATION_STATUSES = {
    "completed",
    "partially_completed",
    "failed",
}
TERMINAL_EXECUTION_STATUSES = {"succeeded", "failed"}
TERMINAL_RESPONSE_STATUSES = {
    "completed",
    "completed_with_failures",
    "failed",
}


class ModelRunnerStage(Protocol):
    def execute_run(self, run_id: int) -> None: ...


class EvaluationEngineStage(Protocol):
    @property
    def judge_configured(self) -> bool: ...

    def create_job(
        self,
        db: Session,
        run_id: int,
    ) -> EvaluationJob | None: ...

    def execute_job(self, job_id: int) -> None: ...


def _orchestration_status(value: str) -> OrchestrationStatus:
    if value == "pending":
        return "pending"
    if value == "running":
        return "running"
    if value == "evaluation_running":
        return "evaluation_running"
    if value == "completed":
        return "completed"
    if value == "partially_completed":
        return "partially_completed"
    if value == "failed":
        return "failed"
    raise ValueError(f"Unsupported orchestration status: {value}")


def _orchestration_stage(value: str) -> OrchestrationStage:
    if value == "pending":
        return "pending"
    if value == "execution":
        return "execution"
    if value == "evaluation":
        return "evaluation"
    if value == "completed":
        return "completed"
    if value == "failed":
        return "failed"
    raise ValueError(f"Unsupported orchestration stage: {value}")


class EvaluationOrchestrator:
    _workflow_lock = Lock()

    def __init__(
        self,
        session_factory: Callable[[], Session] = SessionLocal,
        model_runner: ModelRunnerStage | None = None,
        evaluation_engine: EvaluationEngineStage | None = None,
        comparison_service: ModelComparisonService | None = None,
    ) -> None:
        self._session_factory = session_factory
        self._model_runner = model_runner or ModelRunner(session_factory)
        self._evaluation_engine = evaluation_engine or EvaluationEngine(
            session_factory
        )
        self._comparison_service = (
            comparison_service or ModelComparisonService()
        )

    @property
    def judge_configured(self) -> bool:
        return self._evaluation_engine.judge_configured

    def execute_workflow(self, orchestration_id: int) -> None:
        with self._workflow_lock:
            try:
                self._execute_workflow(orchestration_id)
            except Exception as exc:
                logger.error(
                    "Evaluation orchestration failed: orchestration_id=%s "
                    "exception_type=%s",
                    orchestration_id,
                    type(exc).__name__,
                )
                try:
                    self._mark_failed(orchestration_id)
                except SQLAlchemyError as persistence_error:
                    logger.error(
                        "Could not persist orchestration failure: "
                        "orchestration_id=%s exception_type=%s",
                        orchestration_id,
                        type(persistence_error).__name__,
                    )

    def _execute_workflow(self, orchestration_id: int) -> None:
        with self._session_factory() as db:
            orchestration = db.get(
                EvaluationOrchestration,
                orchestration_id,
            )
            if orchestration is None:
                raise LookupError(
                    f"Orchestration {orchestration_id} was not found."
                )
            if orchestration.status != "pending":
                return

            orchestration.status = "running"
            orchestration.current_stage = "execution"
            orchestration.started_at = datetime.now(timezone.utc)
            run_id = orchestration.evaluation_run_id
            db.commit()

        self._model_runner.execute_run(run_id)

        with self._session_factory() as db:
            orchestration = db.get(
                EvaluationOrchestration,
                orchestration_id,
            )
            run = db.get(EvaluationRun, run_id)
            if orchestration is None or run is None:
                raise LookupError("Orchestration or evaluation run was not found.")

            job = self._evaluation_engine.create_job(db, run_id)
            if job is None:
                orchestration.status = "failed"
                orchestration.current_stage = "failed"
                orchestration.error_code = "no_successful_responses"
                orchestration.error_message = (
                    "No generated responses were available for evaluation."
                )
                orchestration.completed_at = datetime.now(timezone.utc)
                db.commit()
                return

            evaluation_job_id = job.id
            orchestration.evaluation_job_id = evaluation_job_id
            orchestration.status = "evaluation_running"
            orchestration.current_stage = "evaluation"
            db.commit()

        self._evaluation_engine.execute_job(evaluation_job_id)

        with self._session_factory() as db:
            orchestration = db.get(
                EvaluationOrchestration,
                orchestration_id,
            )
            run = db.get(EvaluationRun, run_id)
            evaluation_job = db.get(EvaluationJob, evaluation_job_id)
            if orchestration is None or run is None or evaluation_job is None:
                raise LookupError(
                    "Orchestration, run, or evaluation job was not found."
                )

            orchestration.status = (
                "completed"
                if run.status == "completed"
                and evaluation_job.status == "completed"
                else "partially_completed"
            )
            orchestration.current_stage = "completed"
            orchestration.completed_at = datetime.now(timezone.utc)
            db.commit()

    def _mark_failed(self, orchestration_id: int) -> None:
        with self._session_factory() as db:
            orchestration = db.get(
                EvaluationOrchestration,
                orchestration_id,
            )
            if (
                orchestration is None
                or orchestration.status in TERMINAL_ORCHESTRATION_STATUSES
            ):
                return
            orchestration.status = "failed"
            orchestration.current_stage = "failed"
            orchestration.error_code = "orchestration_failed"
            orchestration.error_message = (
                "The workflow stopped before all stages completed."
            )
            orchestration.completed_at = datetime.now(timezone.utc)
            db.commit()

    def get_progress(
        self,
        db: Session,
        orchestration: EvaluationOrchestration,
    ) -> EvaluationOrchestrationResponse:
        run = db.get(EvaluationRun, orchestration.evaluation_run_id)
        if run is None:
            raise LookupError("The evaluation run was not found.")

        model_statuses = list(
            db.scalars(
                select(ModelExecution.status).where(
                    ModelExecution.evaluation_run_id == run.id
                )
            ).all()
        )
        model_counts = Counter(model_statuses)
        execution_rows = db.execute(
            select(ExecutionResult.status, func.count(ExecutionResult.id))
            .join(
                ModelExecution,
                ExecutionResult.model_execution_id == ModelExecution.id,
            )
            .where(ModelExecution.evaluation_run_id == run.id)
            .group_by(ExecutionResult.status)
        ).all()
        execution_counts = Counter(
            {execution_status: count for execution_status, count in execution_rows}
        )
        completed_execution_cases = sum(
            execution_counts[execution_status]
            for execution_status in TERMINAL_EXECUTION_STATUSES
        )
        failed_execution_cases = execution_counts["failed"]
        execution_progress = self._percentage(
            completed_execution_cases,
            run.total_executions,
        )

        evaluation_job = (
            db.get(EvaluationJob, orchestration.evaluation_job_id)
            if orchestration.evaluation_job_id is not None
            else None
        )
        response_counts: Counter[str] = Counter()
        failed_metrics = 0
        evaluation_progress = 0.0
        if evaluation_job is not None:
            response_counts.update(
                db.scalars(
                    select(ResponseEvaluation.status).where(
                        ResponseEvaluation.evaluation_job_id
                        == evaluation_job.id
                    )
                ).all()
            )
            failed_metrics = db.scalar(
                select(func.count(MetricResult.id))
                .join(
                    ResponseEvaluation,
                    MetricResult.response_evaluation_id
                    == ResponseEvaluation.id,
                )
                .where(
                    ResponseEvaluation.evaluation_job_id == evaluation_job.id,
                    MetricResult.status == "failed",
                )
            ) or 0
            completed_responses = sum(
                response_counts[response_status]
                for response_status in TERMINAL_RESPONSE_STATUSES
            )
            evaluation_progress = self._percentage(
                completed_responses,
                evaluation_job.total_responses,
            )
        else:
            completed_responses = 0

        if evaluation_job is not None:
            overall_progress = (
                execution_progress + evaluation_progress
            ) / 2
        elif orchestration.error_code == "no_successful_responses":
            overall_progress = 100.0
        else:
            overall_progress = execution_progress / 2

        return EvaluationOrchestrationResponse(
            id=orchestration.id,
            evaluation_run_id=orchestration.evaluation_run_id,
            evaluation_job_id=orchestration.evaluation_job_id,
            status=_orchestration_status(orchestration.status),
            current_stage=_orchestration_stage(
                orchestration.current_stage
            ),
            error_code=orchestration.error_code,
            error_message=orchestration.error_message,
            created_at=orchestration.created_at,
            started_at=orchestration.started_at,
            completed_at=orchestration.completed_at,
            progress=OrchestrationProgress(
                total_models=run.total_models,
                completed_models=(
                    model_counts["completed"]
                    + model_counts["completed_with_failures"]
                ),
                failed_models=model_counts["failed"],
                total_execution_cases=run.total_executions,
                completed_execution_cases=completed_execution_cases,
                failed_execution_cases=failed_execution_cases,
                execution_progress_percent=execution_progress,
                total_evaluation_responses=(
                    evaluation_job.total_responses
                    if evaluation_job is not None
                    else 0
                ),
                completed_evaluation_responses=completed_responses,
                failed_evaluation_responses=(
                    response_counts["completed_with_failures"]
                    + response_counts["failed"]
                ),
                failed_metrics=failed_metrics,
                evaluation_progress_percent=evaluation_progress,
                overall_progress_percent=round(overall_progress, 2),
            ),
        )

    def get_results(
        self,
        db: Session,
        orchestration: EvaluationOrchestration,
    ) -> EvaluationOrchestrationResults:
        run = db.scalar(
            select(EvaluationRun)
            .options(selectinload(EvaluationRun.model_executions))
            .where(EvaluationRun.id == orchestration.evaluation_run_id)
        )
        if run is None:
            raise LookupError("The evaluation run was not found.")

        evaluation_job = (
            db.get(EvaluationJob, orchestration.evaluation_job_id)
            if orchestration.evaluation_job_id is not None
            else None
        )
        comparison = (
            self._comparison_service.compare_models(db, evaluation_job)
            if evaluation_job is not None
            else None
        )
        return EvaluationOrchestrationResults(
            orchestration=self.get_progress(db, orchestration),
            evaluation_run=EvaluationRunResponse.model_validate(run),
            evaluation_job=(
                EvaluationJobResponse.model_validate(evaluation_job)
                if evaluation_job is not None
                else None
            ),
            comparison=comparison,
        )

    @staticmethod
    def _percentage(completed: int, total: int) -> float:
        if total <= 0:
            return 0.0
        return round(min(completed / total, 1.0) * 100, 2)
