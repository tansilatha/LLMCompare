import logging
from collections.abc import Callable
from datetime import datetime, timezone
from threading import Lock
from time import perf_counter

from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.database import SessionLocal
from app.models import (
    EvaluationRun,
    ExecutionResult,
    ModelConfig,
    ModelExecution,
)
from app.schemas.llm import LLMMessage, LLMRequest
from app.services.llm import LLMIntegrationError, LLMService
from app.services.run_metrics_aggregator import RunMetricsAggregator

logger = logging.getLogger(__name__)


class ModelRunner:
    _run_lock = Lock()

    def __init__(
        self,
        session_factory: Callable[[], Session] = SessionLocal,
        llm_service: LLMService | None = None,
    ) -> None:
        self._session_factory = session_factory
        self.llm_service = llm_service or LLMService()
        self._metrics_aggregator = RunMetricsAggregator(session_factory)

    def execute_run(self, run_id: int) -> None:
        with self._run_lock:
            try:
                self._execute_run(run_id)
            except Exception as exc:
                logger.error(
                    "Model runner aborted: run_id=%s exception_type=%s",
                    run_id,
                    type(exc).__name__,
                )
                try:
                    self._mark_run_failed(run_id)
                except SQLAlchemyError as persistence_error:
                    logger.error(
                        "Could not persist failed run status: run_id=%s "
                        "exception_type=%s",
                        run_id,
                        type(persistence_error).__name__,
                    )
            try:
                self._metrics_aggregator.aggregate_run(run_id)
            except Exception as aggregation_error:
                logger.error(
                    "Could not persist run metrics: run_id=%s "
                    "exception_type=%s",
                    run_id,
                    type(aggregation_error).__name__,
                )

    def _execute_run(self, run_id: int) -> None:
        with self._session_factory() as db:
            run = db.get(EvaluationRun, run_id)
            if run is None:
                raise LookupError(f"Evaluation run {run_id} was not found.")
            if run.status != "pending":
                return

            run.status = "running"
            run.started_at = datetime.now(timezone.utc)
            model_execution_ids = list(
                db.scalars(
                    select(ModelExecution.id)
                    .where(ModelExecution.evaluation_run_id == run_id)
                    .order_by(ModelExecution.id)
                ).all()
            )
            db.commit()

        for model_execution_id in model_execution_ids:
            self._execute_model(run_id, model_execution_id)

        with self._session_factory() as db:
            run = db.get(EvaluationRun, run_id)
            if run is None:
                raise LookupError(f"Evaluation run {run_id} was not found.")
            run.completed_at = datetime.now(timezone.utc)
            run.status = self._terminal_status(
                run.completed_executions,
                run.failed_executions,
            )
            db.commit()

    def _execute_model(self, run_id: int, model_execution_id: int) -> None:
        with self._session_factory() as db:
            model_execution = db.get(ModelExecution, model_execution_id)
            run = db.get(EvaluationRun, run_id)
            if model_execution is None or run is None:
                raise LookupError("The evaluation run or model execution was not found.")

            model_execution.status = "running"
            model_execution.started_at = datetime.now(timezone.utc)
            model_config = ModelConfig(
                id=model_execution.model_config_id_snapshot,
                project_id=run.project_id,
                name=model_execution.model_name_snapshot,
                provider=model_execution.provider_snapshot,
                model_identifier=model_execution.model_identifier_snapshot,
                api_base_url=model_execution.api_base_url_snapshot,
                api_key_encrypted=model_execution.api_key_encrypted_snapshot,
                parameters=dict(model_execution.parameters_snapshot),
            )
            results = list(
                db.scalars(
                    select(ExecutionResult)
                    .where(
                        ExecutionResult.model_execution_id == model_execution_id
                    )
                    .order_by(ExecutionResult.id)
                ).all()
            )
            result_inputs = [
                (result.id, result.input_snapshot)
                for result in results
            ]
            db.commit()

        try:
            for result_id, test_input in result_inputs:
                self._execute_case(
                    run_id,
                    model_execution_id,
                    model_config,
                    result_id,
                    test_input,
                )
        finally:
            with self._session_factory() as db:
                model_execution = db.get(ModelExecution, model_execution_id)
                if model_execution is not None:
                    model_execution.api_key_encrypted_snapshot = None
                    db.commit()
            model_config.api_key_encrypted = None

        with self._session_factory() as db:
            model_execution = db.get(ModelExecution, model_execution_id)
            if model_execution is None:
                raise LookupError(f"Model execution {model_execution_id} was not found.")

            succeeded, failed = self._result_counts(db, model_execution_id)
            model_execution.completed_executions = succeeded + failed
            model_execution.failed_executions = failed
            model_execution.status = self._terminal_status(succeeded + failed, failed)
            model_execution.completed_at = datetime.now(timezone.utc)
            db.commit()

    def _execute_case(
        self,
        run_id: int,
        model_execution_id: int,
        model_config: ModelConfig,
        result_id: int,
        test_input: str,
    ) -> None:
        with self._session_factory() as db:
            result = db.get(ExecutionResult, result_id)
            if result is None:
                raise LookupError(f"Execution result {result_id} was not found.")
            result.status = "running"
            result.started_at = datetime.now(timezone.utc)
            db.commit()

        started = perf_counter()
        try:
            response = self.llm_service.complete(
                model_config,
                LLMRequest(
                    messages=[LLMMessage(role="user", content=test_input)]
                ),
            )
        except LLMIntegrationError as exc:
            duration_ms = (perf_counter() - started) * 1000
            with self._session_factory() as db:
                result = db.get(ExecutionResult, result_id)
                model_execution = db.get(ModelExecution, model_execution_id)
                run = db.get(EvaluationRun, run_id)
                if result is None or model_execution is None or run is None:
                    raise LookupError("Execution records disappeared during the run.")
                result.status = "failed"
                result.error_code = exc.code
                result.error_message = exc.message
                result.duration_ms = duration_ms
                result.completed_at = datetime.now(timezone.utc)
                model_execution.completed_executions += 1
                model_execution.failed_executions += 1
                run.completed_executions += 1
                run.failed_executions += 1
                db.commit()
            return

        with self._session_factory() as db:
            result = db.get(ExecutionResult, result_id)
            model_execution = db.get(ModelExecution, model_execution_id)
            run = db.get(EvaluationRun, run_id)
            if result is None or model_execution is None or run is None:
                raise LookupError("Execution records disappeared during the run.")
            result.status = "succeeded"
            result.actual_output = response.content
            result.input_tokens = response.input_tokens
            result.output_tokens = response.output_tokens
            result.total_tokens = response.total_tokens
            result.cached_input_tokens = response.cached_input_tokens
            result.cache_creation_input_tokens = (
                response.cache_creation_input_tokens
            )
            result.reasoning_tokens = response.reasoning_tokens
            result.provider_reported_cost = response.provider_reported_cost
            result.duration_ms = response.duration_ms
            result.completed_at = datetime.now(timezone.utc)
            model_execution.completed_executions += 1
            run.completed_executions += 1
            db.commit()

    @staticmethod
    def _result_counts(db: Session, model_execution_id: int) -> tuple[int, int]:
        rows = db.execute(
            select(ExecutionResult.status, func.count(ExecutionResult.id))
            .where(ExecutionResult.model_execution_id == model_execution_id)
            .group_by(ExecutionResult.status)
        ).all()
        counts = {status: count for status, count in rows}
        return counts.get("succeeded", 0), counts.get("failed", 0)

    @staticmethod
    def _terminal_status(completed: int, failed: int) -> str:
        if failed == 0:
            return "completed"
        if completed > failed:
            return "completed_with_failures"
        return "failed"

    def _mark_run_failed(self, run_id: int) -> None:
        with self._session_factory() as db:
            run = db.get(EvaluationRun, run_id)
            if run is None or run.status in {
                "completed",
                "completed_with_failures",
                "failed",
            }:
                return

            now = datetime.now(timezone.utc)
            model_executions = list(
                db.scalars(
                    select(ModelExecution).where(
                        ModelExecution.evaluation_run_id == run_id
                    )
                ).all()
            )
            for model_execution in model_executions:
                model_execution.api_key_encrypted_snapshot = None
                results = list(
                    db.scalars(
                        select(ExecutionResult).where(
                            ExecutionResult.model_execution_id == model_execution.id
                        )
                    ).all()
                )
                for result in results:
                    if result.status in {"pending", "running"}:
                        result.status = "failed"
                        result.error_code = "runner_aborted"
                        result.error_message = (
                            "The model runner could not complete this execution."
                        )
                        result.completed_at = now

                db.flush()
                succeeded, failed = self._result_counts(db, model_execution.id)
                model_execution.completed_executions = succeeded + failed
                model_execution.failed_executions = failed
                model_execution.status = self._terminal_status(
                    succeeded + failed,
                    failed,
                )
                model_execution.completed_at = now

            run.completed_executions = sum(
                model_execution.completed_executions
                for model_execution in model_executions
            )
            run.failed_executions = sum(
                model_execution.failed_executions
                for model_execution in model_executions
            )
            run.status = "failed"
            run.completed_at = now
            db.commit()
