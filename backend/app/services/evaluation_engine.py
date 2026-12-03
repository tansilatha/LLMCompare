import logging
from collections.abc import Callable
from datetime import datetime, timezone
from numbers import Real
from threading import Lock
from typing import Any

from deepeval.test_case import LLMTestCase
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, selectinload

from app.config import settings
from app.database import SessionLocal
from app.evaluation_metrics import (
    LEGACY_METRIC_NAMES as METRIC_NAMES,
    SUPPORTED_METRIC_NAMES as EVALUATION_METRIC_NAMES,
    WINNER_METRIC_NAMES,
    metric_names_for_run,
)
from app.models import (
    EvaluationJob,
    EvaluationRun,
    ExecutionResult,
    MetricResult,
    ModelExecution,
    ResponseEvaluation,
)
from app.services.deepeval_adapter import LiteLLMJudge
from app.services.llm import LLMIntegrationError, LLMService

logger = logging.getLogger(__name__)

MetricFactory = Callable[[LiteLLMJudge], list[tuple[str, Any]]]


def build_metrics(judge: LiteLLMJudge) -> list[tuple[str, Any]]:
    from deepeval.metrics import (
        AnswerRelevancyMetric,
        ContextualRecallMetric,
        FaithfulnessMetric,
        GEval,
        HallucinationMetric,
    )
    from deepeval.test_case import SingleTurnParams

    return [
        (
            "answer_relevancy",
            AnswerRelevancyMetric(
                model=judge,
                threshold=None,
                async_mode=False,
            ),
        ),
        (
            "correctness",
            GEval(
                name="Correctness",
                criteria=(
                    "Judge whether the actual output correctly answers the "
                    "input, using the expected output as the reference. "
                    "Penalize factual contradictions and important omissions."
                ),
                evaluation_params=[
                    SingleTurnParams.INPUT,
                    SingleTurnParams.ACTUAL_OUTPUT,
                    SingleTurnParams.EXPECTED_OUTPUT,
                ],
                model=judge,
                threshold=None,
                async_mode=False,
            ),
        ),
        (
            "completeness",
            GEval(
                name="Completeness",
                criteria=(
                    "Judge whether the actual output includes all important "
                    "information in the expected output that is needed to "
                    "answer the input. Penalize omissions, but do not require "
                    "word-for-word matching."
                ),
                evaluation_params=[
                    SingleTurnParams.INPUT,
                    SingleTurnParams.ACTUAL_OUTPUT,
                    SingleTurnParams.EXPECTED_OUTPUT,
                ],
                model=judge,
                threshold=None,
                async_mode=False,
            ),
        ),
        (
            "faithfulness",
            FaithfulnessMetric(
                model=judge,
                threshold=None,
                async_mode=False,
            ),
        ),
        (
            "hallucination_detection",
            HallucinationMetric(
                model=judge,
                threshold=None,
                async_mode=False,
            ),
        ),
        (
            "contextual_recall",
            ContextualRecallMetric(
                model=judge,
                threshold=None,
                async_mode=False,
            ),
        ),
    ]


class EvaluationEngine:
    _evaluation_lock = Lock()

    def __init__(
        self,
        session_factory: Callable[[], Session] = SessionLocal,
        llm_service: LLMService | None = None,
        judge_model: str | None = None,
        metric_factory: MetricFactory = build_metrics,
    ) -> None:
        self._session_factory = session_factory
        self._llm_service = llm_service or LLMService()
        self._judge_model = (
            settings.evaluation_judge_model
            if judge_model is None
            else judge_model
        )
        self._metric_factory = metric_factory

    @property
    def judge_configured(self) -> bool:
        return bool(self._judge_model and self._judge_model.strip())

    def create_job(
        self,
        db: Session,
        run_id: int,
    ) -> EvaluationJob | None:
        result_ids = list(
            db.scalars(
                select(ExecutionResult.id)
                .join(
                    ModelExecution,
                    ExecutionResult.model_execution_id == ModelExecution.id,
                )
                .where(
                    ModelExecution.evaluation_run_id == run_id,
                    ExecutionResult.status == "succeeded",
                    ExecutionResult.actual_output.is_not(None),
                )
                .order_by(ExecutionResult.id)
            ).all()
        )
        if not result_ids:
            return None

        job = EvaluationJob(
            evaluation_run_id=run_id,
            total_responses=len(result_ids),
            response_evaluations=[
                ResponseEvaluation(execution_result_id=result_id)
                for result_id in result_ids
            ],
        )
        db.add(job)
        db.flush()
        return job

    def execute_job(self, job_id: int) -> None:
        with self._evaluation_lock:
            try:
                self._execute_job(job_id)
            except Exception as exc:
                logger.error(
                    "Evaluation engine aborted: evaluation_id=%s "
                    "exception_type=%s",
                    job_id,
                    type(exc).__name__,
                )
                try:
                    self._mark_job_aborted(job_id)
                except SQLAlchemyError as persistence_error:
                    logger.error(
                        "Could not persist failed evaluation status: "
                        "evaluation_id=%s exception_type=%s",
                        job_id,
                        type(persistence_error).__name__,
                    )

    def _execute_job(self, job_id: int) -> None:
        if not self.judge_configured:
            raise RuntimeError("The evaluation judge is not configured.")
        judge = LiteLLMJudge(
            self._judge_model or "",
            llm_service=self._llm_service,
        )

        with self._session_factory() as db:
            job = db.get(EvaluationJob, job_id)
            if job is None:
                raise LookupError(f"Evaluation {job_id} was not found.")
            if job.status != "pending":
                return

            job.status = "running"
            job.started_at = datetime.now(timezone.utc)
            response_evaluation_ids = list(
                db.scalars(
                    select(ResponseEvaluation.id)
                    .where(ResponseEvaluation.evaluation_job_id == job_id)
                    .order_by(ResponseEvaluation.id)
                ).all()
            )
            db.commit()

        for response_evaluation_id in response_evaluation_ids:
            self._execute_response(job_id, response_evaluation_id, judge)

        self._finalize_job(job_id)

    def _execute_response(
        self,
        job_id: int,
        response_evaluation_id: int,
        judge: LiteLLMJudge,
    ) -> None:
        with self._session_factory() as db:
            response_evaluation = db.get(
                ResponseEvaluation,
                response_evaluation_id,
            )
            if response_evaluation is None:
                raise LookupError(
                    f"Response evaluation {response_evaluation_id} was not found."
                )
            if response_evaluation.status != "pending":
                return

            result = db.get(
                ExecutionResult,
                response_evaluation.execution_result_id,
            )
            if result is None or result.actual_output is None:
                raise LookupError(
                    "The generated response is no longer available."
                )
            execution = db.get(ModelExecution, result.model_execution_id)
            run = (
                db.get(EvaluationRun, execution.evaluation_run_id)
                if execution is not None
                else None
            )
            if run is None:
                raise LookupError("The evaluation run is no longer available.")
            selected_metric_names = metric_names_for_run(run.metric_names)

            response_evaluation.status = "running"
            response_evaluation.started_at = datetime.now(timezone.utc)
            has_reference = bool(
                result.expected_output_snapshot
                and result.expected_output_snapshot.strip()
            )
            context = [
                passage.strip()
                for passage in (result.context_snapshot or [])
                if isinstance(passage, str) and passage.strip()
            ]
            has_context = bool(context)
            missing_reference = (
                "missing_data",
                "Expected output is not available for this response.",
            )
            unavailable_context = (
                ("missing_data", "Context is required but is not available.")
                if run.task_type_snapshot == "rag"
                else ("not_applicable", "Context is not available for this response.")
            )
            all_applicability = {
                "answer_relevancy": ("pending", None),
                "correctness": (
                    ("pending", None) if has_reference else missing_reference
                ),
                "completeness": (
                    ("pending", None) if has_reference else missing_reference
                ),
                "faithfulness": (
                    ("pending", None) if has_context else unavailable_context
                ),
                "hallucination_detection": (
                    ("pending", None) if has_context else unavailable_context
                ),
                "contextual_recall": (
                    ("pending", None)
                    if has_context and has_reference
                    else unavailable_context
                    if not has_context
                    else missing_reference
                ),
            }
            applicability = {
                name: all_applicability[name]
                for name in selected_metric_names
            }
            now = datetime.now(timezone.utc)
            metric_results = {
                metric_name: MetricResult(
                    metric_name=metric_name,
                    status=metric_status,
                    reason=reason,
                    completed_at=(
                        None if metric_status == "pending" else now
                    ),
                )
                for metric_name, (metric_status, reason)
                in applicability.items()
            }
            applicable_metric_names = {
                name
                for name, (metric_status, _) in applicability.items()
                if metric_status == "pending"
            }
            response_evaluation.metric_results.extend(metric_results.values())
            db.flush()
            metric_result_ids = {
                name: metric_result.id
                for name, metric_result in metric_results.items()
            }
            test_case = LLMTestCase(
                input=result.input_snapshot,
                actual_output=result.actual_output,
                expected_output=result.expected_output_snapshot,
                context=context or None,
                retrieval_context=context or None,
            )
            db.commit()

        try:
            metrics = self._metric_factory(judge)
            metrics_by_name = dict(metrics)
            if (
                len(metrics_by_name) != len(metrics)
                or not set(metrics_by_name).issubset(EVALUATION_METRIC_NAMES)
                or not set(selected_metric_names).issubset(metrics_by_name)
            ):
                raise ValueError("The configured evaluation metric set is invalid.")
        except Exception as exc:
            logger.warning(
                "Could not initialize evaluation metrics: evaluation_id=%s "
                "response_evaluation_id=%s exception_type=%s",
                job_id,
                response_evaluation_id,
                type(exc).__name__,
            )
            for metric_name in selected_metric_names:
                if metric_name not in applicable_metric_names:
                    continue
                self._store_metric_failure(
                    metric_result_ids[metric_name],
                    "metric_initialization_failed",
                    "The evaluation metric could not be initialized.",
                )
            self._finish_response(job_id, response_evaluation_id)
            return

        for metric_name in selected_metric_names:
            if metric_name not in applicable_metric_names:
                continue
            self._measure_and_store(
                job_id,
                response_evaluation_id,
                metric_name,
                metrics_by_name[metric_name],
                test_case,
                metric_result_ids[metric_name],
            )

        self._finish_response(job_id, response_evaluation_id)

    def _measure_and_store(
        self,
        job_id: int,
        response_evaluation_id: int,
        metric_name: str,
        metric: Any,
        test_case: LLMTestCase,
        metric_result_id: int,
    ) -> None:
        started_at = datetime.now(timezone.utc)
        try:
            metric.measure(test_case)
            score = metric.score
            if (
                not isinstance(score, Real)
                or isinstance(score, bool)
                or not 0 <= float(score) <= 1
            ):
                raise ValueError("The metric returned an invalid score.")
            reason = metric.reason
            outcome = {
                "status": "completed",
                "score": float(score),
                "reason": reason if isinstance(reason, str) else None,
                "error_code": None,
                "error_message": None,
            }
        except LLMIntegrationError as exc:
            outcome = {
                "status": "failed",
                "score": None,
                "reason": None,
                "error_code": exc.code,
                "error_message": exc.message,
            }
        except ValidationError as exc:
            validation_issues = sorted(
                {
                    ".".join(str(part) for part in error["loc"])
                    + ":"
                    + str(error["type"])
                    for error in exc.errors(
                        include_input=False,
                        include_context=False,
                    )
                }
            )
            logger.warning(
                "Evaluation metric validation failed: evaluation_id=%s "
                "response_evaluation_id=%s metric=%s issues=%s",
                job_id,
                response_evaluation_id,
                metric_name,
                ",".join(validation_issues)[:500],
            )
            outcome = {
                "status": "failed",
                "score": None,
                "reason": None,
                "error_code": "metric_validation_failed",
                "error_message": (
                    "The evaluation metric received structured data in an "
                    "unexpected format."
                ),
            }
        except Exception as exc:
            logger.warning(
                "Evaluation metric failed: evaluation_id=%s "
                "response_evaluation_id=%s metric=%s exception_type=%s",
                job_id,
                response_evaluation_id,
                metric_name,
                type(exc).__name__,
            )
            outcome = {
                "status": "failed",
                "score": None,
                "reason": None,
                "error_code": "metric_evaluation_failed",
                "error_message": "The evaluation metric could not be completed.",
            }

        with self._session_factory() as db:
            metric_result = db.get(MetricResult, metric_result_id)
            if metric_result is None:
                raise LookupError(f"Metric result {metric_result_id} was not found.")
            metric_result.status = outcome["status"]
            metric_result.score = outcome["score"]
            metric_result.reason = outcome["reason"]
            metric_result.error_code = outcome["error_code"]
            metric_result.error_message = outcome["error_message"]
            metric_result.started_at = started_at
            metric_result.completed_at = datetime.now(timezone.utc)
            db.commit()

    def _store_metric_failure(
        self,
        metric_result_id: int,
        error_code: str,
        error_message: str,
    ) -> None:
        with self._session_factory() as db:
            metric_result = db.get(MetricResult, metric_result_id)
            if metric_result is None:
                raise LookupError(f"Metric result {metric_result_id} was not found.")
            metric_result.status = "failed"
            metric_result.error_code = error_code
            metric_result.error_message = error_message
            metric_result.started_at = datetime.now(timezone.utc)
            metric_result.completed_at = datetime.now(timezone.utc)
            db.commit()

    def _finish_response(
        self,
        job_id: int,
        response_evaluation_id: int,
    ) -> None:
        with self._session_factory() as db:
            response_evaluation = db.get(
                ResponseEvaluation,
                response_evaluation_id,
            )
            job = db.get(EvaluationJob, job_id)
            if response_evaluation is None or job is None:
                raise LookupError("The evaluation records were not found.")

            statuses = list(
                db.scalars(
                    select(MetricResult.status).where(
                        MetricResult.response_evaluation_id
                        == response_evaluation_id
                    )
                ).all()
            )
            failures = statuses.count("failed")
            scored = statuses.count("completed")
            response_evaluation.status = self._response_status(failures, scored)
            response_evaluation.completed_at = datetime.now(timezone.utc)
            job.processed_responses += 1
            if failures:
                job.failed_responses += 1
            db.commit()

    def _finalize_job(self, job_id: int) -> None:
        with self._session_factory() as db:
            job = db.get(EvaluationJob, job_id)
            if job is None:
                raise LookupError(f"Evaluation {job_id} was not found.")
            statuses = list(
                db.scalars(
                    select(MetricResult.status)
                    .join(
                        ResponseEvaluation,
                        MetricResult.response_evaluation_id
                        == ResponseEvaluation.id,
                    )
                    .where(ResponseEvaluation.evaluation_job_id == job_id)
                ).all()
            )
            failed = statuses.count("failed")
            scored = statuses.count("completed")
            job.status = self._job_status(failed, scored)
            job.completed_at = datetime.now(timezone.utc)
            db.commit()

    def _mark_job_aborted(self, job_id: int) -> None:
        with self._session_factory() as db:
            job = db.get(EvaluationJob, job_id)
            if job is None or job.status not in {"pending", "running"}:
                return
            run = db.get(EvaluationRun, job.evaluation_run_id)
            selected_metric_names = metric_names_for_run(
                run.metric_names if run is not None else None
            )

            now = datetime.now(timezone.utc)
            pending_metrics = list(
                db.scalars(
                    select(MetricResult)
                    .join(
                        ResponseEvaluation,
                        MetricResult.response_evaluation_id
                        == ResponseEvaluation.id,
                    )
                    .where(
                        ResponseEvaluation.evaluation_job_id == job_id,
                        MetricResult.status == "pending",
                    )
                ).all()
            )
            for metric_result in pending_metrics:
                metric_result.status = "failed"
                metric_result.error_code = "evaluation_aborted"
                metric_result.error_message = (
                    "The evaluation stopped before this metric completed."
                )
                metric_result.completed_at = now

            all_responses = list(
                db.scalars(
                    select(ResponseEvaluation).where(
                        ResponseEvaluation.evaluation_job_id == job_id
                    )
                    .options(
                        selectinload(ResponseEvaluation.metric_results)
                    )
                ).all()
            )
            for response_evaluation in all_responses:
                if response_evaluation.status not in {"pending", "running"}:
                    continue
                if not response_evaluation.metric_results:
                    response_evaluation.metric_results.extend(
                        MetricResult(
                            metric_name=metric_name,
                            status="failed",
                            error_code="evaluation_aborted",
                            error_message=(
                                "The evaluation stopped before this metric "
                                "could start."
                            ),
                            completed_at=now,
                        )
                        for metric_name in selected_metric_names
                    )
                statuses_for_response = [
                    metric_result.status
                    for metric_result in response_evaluation.metric_results
                ]
                failures_for_response = statuses_for_response.count("failed")
                scored_for_response = statuses_for_response.count("completed")
                response_evaluation.status = self._response_status(
                    failures_for_response,
                    scored_for_response,
                )
                response_evaluation.completed_at = now

            job.processed_responses = sum(
                response.status
                in {"completed", "completed_with_failures", "failed"}
                for response in all_responses
            )
            job.failed_responses = sum(
                response.status in {"completed_with_failures", "failed"}
                for response in all_responses
            )
            statuses = list(
                db.scalars(
                    select(MetricResult.status)
                    .join(
                        ResponseEvaluation,
                        MetricResult.response_evaluation_id
                        == ResponseEvaluation.id,
                    )
                    .where(ResponseEvaluation.evaluation_job_id == job_id)
                ).all()
            )
            job.status = self._job_status(
                statuses.count("failed"),
                statuses.count("completed"),
            )
            job.completed_at = now
            db.commit()

    @staticmethod
    def _response_status(failed: int, scored: int) -> str:
        if failed == 0:
            return "completed"
        if scored:
            return "completed_with_failures"
        return "failed"

    @staticmethod
    def _job_status(failed: int, scored: int) -> str:
        if failed == 0:
            return "completed"
        if scored:
            return "completed_with_failures"
        return "failed"
