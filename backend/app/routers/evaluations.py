from collections import defaultdict
from statistics import mean

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, selectinload

from app.database import get_db
from app.evaluation_metrics import (
    SUPPORTED_EVALUATION_METRICS,
    metric_names_for_run,
)
from app.models import (
    EvaluationJob,
    EvaluationOrchestration,
    EvaluationRun,
    MetricResult,
    ResponseEvaluation,
)
from app.schemas.evaluation import (
    EvaluationJobResponse,
    EvaluationMetricCatalogItem,
    EvaluationSummaryResponse,
    MetricAggregate,
    ResponseEvaluationResponse,
)
from app.services.evaluation_engine import EvaluationEngine

router = APIRouter(tags=["Evaluations"])
evaluation_engine = EvaluationEngine()
TERMINAL_RUN_STATUSES = {"completed", "completed_with_failures", "failed"}


@router.get(
    "/evaluation-metrics",
    response_model=list[EvaluationMetricCatalogItem],
    summary="List supported evaluation metrics",
)
def list_evaluation_metrics() -> list[EvaluationMetricCatalogItem]:
    return [
        EvaluationMetricCatalogItem(
            name=metric.name,
            label=metric.label,
            description=metric.description,
        )
        for metric in SUPPORTED_EVALUATION_METRICS
    ]


@router.post(
    "/evaluation-runs/{run_id}/evaluations",
    response_model=EvaluationJobResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Start evaluating a completed run",
    responses={
        404: {"description": "The evaluation run was not found."},
        409: {"description": "The model run has not reached a terminal status."},
        422: {"description": "The run has no successful responses to evaluate."},
        503: {"description": "The evaluation judge is not configured."},
    },
)
def start_evaluation(
    run_id: int,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
) -> EvaluationJobResponse:
    if not evaluation_engine.judge_configured:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Configure EVALUATION_JUDGE_MODEL and the corresponding "
                "LiteLLM provider credentials before starting evaluation."
            ),
        )

    try:
        run = db.get(EvaluationRun, run_id)
        if run is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Evaluation run with ID {run_id} not found.",
            )
        if run.status not in TERMINAL_RUN_STATUSES:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="The model run must finish before it can be evaluated.",
            )
        orchestration = db.scalar(
            select(EvaluationOrchestration).where(
                EvaluationOrchestration.evaluation_run_id == run_id,
                EvaluationOrchestration.status.in_(
                    {"pending", "running", "evaluation_running"}
                ),
            )
        )
        if orchestration is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    "This run is being evaluated by an active orchestration."
                ),
            )

        job = evaluation_engine.create_job(db, run_id)
        if job is None:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="The model run has no successful responses to evaluate.",
            )

        db.commit()
        db.refresh(job)
        response = EvaluationJobResponse.model_validate(job)
    except SQLAlchemyError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="A database operation failed.",
        ) from exc

    background_tasks.add_task(evaluation_engine.execute_job, job.id)
    return response


@router.get(
    "/evaluations/{evaluation_id}",
    response_model=EvaluationJobResponse,
    summary="Get evaluation status and progress",
    responses={
        404: {"description": "The evaluation was not found."},
        500: {"description": "A database operation failed."},
    },
)
def get_evaluation(
    evaluation_id: int,
    db: Session = Depends(get_db),
) -> EvaluationJob:
    try:
        evaluation = db.get(EvaluationJob, evaluation_id)
    except SQLAlchemyError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="A database operation failed.",
        ) from exc
    if evaluation is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Evaluation {evaluation_id} not found.",
        )
    return evaluation


@router.get(
    "/evaluations/{evaluation_id}/results",
    response_model=list[ResponseEvaluationResponse],
    summary="List response metric results",
)
def list_response_evaluations(
    evaluation_id: int,
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> list[ResponseEvaluation]:
    try:
        if db.get(EvaluationJob, evaluation_id) is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Evaluation {evaluation_id} not found.",
            )
        return list(
            db.scalars(
                select(ResponseEvaluation)
                .options(selectinload(ResponseEvaluation.metric_results))
                .where(ResponseEvaluation.evaluation_job_id == evaluation_id)
                .order_by(ResponseEvaluation.id)
                .limit(limit)
                .offset(offset)
            ).all()
        )
    except SQLAlchemyError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="A database operation failed.",
        ) from exc


@router.get(
    "/evaluations/{evaluation_id}/results/{execution_result_id}",
    response_model=ResponseEvaluationResponse,
    summary="Get metric results for one generated response",
)
def get_response_evaluation(
    evaluation_id: int,
    execution_result_id: int,
    db: Session = Depends(get_db),
) -> ResponseEvaluation:
    try:
        response_evaluation = db.scalar(
            select(ResponseEvaluation)
            .options(selectinload(ResponseEvaluation.metric_results))
            .where(
                ResponseEvaluation.evaluation_job_id == evaluation_id,
                ResponseEvaluation.execution_result_id == execution_result_id,
            )
        )
    except SQLAlchemyError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="A database operation failed.",
        ) from exc
    if response_evaluation is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Response evaluation not found in the requested evaluation.",
        )
    return response_evaluation


@router.get(
    "/evaluations/{evaluation_id}/summary",
    response_model=EvaluationSummaryResponse,
    summary="Get aggregate metric scores",
)
def get_evaluation_summary(
    evaluation_id: int,
    db: Session = Depends(get_db),
) -> EvaluationSummaryResponse:
    try:
        evaluation = db.get(EvaluationJob, evaluation_id)
        if evaluation is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Evaluation {evaluation_id} not found.",
            )
        run = db.get(EvaluationRun, evaluation.evaluation_run_id)
        metric_names = metric_names_for_run(
            run.metric_names if run is not None else None
        )
        rows = db.execute(
            select(
                MetricResult.metric_name,
                MetricResult.status,
                MetricResult.score,
            )
            .join(
                ResponseEvaluation,
                MetricResult.response_evaluation_id == ResponseEvaluation.id,
            )
            .where(ResponseEvaluation.evaluation_job_id == evaluation_id)
        ).all()
    except SQLAlchemyError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="A database operation failed.",
        ) from exc

    grouped: dict[str, list[tuple[str, float | None]]] = defaultdict(list)
    for metric_name, metric_status, score in rows:
        grouped[metric_name].append((metric_status, score))

    metrics = []
    for metric_name in metric_names:
        values = grouped[metric_name]
        scores = [
            score
            for metric_status, score in values
            if metric_status == "completed" and score is not None
        ]
        metrics.append(
            MetricAggregate(
                metric_name=metric_name,
                average_score=mean(scores) if scores else None,
                scored_responses=len(scores),
                skipped_responses=sum(
                    metric_status == "skipped"
                    for metric_status, _ in values
                ),
                not_applicable_responses=sum(
                    metric_status == "not_applicable"
                    for metric_status, _ in values
                ),
                missing_data_responses=sum(
                    metric_status == "missing_data"
                    for metric_status, _ in values
                ),
                failed_responses=sum(
                    metric_status == "failed"
                    for metric_status, _ in values
                ),
                pending_responses=sum(
                    metric_status == "pending"
                    for metric_status, _ in values
                ),
            )
        )
    return EvaluationSummaryResponse(
        evaluation_id=evaluation_id,
        metrics=metrics,
    )
