from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import (
    EvaluationRun,
    ExecutionResult,
    ModelExecution,
    Project,
)
from app.schemas import (
    EvaluationRunCreate,
    EvaluationRunResponse,
    EvaluationRunSummary,
    ExecutionResultResponse,
    ModelExecutionResponse,
)
from app.services.evaluation_run_factory import build_evaluation_run
from app.services.model_runner import ModelRunner

router = APIRouter(tags=["Evaluation runs"])
model_runner = ModelRunner()


@router.post(
    "/projects/{project_id}/evaluation-runs",
    response_model=EvaluationRunResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Start an evaluation run",
    description=(
        "Queue a sequential in-process run of the selected dataset test cases "
        "against the selected project model configurations."
    ),
    responses={
        404: {"description": "The project or project dataset was not found."},
        422: {
            "description": (
                "The dataset, model selections, or test cases are invalid."
            )
        },
        500: {"description": "A database operation failed."},
    },
)
def create_evaluation_run(
    project_id: int,
    run_data: EvaluationRunCreate,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
) -> EvaluationRunResponse:
    try:
        run = build_evaluation_run(db, project_id, run_data)
        db.add(run)
        db.commit()
        db.refresh(run)
        response = EvaluationRunResponse.model_validate(run)
    except SQLAlchemyError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="A database operation failed.",
        ) from exc

    background_tasks.add_task(model_runner.execute_run, run.id)
    return response


@router.get(
    "/projects/{project_id}/evaluation-runs",
    response_model=list[EvaluationRunSummary],
    summary="List project evaluation runs",
    responses={
        404: {"description": "The project was not found."},
        500: {"description": "A database operation failed."},
    },
)
def list_evaluation_runs(
    project_id: int,
    db: Session = Depends(get_db),
) -> list[EvaluationRun]:
    try:
        if db.get(Project, project_id) is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Project with ID {project_id} not found.",
            )
        return list(
            db.scalars(
                select(EvaluationRun)
                .where(EvaluationRun.project_id == project_id)
                .order_by(EvaluationRun.id.desc())
            ).all()
        )
    except SQLAlchemyError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="A database operation failed.",
        ) from exc


@router.get(
    "/evaluation-runs/{run_id}",
    response_model=EvaluationRunResponse,
    summary="Get evaluation run details and progress",
    responses={
        404: {"description": "The evaluation run was not found."},
        500: {"description": "A database operation failed."},
    },
)
def get_evaluation_run(
    run_id: int,
    db: Session = Depends(get_db),
) -> EvaluationRun:
    try:
        run = db.get(EvaluationRun, run_id)
    except SQLAlchemyError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="A database operation failed.",
        ) from exc
    if run is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Evaluation run with ID {run_id} not found.",
        )
    return run


@router.get(
    "/evaluation-runs/{run_id}/model-executions/{model_execution_id}",
    response_model=ModelExecutionResponse,
    summary="Get model execution details",
    responses={
        404: {"description": "The run or model execution was not found."},
        500: {"description": "A database operation failed."},
    },
)
def get_model_execution(
    run_id: int,
    model_execution_id: int,
    db: Session = Depends(get_db),
) -> ModelExecution:
    try:
        model_execution = db.scalar(
            select(ModelExecution).where(
                ModelExecution.id == model_execution_id,
                ModelExecution.evaluation_run_id == run_id,
            )
        )
    except SQLAlchemyError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="A database operation failed.",
        ) from exc
    if model_execution is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Model execution not found in the requested evaluation run.",
        )
    return model_execution


@router.get(
    "/evaluation-runs/{run_id}/results",
    response_model=list[ExecutionResultResponse],
    summary="List generated test-case results",
    description=(
        "Return persisted results in ID order. Results can be filtered by model "
        "execution or test case and paginated."
    ),
    responses={
        404: {"description": "The evaluation run was not found."},
        500: {"description": "A database operation failed."},
    },
)
def list_execution_results(
    run_id: int,
    model_execution_id: int | None = Query(default=None, gt=0),
    test_case_id: int | None = Query(default=None, gt=0),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> list[ExecutionResultResponse]:
    try:
        run = db.get(EvaluationRun, run_id)
        if run is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Evaluation run with ID {run_id} not found.",
            )

        statement = (
            select(ExecutionResult, ModelExecution)
            .join(
                ModelExecution,
                ExecutionResult.model_execution_id == ModelExecution.id,
            )
            .where(ModelExecution.evaluation_run_id == run_id)
        )
        if model_execution_id is not None:
            statement = statement.where(
                ModelExecution.id == model_execution_id
            )
        if test_case_id is not None:
            statement = statement.where(
                ExecutionResult.test_case_id == test_case_id
            )
        rows = db.execute(
            statement.order_by(ExecutionResult.id).limit(limit).offset(offset)
        ).all()
        return [
            ExecutionResultResponse(
                id=result.id,
                evaluation_run_id=run_id,
                model_execution_id=model_execution.id,
                model_config_id=model_execution.model_config_id,
                model_config_id_snapshot=model_execution.model_config_id_snapshot,
                test_case_id=result.test_case_id,
                model_identifier=model_execution.model_identifier_snapshot,
                input=result.input_snapshot,
                expected_output=result.expected_output_snapshot,
                actual_output=result.actual_output,
                input_tokens=result.input_tokens,
                output_tokens=result.output_tokens,
                total_tokens=result.total_tokens,
                cached_input_tokens=result.cached_input_tokens,
                cache_creation_input_tokens=result.cache_creation_input_tokens,
                reasoning_tokens=result.reasoning_tokens,
                provider_reported_cost=result.provider_reported_cost,
                input_cost=result.input_cost,
                output_cost=result.output_cost,
                cached_input_cost=result.cached_input_cost,
                cache_creation_input_cost=result.cache_creation_input_cost,
                reasoning_cost=result.reasoning_cost,
                request_cost=result.request_cost,
                cost_currency=result.cost_currency,
                cost_status=result.cost_status,
                cost_source=result.cost_source,
                cost_reason=result.cost_reason,
                duration_ms=result.duration_ms,
                status=result.status,
                error_code=result.error_code,
                error_message=result.error_message,
                created_at=result.created_at,
                started_at=result.started_at,
                completed_at=result.completed_at,
            )
            for result, model_execution in rows
        ]
    except SQLAlchemyError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="A database operation failed.",
        ) from exc
