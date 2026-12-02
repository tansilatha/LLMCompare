from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, status
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import EvaluationOrchestration
from app.schemas.evaluation_orchestration import (
    EvaluationOrchestrationResponse,
    EvaluationOrchestrationResults,
)
from app.schemas.evaluation_run import EvaluationRunCreate
from app.services.evaluation_orchestrator import EvaluationOrchestrator
from app.services.evaluation_run_factory import build_evaluation_run

router = APIRouter(tags=["Evaluation orchestration"])
orchestration_service = EvaluationOrchestrator()


def get_orchestration_service() -> EvaluationOrchestrator:
    return orchestration_service


@router.post(
    "/projects/{project_id}/evaluation-orchestrations",
    response_model=EvaluationOrchestrationResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Start an end-to-end evaluation workflow",
    description=(
        "Queue model execution, response evaluation, and persisted metric "
        "comparison as one sequential in-process workflow."
    ),
    responses={
        404: {"description": "The project or project dataset was not found."},
        422: {"description": "The selected model configurations are invalid."},
        500: {"description": "A database operation failed."},
        503: {"description": "The evaluation judge is not configured."},
    },
)
def create_evaluation_orchestration(
    project_id: int,
    request: EvaluationRunCreate,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
    service: EvaluationOrchestrator = Depends(get_orchestration_service),
) -> EvaluationOrchestrationResponse:
    if not service.judge_configured:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Configure EVALUATION_JUDGE_MODEL and the corresponding "
                "LiteLLM provider credentials before starting evaluation."
            ),
        )

    try:
        run = build_evaluation_run(db, project_id, request)
        db.add(run)
        db.flush()
        orchestration = EvaluationOrchestration(
            evaluation_run_id=run.id,
        )
        db.add(orchestration)
        db.commit()
        db.refresh(orchestration)
        response = service.get_progress(db, orchestration)
    except SQLAlchemyError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="A database operation failed.",
        ) from exc

    background_tasks.add_task(
        service.execute_workflow,
        orchestration.id,
    )
    return response


@router.get(
    "/evaluation-orchestrations/{orchestration_id}",
    response_model=EvaluationOrchestrationResponse,
    summary="Get workflow status and progress",
    responses={
        404: {"description": "The evaluation orchestration was not found."},
        500: {"description": "A database operation failed."},
    },
)
def get_evaluation_orchestration(
    orchestration_id: int,
    db: Session = Depends(get_db),
    service: EvaluationOrchestrator = Depends(get_orchestration_service),
) -> EvaluationOrchestrationResponse:
    try:
        orchestration = db.get(
            EvaluationOrchestration,
            orchestration_id,
        )
        if orchestration is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Evaluation orchestration {orchestration_id} not found.",
            )
        return service.get_progress(db, orchestration)
    except SQLAlchemyError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="A database operation failed.",
        ) from exc


@router.get(
    "/evaluation-orchestrations/{orchestration_id}/results",
    response_model=EvaluationOrchestrationResults,
    summary="Get workflow results and model comparison",
    responses={
        404: {"description": "The evaluation orchestration was not found."},
        409: {"description": "The workflow has not finished."},
        500: {"description": "A database operation failed."},
    },
)
def get_evaluation_orchestration_results(
    orchestration_id: int,
    db: Session = Depends(get_db),
    service: EvaluationOrchestrator = Depends(get_orchestration_service),
) -> EvaluationOrchestrationResults:
    try:
        orchestration = db.get(
            EvaluationOrchestration,
            orchestration_id,
        )
        if orchestration is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Evaluation orchestration {orchestration_id} not found.",
            )
        if orchestration.status not in {
            "completed",
            "partially_completed",
            "failed",
        }:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Workflow results are available after it finishes.",
            )
        return service.get_results(db, orchestration)
    except SQLAlchemyError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="A database operation failed.",
        ) from exc
