from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.database import get_db
from app.evaluation_metrics import metric_names_for_run
from app.models import EvaluationJob, EvaluationRun
from app.schemas.model_comparison import (
    ModelComparisonResponse,
    TestCaseComparisonPage,
)
from app.services.evaluation_engine import EVALUATION_METRIC_NAMES
from app.services.model_comparison import ModelComparisonService

router = APIRouter(tags=["Model comparisons"])
comparison_service = ModelComparisonService()
TERMINAL_EVALUATION_STATUSES = {
    "completed",
    "completed_with_failures",
    "failed",
}
SUPPORTED_METRICS = EVALUATION_METRIC_NAMES


def _get_terminal_evaluation(
    db: Session,
    evaluation_id: int,
) -> EvaluationJob:
    evaluation = db.get(EvaluationJob, evaluation_id)
    if evaluation is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Evaluation {evaluation_id} not found.",
        )
    if evaluation.status not in TERMINAL_EVALUATION_STATUSES:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Model comparison is available after evaluation finishes.",
        )
    return evaluation


@router.get(
    "/evaluations/{evaluation_id}/comparison",
    response_model=ModelComparisonResponse,
    summary="Compare models for an evaluation",
    responses={
        404: {"description": "The evaluation was not found."},
        409: {"description": "The evaluation has not finished."},
        500: {"description": "A database operation failed."},
    },
)
def compare_models(
    evaluation_id: int,
    db: Session = Depends(get_db),
) -> ModelComparisonResponse:
    try:
        evaluation = _get_terminal_evaluation(db, evaluation_id)
        return comparison_service.compare_models(db, evaluation)
    except SQLAlchemyError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="A database operation failed.",
        ) from exc


@router.get(
    "/evaluations/{evaluation_id}/comparison/test-cases",
    response_model=TestCaseComparisonPage,
    summary="Compare model responses by test case",
    responses={
        404: {"description": "The evaluation or test case was not found."},
        409: {"description": "The evaluation has not finished."},
        500: {"description": "A database operation failed."},
    },
)
def compare_test_cases(
    evaluation_id: int,
    test_case_id: int | None = Query(default=None, gt=0),
    metric_name: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> TestCaseComparisonPage:
    if metric_name is not None and metric_name not in SUPPORTED_METRICS:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                "metric_name must be one of: "
                + ", ".join(SUPPORTED_METRICS)
                + "."
            ),
        )

    try:
        evaluation = _get_terminal_evaluation(db, evaluation_id)
        run = db.get(EvaluationRun, evaluation.evaluation_run_id)
        selected_metric_names = metric_names_for_run(
            run.metric_names if run is not None else None
        )
        if metric_name is not None and metric_name not in selected_metric_names:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Metric '{metric_name}' was not selected for this evaluation.",
            )
        page = comparison_service.compare_test_cases(
            db,
            evaluation,
            limit=limit,
            offset=offset,
            test_case_id=test_case_id,
            metric_name=metric_name,
        )
        if test_case_id is not None and page.total_test_cases == 0:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Test case not found in the evaluation run.",
            )
        return page
    except SQLAlchemyError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="A database operation failed.",
        ) from exc
