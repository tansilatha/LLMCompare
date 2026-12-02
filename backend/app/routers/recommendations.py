from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import EvaluationJob
from app.schemas.recommendation import RecommendationResponse
from app.services.recommendation_engine import (
    RecommendationEngine,
    RecommendationNotFoundError,
)

router = APIRouter(tags=["Recommendations"])
recommendation_engine = RecommendationEngine()
TERMINAL_EVALUATION_STATUSES = {
    "completed",
    "completed_with_failures",
    "failed",
}


@router.get(
    "/evaluations/{evaluation_id}/recommendations",
    response_model=RecommendationResponse,
    summary="Get deterministic model recommendations",
    description=(
        "Compare persisted evaluation evidence without rerunning model "
        "generation or metric evaluations."
    ),
    responses={
        404: {"description": "The evaluation was not found."},
        409: {"description": "The evaluation has not finished."},
        500: {"description": "A database operation failed."},
    },
)
def get_recommendations(
    evaluation_id: int,
    db: Session = Depends(get_db),
) -> RecommendationResponse:
    try:
        evaluation = db.get(EvaluationJob, evaluation_id)
        if evaluation is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Evaluation {evaluation_id} not found.",
            )
        if evaluation.status not in TERMINAL_EVALUATION_STATUSES:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    "Recommendations are available after evaluation finishes."
                ),
            )
        try:
            return recommendation_engine.recommend(db, evaluation)
        except RecommendationNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=str(exc),
            ) from exc
    except SQLAlchemyError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="A database operation failed.",
        ) from exc
