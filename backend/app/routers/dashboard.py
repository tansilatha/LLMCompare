from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.database import get_db
from app.schemas.dashboard import DashboardInsightsResponse
from app.services.dashboard_insights import DashboardInsightsService

router = APIRouter(tags=["Dashboard"])
dashboard_service = DashboardInsightsService()


@router.get(
    "/dashboard/insights",
    response_model=DashboardInsightsResponse,
    summary="Get dashboard statistics and evaluation insights",
    description=(
        "Return aggregate project/run/metric statistics, recent persisted "
        "activity, 30-day trends, and the latest terminal model comparison."
    ),
    responses={500: {"description": "A database operation failed."}},
)
def get_dashboard_insights(
    db: Session = Depends(get_db),
) -> DashboardInsightsResponse:
    try:
        return dashboard_service.get_insights(db)
    except SQLAlchemyError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="A database operation failed.",
        ) from exc
