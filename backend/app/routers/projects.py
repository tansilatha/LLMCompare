from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import Dataset, EvaluationRun, ModelConfig, Project
from app.schemas import ProjectCreate, ProjectResponse, ProjectUpdate

router = APIRouter(prefix="/projects", tags=["Projects"])


@router.post(
    "",
    response_model=ProjectResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a project",
    description="Create and persist a new EvalSuite project.",
    responses={500: {"description": "A database operation failed."}},
)
def create_project(
    project_data: ProjectCreate,
    db: Session = Depends(get_db),
) -> Project:
    project = Project(**project_data.model_dump())
    try:
        db.add(project)
        db.commit()
        db.refresh(project)
    except SQLAlchemyError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="A database operation failed.",
        ) from exc
    return project


@router.get(
    "",
    response_model=list[ProjectResponse],
    summary="List projects",
    description="Return all projects, or an empty list when none exist.",
    responses={500: {"description": "A database operation failed."}},
)
def get_projects(db: Session = Depends(get_db)) -> list[Project]:
    try:
        return list(db.scalars(select(Project).order_by(Project.id)).all())
    except SQLAlchemyError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="A database operation failed.",
        ) from exc


@router.get(
    "/{project_id}",
    response_model=ProjectResponse,
    summary="Get a project",
    description="Return a project by its database ID.",
    responses={
        404: {"description": "The requested project was not found."},
        500: {"description": "A database operation failed."},
    },
)
def get_project(project_id: int, db: Session = Depends(get_db)) -> Project:
    try:
        project = db.get(Project, project_id)
    except SQLAlchemyError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="A database operation failed.",
        ) from exc
    if project is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Project with ID {project_id} not found.",
        )
    return project


@router.put(
    "/{project_id}",
    response_model=ProjectResponse,
    summary="Update a project",
    description="Replace a project's name and description.",
    responses={
        404: {"description": "The requested project was not found."},
        500: {"description": "A database operation failed."},
    },
)
def update_project(
    project_id: int,
    project_data: ProjectUpdate,
    db: Session = Depends(get_db),
) -> Project:
    try:
        project = db.get(Project, project_id)
        if project is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Project with ID {project_id} not found.",
            )
        project.name = project_data.name
        project.description = project_data.description
        project.updated_at = datetime.now(timezone.utc)
        db.commit()
        db.refresh(project)
    except SQLAlchemyError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="A database operation failed.",
        ) from exc
    return project


@router.delete(
    "/{project_id}",
    response_model=dict[str, str],
    summary="Delete a project",
    description="Delete a project by its database ID.",
    responses={
        404: {"description": "The requested project was not found."},
        409: {
            "description": (
                "Projects with datasets or model configurations cannot be deleted."
            )
        },
        500: {"description": "A database operation failed."},
    },
)
def delete_project(project_id: int, db: Session = Depends(get_db)) -> dict[str, str]:
    try:
        project = db.get(Project, project_id)
        if project is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Project with ID {project_id} not found.",
            )
        has_datasets = db.scalar(
            select(Dataset.id)
            .where(Dataset.project_id == project_id)
            .limit(1)
        )
        has_model_configs = db.scalar(
            select(ModelConfig.id)
            .where(ModelConfig.project_id == project_id)
            .limit(1)
        )
        has_evaluation_runs = db.scalar(
            select(EvaluationRun.id)
            .where(EvaluationRun.project_id == project_id)
            .limit(1)
        )
        if (
            has_datasets is not None
            or has_model_configs is not None
            or has_evaluation_runs is not None
        ):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    "Cannot delete a project that has datasets, model "
                    "configurations, or evaluation runs."
                ),
            )
        db.delete(project)
        db.commit()
    except SQLAlchemyError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="A database operation failed.",
        ) from exc
    return {"message": "Project deleted successfully."}
