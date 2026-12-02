from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.config import settings
from app.database import initialize_database
from app.routers.dashboard import router as dashboard_router
from app.routers.datasets import router as datasets_router
from app.routers.comparisons import router as comparisons_router
from app.routers.evaluation_runs import router as evaluation_runs_router
from app.routers.evaluations import router as evaluations_router
from app.routers.model_configs import router as model_configs_router
from app.routers.orchestrations import router as orchestrations_router
from app.routers.projects import router as projects_router
from app.routers.recommendations import router as recommendations_router


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    initialize_database()
    yield


app = FastAPI(
    title=settings.app_name,
    description="An AI model evaluation and comparison platform.",
    version=settings.app_version,
    debug=settings.debug,
    lifespan=lifespan,
)
app.include_router(projects_router)
app.include_router(dashboard_router)
app.include_router(datasets_router)
app.include_router(model_configs_router)
app.include_router(evaluation_runs_router)
app.include_router(evaluations_router)
app.include_router(comparisons_router)
app.include_router(orchestrations_router)
app.include_router(recommendations_router)


@app.get("/")
def root() -> dict[str, str]:
    return {"message": f"Welcome to {settings.app_name}", "status": "running"}


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "healthy"}
