from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import JSONResponse
from pydantic import SecretStr
from sqlalchemy import select, update
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import ModelConfig, ModelExecution, Project
from app.schemas import (
    ModelConfigCreate,
    ModelConfigConnectionTest,
    ModelConfigResponse,
    ModelConfigUpdate,
    ModelConnectionError,
    ModelConnectionDraftResponse,
    ModelConnectionTestErrorResponse,
    ModelConnectionTestResponse,
)
from app.services.credentials import (
    CredentialEncryptionError,
    encrypt_model_api_key,
)
from app.services.llm import LLMIntegrationError, LLMService

router = APIRouter(tags=["Model configurations"])
llm_service = LLMService()


def _encrypt_submitted_api_key(api_key: SecretStr | None) -> str | None:
    if api_key is None or not api_key.get_secret_value():
        return None
    try:
        return encrypt_model_api_key(api_key.get_secret_value())
    except CredentialEncryptionError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc


def _test_connection_draft(
    config_data: ModelConfigConnectionTest,
    model_config_id: int = 0,
    encrypted_api_key: str | None = None,
) -> ModelConnectionDraftResponse | JSONResponse:
    model_config = ModelConfig(
        id=model_config_id,
        project_id=0,
        name="Unsaved model configuration",
        provider=config_data.provider,
        model_identifier=config_data.model_identifier,
        api_base_url=config_data.api_base_url,
        api_key_encrypted=encrypted_api_key,
        parameters=config_data.parameters,
    )
    api_key = (
        config_data.api_key.get_secret_value()
        if config_data.api_key is not None
        else None
    )
    try:
        response = llm_service.test_connection(model_config, api_key_override=api_key)
    except LLMIntegrationError as exc:
        error_response = ModelConnectionTestErrorResponse(
            error=ModelConnectionError(code=exc.code, message=exc.message)
        )
        return JSONResponse(
            status_code=exc.status_code,
            content=error_response.model_dump(),
        )

    return ModelConnectionDraftResponse(
        model_identifier=response.model_identifier,
        duration_ms=response.duration_ms,
    )


@router.post(
    "/model-configs/test-connection",
    response_model=ModelConnectionDraftResponse,
    summary="Test an unsaved model configuration",
    description=(
        "Send a short prompt using the submitted endpoint and key. "
        "The configuration is not persisted."
    ),
    responses={
        422: {
            "model": ModelConnectionTestErrorResponse,
            "description": "The model configuration or identifier is invalid.",
        },
        402: {
            "model": ModelConnectionTestErrorResponse,
            "description": "The provider requires an account balance or top-up.",
        },
        429: {
            "model": ModelConnectionTestErrorResponse,
            "description": "The provider rate limit was reached.",
        },
        502: {
            "model": ModelConnectionTestErrorResponse,
            "description": "The provider rejected the credentials or request.",
        },
        503: {
            "model": ModelConnectionTestErrorResponse,
            "description": "The provider endpoint is unavailable.",
        },
        504: {
            "model": ModelConnectionTestErrorResponse,
            "description": "The provider request timed out.",
        },
    },
)
def test_unsaved_model_connection(
    config_data: ModelConfigConnectionTest,
) -> ModelConnectionDraftResponse | JSONResponse:
    return _test_connection_draft(config_data)


@router.post(
    "/model-configs/{model_config_id}/test-connection-draft",
    response_model=ModelConnectionDraftResponse,
    summary="Test edits to a saved model configuration",
    description=(
        "Test submitted draft settings before saving. If no new API key is "
        "submitted, the saved key is used without returning it."
    ),
    responses={
        404: {"description": "The model configuration was not found."},
        402: {
            "model": ModelConnectionTestErrorResponse,
            "description": "The provider requires an account balance or top-up.",
        },
        422: {
            "model": ModelConnectionTestErrorResponse,
            "description": "The model configuration or identifier is invalid.",
        },
        429: {
            "model": ModelConnectionTestErrorResponse,
            "description": "The provider rate limit was reached.",
        },
        502: {
            "model": ModelConnectionTestErrorResponse,
            "description": "The provider rejected the credentials or request.",
        },
        503: {
            "model": ModelConnectionTestErrorResponse,
            "description": "The provider endpoint is unavailable.",
        },
        504: {
            "model": ModelConnectionTestErrorResponse,
            "description": "The provider request timed out.",
        },
        500: {
            "model": ModelConnectionTestErrorResponse,
            "description": "The stored model credential could not be decrypted.",
        },
    },
)
def test_saved_model_draft_connection(
    model_config_id: int,
    config_data: ModelConfigConnectionTest,
    db: Session = Depends(get_db),
) -> ModelConnectionDraftResponse | JSONResponse:
    try:
        existing_config = db.get(ModelConfig, model_config_id)
    except SQLAlchemyError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="A database operation failed.",
        ) from exc
    if existing_config is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Model configuration with ID {model_config_id} not found.",
        )
    return _test_connection_draft(
        config_data,
        model_config_id=model_config_id,
        encrypted_api_key=existing_config.api_key_encrypted,
    )


@router.post(
    "/model-configs/{model_config_id}/test-connection",
    response_model=ModelConnectionTestResponse,
    summary="Test a model configuration connection",
    description=(
        "Send a short fixed prompt through LiteLLM using the saved configuration. "
        "No dataset test cases are executed."
    ),
    responses={
        404: {"description": "The model configuration was not found."},
        402: {
            "model": ModelConnectionTestErrorResponse,
            "description": "The provider requires an account balance or top-up.",
        },
        422: {
            "model": ModelConnectionTestErrorResponse,
            "description": "The model configuration or identifier is invalid.",
        },
        429: {
            "model": ModelConnectionTestErrorResponse,
            "description": "The provider rate limit was reached.",
        },
        502: {
            "model": ModelConnectionTestErrorResponse,
            "description": "The provider rejected the credentials or request.",
        },
        503: {
            "model": ModelConnectionTestErrorResponse,
            "description": "The provider endpoint is unavailable.",
        },
        504: {
            "model": ModelConnectionTestErrorResponse,
            "description": "The provider request timed out.",
        },
        500: {
            "model": ModelConnectionTestErrorResponse,
            "description": "The stored model credential could not be decrypted.",
        },
    },
)
def test_model_connection(
    model_config_id: int,
    db: Session = Depends(get_db),
) -> ModelConnectionTestResponse | JSONResponse:
    try:
        model_config = db.get(ModelConfig, model_config_id)
    except SQLAlchemyError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="A database operation failed.",
        ) from exc
    if model_config is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Model configuration with ID {model_config_id} not found.",
        )

    try:
        response = llm_service.test_connection(model_config)
    except LLMIntegrationError as exc:
        error_response = ModelConnectionTestErrorResponse(
            error=ModelConnectionError(code=exc.code, message=exc.message)
        )
        return JSONResponse(
            status_code=exc.status_code,
            content=error_response.model_dump(),
        )

    return ModelConnectionTestResponse(
        success=True,
        model_config_id=model_config_id,
        **response.model_dump(),
    )


@router.post(
    "/projects/{project_id}/model-configs",
    response_model=ModelConfigResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Add a model configuration to a project",
    description="Persist model configuration metadata without connecting to a provider.",
    responses={
        404: {"description": "The project was not found."},
        503: {"description": "Secure model credential storage is not configured."},
        500: {"description": "A database operation failed."},
    },
)
def create_model_config(
    project_id: int,
    config_data: ModelConfigCreate,
    db: Session = Depends(get_db),
) -> ModelConfig:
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

    model_config = ModelConfig(
        project_id=project_id,
        **config_data.model_dump(exclude={"api_key"}),
        api_key_encrypted=_encrypt_submitted_api_key(config_data.api_key),
    )
    try:
        db.add(model_config)
        db.commit()
        db.refresh(model_config)
    except SQLAlchemyError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="A database operation failed.",
        ) from exc
    return model_config


@router.get(
    "/projects/{project_id}/model-configs",
    response_model=list[ModelConfigResponse],
    summary="List project model configurations",
    description="Return all model configurations belonging to a project.",
    responses={
        404: {"description": "The project was not found."},
        500: {"description": "A database operation failed."},
    },
)
def list_model_configs(
    project_id: int,
    db: Session = Depends(get_db),
) -> list[ModelConfig]:
    try:
        project = db.get(Project, project_id)
        if project is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Project with ID {project_id} not found.",
            )
        return list(
            db.scalars(
                select(ModelConfig)
                .where(ModelConfig.project_id == project_id)
                .order_by(ModelConfig.id)
            ).all()
        )
    except SQLAlchemyError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="A database operation failed.",
        ) from exc


@router.get(
    "/model-configs/{model_config_id}",
    response_model=ModelConfigResponse,
    summary="Get a model configuration",
    description="Return a model configuration by its ID.",
    responses={
        404: {"description": "The model configuration was not found."},
        500: {"description": "A database operation failed."},
    },
)
def get_model_config(
    model_config_id: int,
    db: Session = Depends(get_db),
) -> ModelConfig:
    try:
        model_config = db.get(ModelConfig, model_config_id)
    except SQLAlchemyError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="A database operation failed.",
        ) from exc
    if model_config is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Model configuration with ID {model_config_id} not found.",
        )
    return model_config


@router.put(
    "/model-configs/{model_config_id}",
    response_model=ModelConfigResponse,
    summary="Update a model configuration",
    description=(
        "Replace model metadata, endpoint, and parameters. A supplied API key "
        "replaces the saved key; an omitted or empty key keeps it."
    ),
    responses={
        404: {"description": "The model configuration was not found."},
        503: {"description": "Secure model credential storage is not configured."},
        500: {"description": "A database operation failed."},
    },
)
def update_model_config(
    model_config_id: int,
    config_data: ModelConfigUpdate,
    db: Session = Depends(get_db),
) -> ModelConfig:
    try:
        model_config = db.get(ModelConfig, model_config_id)
        if model_config is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Model configuration with ID {model_config_id} not found.",
            )
        submitted_api_key = (
            config_data.api_key.get_secret_value()
            if config_data.api_key is not None
            else ""
        )
        encrypted_api_key = (
            _encrypt_submitted_api_key(config_data.api_key)
            if submitted_api_key
            else None
        )
        model_config.name = config_data.name
        model_config.provider = config_data.provider
        model_config.model_identifier = config_data.model_identifier
        model_config.api_base_url = config_data.api_base_url
        model_config.input_token_price = config_data.input_token_price
        model_config.output_token_price = config_data.output_token_price
        model_config.currency = config_data.currency
        if submitted_api_key:
            model_config.api_key_encrypted = encrypted_api_key
        model_config.parameters = config_data.parameters
        model_config.updated_at = datetime.now(timezone.utc)
        db.commit()
        db.refresh(model_config)
    except SQLAlchemyError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="A database operation failed.",
        ) from exc
    return model_config


@router.delete(
    "/model-configs/{model_config_id}",
    response_model=dict[str, str],
    summary="Delete a model configuration",
    description="Delete a model configuration by its ID.",
    responses={
        404: {"description": "The model configuration was not found."},
        500: {"description": "A database operation failed."},
    },
)
def delete_model_config(
    model_config_id: int,
    db: Session = Depends(get_db),
) -> dict[str, str]:
    try:
        model_config = db.get(ModelConfig, model_config_id)
        if model_config is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Model configuration with ID {model_config_id} not found.",
            )
        db.execute(
            update(ModelExecution)
            .where(ModelExecution.model_config_id == model_config_id)
            .values(model_config_id=None)
        )
        db.delete(model_config)
        db.commit()
    except SQLAlchemyError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="A database operation failed.",
        ) from exc
    return {"message": "Model configuration deleted successfully."}
