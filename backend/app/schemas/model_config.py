from datetime import datetime
import re
from typing import Any

from urllib.parse import urlsplit

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    field_serializer,
    field_validator,
)

_SENSITIVE_PARAMETER_KEY = re.compile(
    r"(?:^|_)(?:api_?key|[a-z0-9]+_key|key|token|access_?token|"
    r"refresh_?token|auth_?token|id_?token|client_?secret|shared_?secret|"
    r"secret|password|passwd|credential|credentials|authorization|"
    r"private_?key)(?:_|$)"
)


def _normalize_parameter_key(key: str) -> str:
    separated = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", key)
    return re.sub(r"[^a-zA-Z0-9]+", "_", separated).strip("_").casefold()


def _is_sensitive_parameter_key(key: str) -> bool:
    return _SENSITIVE_PARAMETER_KEY.search(_normalize_parameter_key(key)) is not None


def contains_sensitive_parameter_keys(value: Any) -> bool:
    if isinstance(value, dict):
        return any(
            _is_sensitive_parameter_key(key)
            or contains_sensitive_parameter_keys(item)
            for key, item in value.items()
        )
    if isinstance(value, list):
        return any(contains_sensitive_parameter_keys(item) for item in value)
    return False


def redact_sensitive_parameter_keys(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: redact_sensitive_parameter_keys(item)
            for key, item in value.items()
            if not _is_sensitive_parameter_key(key)
        }
    if isinstance(value, list):
        return [redact_sensitive_parameter_keys(item) for item in value]
    return value


class ModelConfigCreate(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    provider: str = Field(min_length=1, max_length=255)
    model_identifier: str = Field(min_length=1, max_length=255)
    api_base_url: str | None = Field(default=None, max_length=2048)
    api_key: SecretStr | None = Field(
        default=None,
        json_schema_extra={"writeOnly": True},
    )
    input_token_price: float | None = Field(default=None, ge=0)
    output_token_price: float | None = Field(default=None, ge=0)
    currency: str = Field(default="USD", min_length=3, max_length=3, pattern=r"^[A-Z]{3}$")
    parameters: dict[str, Any] = Field(default_factory=dict)

    @field_validator("api_base_url")
    @classmethod
    def validate_api_base_url(cls, value: str | None) -> str | None:
        return _validate_api_base_url(value)

    @field_validator("parameters")
    @classmethod
    def reject_sensitive_parameters(cls, value: dict[str, Any]) -> dict[str, Any]:
        if contains_sensitive_parameter_keys(value):
            raise ValueError(
                "Model parameters must not contain credentials. "
                "Use the API Key field instead."
            )
        return value


class ModelConfigUpdate(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    provider: str = Field(min_length=1, max_length=255)
    model_identifier: str = Field(min_length=1, max_length=255)
    api_base_url: str | None = Field(default=None, max_length=2048)
    api_key: SecretStr | None = Field(
        default=None,
        json_schema_extra={"writeOnly": True},
    )
    input_token_price: float | None = Field(default=None, ge=0)
    output_token_price: float | None = Field(default=None, ge=0)
    currency: str = Field(default="USD", min_length=3, max_length=3, pattern=r"^[A-Z]{3}$")
    parameters: dict[str, Any] = Field(default_factory=dict)

    @field_validator("api_base_url")
    @classmethod
    def validate_api_base_url(cls, value: str | None) -> str | None:
        return _validate_api_base_url(value)

    @field_validator("parameters")
    @classmethod
    def reject_sensitive_parameters(cls, value: dict[str, Any]) -> dict[str, Any]:
        if contains_sensitive_parameter_keys(value):
            raise ValueError(
                "Model parameters must not contain credentials. "
                "Use the API Key field instead."
            )
        return value


class ModelConfigConnectionTest(BaseModel):
    provider: str = Field(min_length=1, max_length=255)
    model_identifier: str = Field(min_length=1, max_length=255)
    api_base_url: str | None = Field(default=None, max_length=2048)
    api_key: SecretStr | None = Field(
        default=None,
        json_schema_extra={"writeOnly": True},
    )
    parameters: dict[str, Any] = Field(default_factory=dict)

    @field_validator("api_base_url")
    @classmethod
    def validate_api_base_url(cls, value: str | None) -> str | None:
        return _validate_api_base_url(value)

    @field_validator("parameters")
    @classmethod
    def reject_sensitive_parameters(cls, value: dict[str, Any]) -> dict[str, Any]:
        if contains_sensitive_parameter_keys(value):
            raise ValueError(
                "Model parameters must not contain credentials. "
                "Use the API Key field instead."
            )
        return value


class ModelConfigResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    project_id: int
    name: str
    provider: str
    model_identifier: str
    api_base_url: str | None
    api_key_configured: bool
    input_token_price: float | None
    output_token_price: float | None
    currency: str
    parameters: dict[str, Any]
    created_at: datetime
    updated_at: datetime

    @field_serializer("parameters")
    def redact_sensitive_parameters(self, value: dict[str, Any]) -> dict[str, Any]:
        return redact_sensitive_parameter_keys(value)


def _validate_api_base_url(value: str | None) -> str | None:
    if value is None or not value.strip():
        return None
    normalized = value.strip()
    parsed = urlsplit(normalized)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.netloc
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError(
            "API Base URL must be an HTTP(S) URL without embedded credentials, "
            "query parameters, or a fragment."
        )
    return normalized.rstrip("/")
