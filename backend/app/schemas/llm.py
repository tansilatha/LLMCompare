from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class LLMMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class LLMRequest(BaseModel):
    messages: list[LLMMessage] = Field(min_length=1)


class NormalizedLLMResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    model_identifier: str
    model: str | None
    content: str | None
    input_tokens: int | None
    output_tokens: int | None
    total_tokens: int | None
    cached_input_tokens: int | None = None
    cache_creation_input_tokens: int | None = None
    reasoning_tokens: int | None = None
    provider_reported_cost: Decimal | None = None
    finish_reason: str | None
    duration_ms: float


class ModelConnectionTestResponse(NormalizedLLMResponse):
    success: Literal[True] = True
    model_config_id: int


class ModelConnectionDraftResponse(BaseModel):
    success: Literal[True] = True
    model_identifier: str
    duration_ms: float


class ModelConnectionError(BaseModel):
    code: str
    message: str


class ModelConnectionTestErrorResponse(BaseModel):
    success: Literal[False] = False
    error: ModelConnectionError
