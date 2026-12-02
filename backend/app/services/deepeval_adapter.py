import asyncio
import logging
from typing import TypeVar

from deepeval.models import DeepEvalBaseLLM
from pydantic import BaseModel, ValidationError

from app.models import ModelConfig
from app.schemas.llm import LLMMessage, LLMRequest
from app.services.llm import LLMIntegrationError, LLMService

SchemaType = TypeVar("SchemaType", bound=BaseModel)
logger = logging.getLogger(__name__)


class LiteLLMJudge(DeepEvalBaseLLM):
    def __init__(
        self,
        model_identifier: str,
        llm_service: LLMService | None = None,
    ) -> None:
        self._model_config = ModelConfig(
            id=0,
            project_id=0,
            name="EvalSuite evaluation judge",
            provider="litellm",
            model_identifier=model_identifier,
            parameters={},
        )
        self._llm_service = llm_service or LLMService()

    def load_model(self) -> ModelConfig:
        return self._model_config

    def get_model_name(self) -> str:
        return f"EvalSuite LiteLLM judge ({self._model_config.model_identifier})"

    def generate(
        self,
        prompt: str,
        schema: type[SchemaType] | None = None,
    ) -> str | SchemaType:
        response = self._llm_service.complete(
            self.load_model(),
            LLMRequest(messages=[LLMMessage(role="user", content=prompt)]),
        )
        if response.content is None:
            raise ValueError("The judge returned no text content.")
        if schema is None:
            return response.content
        try:
            return schema.model_validate_json(response.content)
        except ValidationError as exc:
            validation_issues = sorted(
                {
                    ".".join(str(part) for part in error["loc"])
                    + ":"
                    + str(error["type"])
                    for error in exc.errors(
                        include_input=False,
                        include_context=False,
                    )
                }
            )
            logger.warning(
                "Judge response did not match its schema: schema=%s issues=%s",
                schema.__name__,
                ",".join(validation_issues)[:500],
            )
            raise LLMIntegrationError(
                "invalid_judge_response",
                "The evaluation judge returned a response in an unexpected "
                "format.",
                502,
            ) from exc

    async def a_generate(
        self,
        prompt: str,
        schema: type[SchemaType] | None = None,
    ) -> str | SchemaType:
        return await asyncio.to_thread(self.generate, prompt, schema)
