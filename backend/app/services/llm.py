import json
import logging
import re
from collections.abc import Mapping
from datetime import datetime
from decimal import Decimal
from email.utils import parsedate_to_datetime
from threading import Lock
from time import monotonic, perf_counter, sleep
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from litellm import completion, provider_list
from litellm.exceptions import (
    APIConnectionError,
    APIError,
    AuthenticationError,
    BadRequestError,
    NotFoundError,
    RateLimitError,
    ServiceUnavailableError,
    Timeout,
)

from app.config import settings
from app.models import ModelConfig
from app.schemas.llm import LLMMessage, LLMRequest, NormalizedLLMResponse
from app.schemas.model_config import contains_sensitive_parameter_keys
from app.services.credentials import (
    CredentialEncryptionError,
    decrypt_model_api_key,
)

logger = logging.getLogger(__name__)

_SENSITIVE_FIELD_PATTERN = re.compile(
    r"(?i)(?:api[_-]?key|authorization|access[_-]?token|refresh[_-]?token|"
    r"auth[_-]?token|token|secret|password|credential)"
)
_SENSITIVE_TEXT_PATTERNS = (
    re.compile(r"(?i)\b(Bearer|Basic)\s+\S+"),
    re.compile(
        r"""(?i)(\b(?:api[_-]?key|authorization|access[_-]?token|"""
        r"""refresh[_-]?token|auth[_-]?token|secret|password|credential)\b"""
        r"""\s*[:=]\s*)(?:"[^"]*"|'[^']*'|[^\s,;]+)"""
    ),
    re.compile(r"(?i)\b(?:sk|pk)-[A-Za-z0-9_-]{8,}\b"),
    re.compile(
        r"(?i)([?&](?:api[_-]?key|key|token|secret|authorization)=)[^&\s]+"
    ),
)
_MAX_DIAGNOSTIC_LENGTH = 2000
_LITELLM_PROVIDER_PREFIXES = {
    "".join(
        character
        for character in str(getattr(provider, "value", provider)).casefold()
        if character.isalnum()
    ): str(getattr(provider, "value", provider)).casefold()
    for provider in provider_list
}
_LITELLM_PROVIDER_NAMES = set(_LITELLM_PROVIDER_PREFIXES)
_PROVIDER_PREFIX_ALIASES = {
    "amazonbedrock": "bedrock",
    "azureopenai": "azure",
    "google": "gemini",
    "googleai": "gemini",
    "googlevertexai": "vertex_ai",
    "vertexai": "vertex_ai",
}


class _RequestThrottle:
    def __init__(self) -> None:
        self.lock = Lock()
        self.next_request_at = 0.0


_request_throttles: dict[str, _RequestThrottle] = {}
_request_throttles_lock = Lock()


class LLMIntegrationError(Exception):
    def __init__(self, code: str, message: str, status_code: int) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


class LLMService:
    def complete(
        self,
        model_config: ModelConfig,
        request: LLMRequest,
        default_max_tokens: int | None = None,
        api_key_override: str | None = None,
    ) -> NormalizedLLMResponse:
        parameters = dict(model_config.parameters or {})
        if contains_sensitive_parameter_keys(parameters):
            raise LLMIntegrationError(
                "invalid_model_configuration",
                "Model parameters contain a credential-like field. "
                "Use the API Key field to configure model credentials.",
                422,
            )
        if {"model", "messages", "api_base"}.intersection(parameters):
            raise LLMIntegrationError(
                "invalid_model_configuration",
                "Model parameters cannot override the model identifier, endpoint, "
                "or messages.",
                422,
            )
        if parameters.get("stream"):
            raise LLMIntegrationError(
                "invalid_model_configuration",
                "Streaming is not supported by the normalized response interface.",
                422,
            )

        parameters["stream"] = False
        parameters.setdefault("timeout", settings.llm_request_timeout_seconds)
        parameters.setdefault("num_retries", 0)
        if default_max_tokens is not None and not {
            "max_tokens",
            "max_completion_tokens",
        }.intersection(parameters):
            parameters["max_tokens"] = default_max_tokens

        if model_config.api_base_url:
            parameters["api_base"] = model_config.api_base_url
        try:
            if api_key_override is not None:
                parameters["api_key"] = api_key_override
            elif model_config.api_key_encrypted:
                parameters["api_key"] = decrypt_model_api_key(
                    model_config.api_key_encrypted
                )
        except CredentialEncryptionError as exc:
            raise LLMIntegrationError(
                "stored_credential_unavailable",
                str(exc),
                500,
            ) from exc

        messages = [
            {"role": message.role, "content": message.content}
            for message in request.messages
        ]
        litellm_model_identifier = self._litellm_model_identifier(
            model_config.provider,
            model_config.model_identifier,
            model_config.api_base_url,
        )

        started_at = perf_counter()
        try:
            response = self._complete_with_rate_limit_retries(
                model_config,
                model=litellm_model_identifier,
                messages=messages,
                parameters=parameters,
            )
        except AuthenticationError as exc:
            raise self._mapped_error(
                model_config,
                exc,
                "provider_authentication_failed",
                "Provider authentication failed. Configure valid credentials "
                "for this model or the evaluation judge.",
                502,
                api_key=parameters.get("api_key"),
            ) from exc
        except RateLimitError as exc:
            raise self._mapped_error(
                model_config,
                exc,
                "provider_rate_limited",
                "The provider rate limit was reached. Wait before retrying "
                "or check your provider's quota.",
                429,
                api_key=parameters.get("api_key"),
            ) from exc
        except Timeout as exc:
            raise self._mapped_error(
                model_config,
                exc,
                "provider_timeout",
                "The model provider request timed out.",
                504,
                api_key=parameters.get("api_key"),
            ) from exc
        except APIConnectionError as exc:
            raise self._mapped_error(
                model_config,
                exc,
                "provider_connection_failed",
                "Could not connect to the configured model endpoint.",
                503,
                api_key=parameters.get("api_key"),
            ) from exc
        except NotFoundError as exc:
            raise self._mapped_error(
                model_config,
                exc,
                "model_not_found",
                "The configured model was not found or is unsupported.",
                422,
                api_key=parameters.get("api_key"),
            ) from exc
        except BadRequestError as exc:
            raise self._mapped_error(
                model_config,
                exc,
                "invalid_model_configuration",
                "The provider rejected the model configuration or request.",
                422,
                api_key=parameters.get("api_key"),
            ) from exc
        except ServiceUnavailableError as exc:
            raise self._mapped_error(
                model_config,
                exc,
                "provider_unavailable",
                "The model provider is temporarily unavailable.",
                503,
                api_key=parameters.get("api_key"),
            ) from exc
        except APIError as exc:
            if exc.status_code == 429:
                raise self._mapped_error(
                    model_config,
                    exc,
                    "provider_rate_limited",
                    "The provider rate limit was reached. Wait before retrying "
                    "or check your provider's quota.",
                    429,
                    api_key=parameters.get("api_key"),
                ) from exc
            if exc.status_code == 402:
                raise self._mapped_error(
                    model_config,
                    exc,
                    "provider_payment_required",
                    "The provider requires an account top-up or available "
                    "balance before requests can be made.",
                    402,
                    api_key=parameters.get("api_key"),
                ) from exc
            raise self._mapped_error(
                model_config,
                exc,
                "provider_error",
                "The model provider returned an error.",
                502,
                api_key=parameters.get("api_key"),
            ) from exc

        duration_ms = (perf_counter() - started_at) * 1000
        return self._normalize_response(
            response,
            model_config.model_identifier,
            duration_ms,
        )

    def _complete_with_rate_limit_retries(
        self,
        model_config: ModelConfig,
        *,
        model: str,
        messages: list[dict[str, str]],
        parameters: dict[str, Any],
    ) -> Any:
        throttle = self._get_request_throttle(model_config)
        retry_limit = settings.llm_rate_limit_max_retries
        retry_number = 0

        with throttle.lock:
            while True:
                wait_seconds = max(
                    0.0,
                    throttle.next_request_at - monotonic(),
                )
                if wait_seconds > 0:
                    sleep(wait_seconds)
                throttle.next_request_at = (
                    monotonic()
                    + settings.llm_min_request_interval_seconds
                )

                try:
                    return completion(
                        model=model,
                        messages=messages,
                        **parameters,
                    )
                except (RateLimitError, APIError) as exc:
                    if not self._is_rate_limit_error(exc):
                        raise

                    retry_number += 1
                    delay_seconds = self._rate_limit_delay(
                        exc,
                        retry_number,
                    )
                    throttle.next_request_at = max(
                        throttle.next_request_at,
                        monotonic() + delay_seconds,
                    )
                    if retry_number > retry_limit:
                        raise

                    logger.warning(
                        "LLM rate limit retry scheduled: config_id=%s "
                        "attempt=%s max_retries=%s delay_seconds=%.2f",
                        model_config.id,
                        retry_number,
                        retry_limit,
                        delay_seconds,
                    )

    @staticmethod
    def _get_request_throttle(
        model_config: ModelConfig,
    ) -> _RequestThrottle:
        provider = "".join(
            character
            for character in model_config.provider.casefold()
            if character.isalnum()
        )
        endpoint = LLMService._safe_api_base_url(model_config.api_base_url)
        key = endpoint or provider
        with _request_throttles_lock:
            throttle = _request_throttles.get(key)
            if throttle is None:
                throttle = _RequestThrottle()
                _request_throttles[key] = throttle
            return throttle

    @staticmethod
    def _is_rate_limit_error(error: Exception) -> bool:
        return isinstance(error, RateLimitError) or (
            isinstance(error, APIError) and error.status_code == 429
        )

    @staticmethod
    def _rate_limit_delay(
        error: Exception,
        retry_number: int,
    ) -> float:
        max_delay = settings.llm_rate_limit_max_delay_seconds
        exponential_delay = min(
            settings.llm_rate_limit_base_delay_seconds
            * (2 ** (retry_number - 1)),
            max_delay,
        )
        retry_after = LLMService._retry_after_seconds(error)
        if retry_after is not None:
            exponential_delay = max(exponential_delay, retry_after)
        return min(exponential_delay, max_delay)

    @staticmethod
    def _retry_after_seconds(error: Exception) -> float | None:
        response = getattr(error, "response", None)
        headers = getattr(response, "headers", None)
        if not isinstance(headers, Mapping):
            return None

        retry_after = next(
            (
                str(value)
                for key, value in headers.items()
                if str(key).casefold() == "retry-after"
            ),
            None,
        )
        if retry_after is None:
            return None

        try:
            return max(0.0, float(retry_after))
        except ValueError:
            try:
                retry_at = parsedate_to_datetime(retry_after)
            except (TypeError, ValueError, OverflowError):
                return None
            if retry_at.tzinfo is None:
                return None
            return max(
                0.0,
                (retry_at - datetime.now(retry_at.tzinfo)).total_seconds(),
            )

    def test_connection(
        self,
        model_config: ModelConfig,
        api_key_override: str | None = None,
    ) -> NormalizedLLMResponse:
        return self.complete(
            model_config,
            LLMRequest(
                messages=[
                    LLMMessage(role="user", content="Reply with OK.")
                ]
            ),
            default_max_tokens=8,
            api_key_override=api_key_override,
        )

    @staticmethod
    def _mapped_error(
        model_config: ModelConfig,
        error: Exception,
        code: str,
        message: str,
        status_code: int,
        api_key: Any = None,
    ) -> LLMIntegrationError:
        response = getattr(error, "response", None)
        response_status = getattr(response, "status_code", None)
        response_body = getattr(error, "body", None)
        if response_body is None and response is not None:
            response_body = getattr(response, "text", None)
        sensitive_values = (
            (api_key,) if isinstance(api_key, str) and api_key else ()
        )
        logger.warning(
            "LLM request failed: config_id=%s code=%s provider=%s model=%s "
            "api_base=%s api_key_configured=%s status_code=%s "
            "response_status=%s exception_type=%s error=%s response_body=%s",
            model_config.id,
            code,
            LLMService._safe_diagnostic_text(
                model_config.provider,
                sensitive_values,
            ),
            LLMService._safe_diagnostic_text(
                model_config.model_identifier,
                sensitive_values,
            ),
            LLMService._safe_api_base_url(model_config.api_base_url),
            bool(api_key),
            (
                getattr(error, "status_code", None)
                if getattr(error, "status_code", None) is not None
                else response_status
            ),
            response_status,
            type(error).__name__,
            LLMService._safe_diagnostic_text(str(error), sensitive_values),
            LLMService._safe_diagnostic_text(response_body, sensitive_values),
        )
        return LLMIntegrationError(code, message, status_code)

    @staticmethod
    def _litellm_model_identifier(
        provider: str,
        model_identifier: str,
        api_base_url: str | None = None,
    ) -> str:
        normalized_provider = "".join(
            character
            for character in provider.casefold()
            if character.isalnum()
        )
        provider_prefix = _PROVIDER_PREFIX_ALIASES.get(
            normalized_provider,
            _LITELLM_PROVIDER_PREFIXES.get(normalized_provider),
        )
        uses_openai_route = normalized_provider in {
            "openai",
            "openaicompatible",
        }
        if (
            not uses_openai_route
            and api_base_url
            and provider_prefix is None
        ):
            uses_openai_route = True
        if uses_openai_route:
            if normalized_provider not in {"openai", "openaicompatible"}:
                model_namespace = model_identifier.partition("/")[0].casefold()
                normalized_namespace = "".join(
                    character
                    for character in model_namespace
                    if character.isalnum()
                )
                if normalized_namespace in _LITELLM_PROVIDER_NAMES:
                    return model_identifier
            return LLMService._ensure_provider_prefix("openai", model_identifier)
        if provider_prefix is not None:
            return LLMService._ensure_provider_prefix(
                provider_prefix,
                model_identifier,
            )
        return model_identifier

    @staticmethod
    def _ensure_provider_prefix(
        provider_prefix: str,
        model_identifier: str,
    ) -> str:
        normalized_prefix = provider_prefix.casefold()
        normalized_identifier = model_identifier
        while normalized_identifier.casefold().startswith(
            f"{normalized_prefix}/"
        ):
            normalized_identifier = normalized_identifier[
                len(normalized_prefix) + 1 :
            ]
        return f"{normalized_prefix}/{normalized_identifier}"

    @classmethod
    def _safe_diagnostic_text(
        cls,
        value: Any,
        sensitive_values: tuple[str, ...],
    ) -> str | None:
        if value is None:
            return None
        safe_value = cls._redact_diagnostic_value(value, sensitive_values)
        if isinstance(safe_value, str):
            return safe_value[:_MAX_DIAGNOSTIC_LENGTH]
        return json.dumps(safe_value, default=str)[:_MAX_DIAGNOSTIC_LENGTH]

    @classmethod
    def _redact_diagnostic_value(
        cls,
        value: Any,
        sensitive_values: tuple[str, ...],
    ) -> Any:
        if isinstance(value, Mapping):
            return {
                str(key): (
                    "[REDACTED]"
                    if _SENSITIVE_FIELD_PATTERN.search(str(key))
                    else cls._redact_diagnostic_value(item, sensitive_values)
                )
                for key, item in value.items()
            }
        if isinstance(value, (list, tuple)):
            return [
                cls._redact_diagnostic_value(item, sensitive_values)
                for item in value
            ]
        if value is None or isinstance(value, (bool, int, float)):
            return value
        if not isinstance(value, str):
            return cls._redact_diagnostic_value(str(value), sensitive_values)

        try:
            parsed_value = json.loads(value)
        except json.JSONDecodeError:
            parsed_value = None
        if isinstance(parsed_value, (dict, list)):
            return cls._redact_diagnostic_value(parsed_value, sensitive_values)

        redacted_value = value
        for sensitive_value in sensitive_values:
            redacted_value = redacted_value.replace(
                sensitive_value,
                "[REDACTED]",
            )
        for pattern in _SENSITIVE_TEXT_PATTERNS:
            redacted_value = pattern.sub(
                lambda match: (
                    f"{match.group(1)} [REDACTED]"
                    if match.lastindex and match.lastindex >= 1
                    else "[REDACTED]"
                ),
                redacted_value,
            )
        return redacted_value

    @staticmethod
    def _safe_api_base_url(api_base_url: str | None) -> str | None:
        if api_base_url is None:
            return None
        try:
            parsed_url = urlsplit(api_base_url)
            hostname = parsed_url.hostname
            port = parsed_url.port
        except ValueError:
            return "[invalid endpoint]"
        if hostname is None:
            return "[invalid endpoint]"
        if ":" in hostname:
            hostname = f"[{hostname}]"
        netloc = f"{hostname}:{port}" if port is not None else hostname
        return urlunsplit(
            (parsed_url.scheme, netloc, parsed_url.path, "", "")
        )

    @classmethod
    def _normalize_response(
        cls,
        response: Any,
        model_identifier: str,
        duration_ms: float,
    ) -> NormalizedLLMResponse:
        choices = cls._get(response, "choices")
        choice = choices[0] if choices else None
        if choice is None:
            raise LLMIntegrationError(
                "invalid_provider_response",
                "The provider returned no completion choices.",
                502,
            )

        message = cls._get(choice, "message")
        content = cls._get(message, "content")
        usage = cls._get(response, "usage")
        reported_model = cls._get(response, "model")
        finish_reason = cls._get(choice, "finish_reason")
        prompt_details = cls._get(usage, "prompt_tokens_details")
        completion_details = cls._get(usage, "completion_tokens_details")
        cached_input_tokens = cls._optional_int(
            cls._get(prompt_details, "cached_tokens")
        )
        if cached_input_tokens is None:
            cached_input_tokens = cls._optional_int(
                cls._get(usage, "cache_read_input_tokens")
            )
        cache_creation_input_tokens = cls._optional_int(
            cls._get(usage, "cache_creation_input_tokens")
        )
        if cache_creation_input_tokens is None:
            cache_creation_input_tokens = cls._optional_int(
                cls._get(prompt_details, "cache_creation_tokens")
            )
        reasoning_tokens = cls._optional_int(
            cls._get(usage, "reasoning_tokens")
        )
        if reasoning_tokens is None:
            reasoning_tokens = cls._optional_int(
                cls._get(completion_details, "reasoning_tokens")
            )
        provider_reported_cost = cls._optional_decimal(
            cls._get(usage, "cost")
        )
        if provider_reported_cost is None:
            provider_reported_cost = cls._optional_decimal(
                cls._get(response, "cost")
            )
        if not isinstance(content, str) or not content.strip():
            model_name = (
                reported_model
                if isinstance(reported_model, str)
                else model_identifier
            )
            response_details = [f"model={model_name}"]
            if finish_reason is not None:
                response_details.append(f"finish_reason={finish_reason}")
            completion_tokens = cls._optional_int(
                cls._get(usage, "completion_tokens")
            )
            if completion_tokens is not None:
                response_details.append(
                    f"completion_tokens={completion_tokens}"
                )
            reasoning_tokens = cls._optional_int(reasoning_tokens)
            if reasoning_tokens is not None:
                response_details.append(
                    f"reasoning_tokens={reasoning_tokens}"
                )

            raise LLMIntegrationError(
                "invalid_provider_response",
                "The provider returned no text content ("
                + ", ".join(response_details)
                + ").",
                502,
            )

        return NormalizedLLMResponse(
            model_identifier=model_identifier,
            model=reported_model if isinstance(reported_model, str) else None,
            content=content,
            input_tokens=cls._optional_int(cls._get(usage, "prompt_tokens")),
            output_tokens=cls._optional_int(cls._get(usage, "completion_tokens")),
            total_tokens=cls._optional_int(cls._get(usage, "total_tokens")),
            cached_input_tokens=cached_input_tokens,
            cache_creation_input_tokens=cache_creation_input_tokens,
            reasoning_tokens=reasoning_tokens,
            provider_reported_cost=provider_reported_cost,
            finish_reason=finish_reason if isinstance(finish_reason, str) else None,
            duration_ms=duration_ms,
        )

    @staticmethod
    def _get(value: Any, key: str) -> Any:
        if isinstance(value, Mapping):
            return value.get(key)
        return getattr(value, key, None)

    @staticmethod
    def _optional_int(value: Any) -> int | None:
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        return None

    @staticmethod
    def _optional_decimal(value: Any) -> Decimal | None:
        if value is None or isinstance(value, bool):
            return None
        try:
            decimal_value = Decimal(str(value))
        except (ValueError, ArithmeticError):
            return None
        if not decimal_value.is_finite() or decimal_value < 0:
            return None
        return decimal_value
