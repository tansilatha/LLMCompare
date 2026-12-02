from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from time import sleep as thread_sleep
from typing import Any
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from fastapi.testclient import TestClient
from cryptography.fernet import Fernet
from pydantic import SecretStr, ValidationError
from litellm import (
    APIConnectionError,
    APIError,
    AuthenticationError,
    BadRequestError,
    NotFoundError,
    RateLimitError,
    ServiceUnavailableError,
    Timeout,
)
from sqlalchemy import create_engine, inspect
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.database import Base, get_db, initialize_database
from app.main import app
from app.models import ModelConfig
from app.schemas.llm import (
    LLMMessage,
    LLMRequest,
    NormalizedLLMResponse,
)
from app.schemas.model_config import (
    ModelConfigCreate,
    ModelConfigConnectionTest,
    ModelConfigResponse,
    ModelConfigUpdate,
)
from app.services.credentials import encrypt_model_api_key
from app.services.llm import LLMIntegrationError, LLMService
from app.services import llm as llm_module


def make_model_config(
    parameters: dict[str, Any] | None = None,
) -> ModelConfig:
    return ModelConfig(
        id=11,
        project_id=3,
        name="Test model",
        provider="openai",
        model_identifier="openai/gpt-4o-mini",
        currency="USD",
        parameters=parameters or {},
    )


class LLMServiceTests(TestCase):
    def setUp(self) -> None:
        self.service = LLMService()
        self.request = LLMRequest(
            messages=[LLMMessage(role="user", content="Explain this briefly.")]
        )
        llm_module._request_throttles.clear()
        settings_patcher = patch.multiple(
            "app.services.llm.settings",
            llm_min_request_interval_seconds=0,
            llm_rate_limit_max_retries=0,
        )
        settings_patcher.start()
        self.addCleanup(settings_patcher.stop)
        self.addCleanup(llm_module._request_throttles.clear)

    @patch("app.services.llm.completion")
    def test_completion_normalizes_response_and_passes_config(self, completion) -> None:
        completion.return_value = {
            "model": "provider-model",
            "choices": [
                {
                    "message": {"content": "A concise response."},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 4,
                "completion_tokens": 5,
                "total_tokens": 9,
            },
        }
        config = make_model_config({"temperature": 0.2, "max_tokens": 500})

        result = self.service.complete(config, self.request)

        self.assertEqual(result.content, "A concise response.")
        self.assertEqual(result.model_identifier, config.model_identifier)
        self.assertEqual(result.model, "provider-model")
        self.assertEqual(result.input_tokens, 4)
        self.assertEqual(result.output_tokens, 5)
        self.assertEqual(result.total_tokens, 9)
        self.assertEqual(result.finish_reason, "stop")
        self.assertGreaterEqual(result.duration_ms, 0)
        completion.assert_called_once()
        call = completion.call_args
        self.assertEqual(call.kwargs["model"], config.model_identifier)
        self.assertEqual(
            call.kwargs["messages"],
            [{"role": "user", "content": "Explain this briefly."}],
        )
        self.assertEqual(call.kwargs["temperature"], 0.2)
        self.assertEqual(call.kwargs["max_tokens"], 500)
        self.assertFalse(call.kwargs["stream"])
        self.assertEqual(call.kwargs["num_retries"], 0)

    @patch("app.services.llm.completion")
    def test_openai_compatible_provider_labels_prefix_unqualified_model_identifier(
        self,
        completion,
    ) -> None:
        completion.return_value = {
            "choices": [{"message": {"content": "A concise response."}}],
        }
        for provider in (
            "openai",
            "OpenAI-compatible",
            "OpenAI Compatible",
            "openai_compatible",
        ):
            with self.subTest(provider=provider):
                completion.reset_mock()
                config = make_model_config()
                config.provider = provider
                config.model_identifier = "free/glm-5.3-flash"

                result = self.service.complete(config, self.request)

                self.assertEqual(
                    completion.call_args.kwargs["model"],
                    "openai/free/glm-5.3-flash",
                )
                self.assertEqual(
                    result.model_identifier,
                    "free/glm-5.3-flash",
                )

    @patch("app.services.llm.completion")
    def test_supported_providers_construct_prefix_once_for_execution_and_connection(
        self,
        completion,
    ) -> None:
        completion.return_value = {
            "choices": [{"message": {"content": "A concise response."}}],
        }
        cases = (
            ("OpenRouter", "nvidia/model:free", "openrouter/nvidia/model:free"),
            (
                "OpenRouter",
                "openrouter/nvidia/model:free",
                "openrouter/nvidia/model:free",
            ),
            (
                "OpenRouter",
                "openrouter/openrouter/nvidia/model:free",
                "openrouter/nvidia/model:free",
            ),
            ("OpenAI", "gpt-4o-mini", "openai/gpt-4o-mini"),
            ("OpenAI", "openai/gpt-4o-mini", "openai/gpt-4o-mini"),
            ("Anthropic", "claude-3-7-sonnet", "anthropic/claude-3-7-sonnet"),
            (
                "Together AI",
                "meta-llama/Model",
                "together_ai/meta-llama/Model",
            ),
            ("Google", "gemini-2.5-flash", "gemini/gemini-2.5-flash"),
        )

        for provider, model_identifier, expected in cases:
            with self.subTest(provider=provider, model_identifier=model_identifier):
                config = make_model_config()
                config.provider = provider
                config.model_identifier = model_identifier

                self.service.complete(config, self.request)
                self.assertEqual(
                    completion.call_args.kwargs["model"],
                    expected,
                )

                completion.reset_mock()
                self.service.test_connection(config)
                self.assertEqual(
                    completion.call_args.kwargs["model"],
                    expected,
                )

    @patch("app.services.llm.completion")
    def test_vendor_model_with_custom_compatible_endpoint_uses_openai_route(
        self,
        completion,
    ) -> None:
        completion.return_value = {
            "choices": [{"message": {"content": "OK"}}],
        }
        config = make_model_config()
        config.provider = "Liquid AI"
        config.model_identifier = "liquid/lfm-3-1.7b:free"
        config.api_base_url = "https://models.example/api/v1"
        config.api_key_encrypted = "encrypted-credential"
        config.parameters = {"temperature": 0.3}

        with patch(
            "app.services.llm.decrypt_model_api_key",
            return_value="liquid-test-key",
        ):
            result = self.service.test_connection(config)

        self.assertEqual(result.content, "OK")
        call = completion.call_args.kwargs
        self.assertEqual(
            call["model"],
            "openai/liquid/lfm-3-1.7b:free",
        )
        self.assertEqual(call["api_base"], config.api_base_url)
        self.assertEqual(call["api_key"], "liquid-test-key")
        self.assertEqual(call["temperature"], 0.3)
        self.assertEqual(call["messages"], [{"role": "user", "content": "Reply with OK."}])

    @patch("app.services.llm.completion")
    def test_missing_provider_metadata_is_normalized_as_none(self, completion) -> None:
        completion.return_value = {
            "choices": [{"message": {"content": "No usage metadata."}}],
        }

        result = self.service.complete(make_model_config(), self.request)

        self.assertEqual(result.content, "No usage metadata.")
        self.assertIsNone(result.model)
        self.assertIsNone(result.input_tokens)
        self.assertIsNone(result.output_tokens)
        self.assertIsNone(result.total_tokens)
        self.assertIsNone(result.finish_reason)

    @patch("app.services.llm.completion")
    def test_connection_test_uses_a_small_fixed_prompt(self, completion) -> None:
        completion.return_value = {
            "choices": [{"message": {"content": "OK"}}],
        }

        config = make_model_config()
        with patch.object(
            self.service,
            "complete",
            wraps=self.service.complete,
        ) as complete:
            result = self.service.test_connection(config)

        complete.assert_called_once()
        self.assertIs(complete.call_args.args[0], config)
        self.assertEqual(complete.call_args.kwargs["default_max_tokens"], 8)
        self.assertEqual(result.content, "OK")
        call = completion.call_args
        self.assertEqual(call.kwargs["messages"], [{"role": "user", "content": "Reply with OK."}])
        self.assertEqual(call.kwargs["max_tokens"], 8)

    @patch("app.services.llm.completion")
    def test_encrypted_model_credential_and_custom_endpoint_are_used(self, completion) -> None:
        completion.return_value = {
            "choices": [{"message": {"content": "OK"}}],
        }
        key = Fernet.generate_key().decode("ascii")
        with patch(
            "app.services.credentials.settings.model_credential_encryption_key",
            SecretStr(key),
        ):
            config = make_model_config()
            config.provider = "OpenAI-compatible"
            config.model_identifier = "vendor/custom-chat-model"
            config.api_base_url = "https://models.example/v1"
            config.api_key_encrypted = encrypt_model_api_key("private-model-key")

            self.service.complete(config, self.request)

        self.assertEqual(
            completion.call_args.kwargs["model"],
            "openai/vendor/custom-chat-model",
        )
        self.assertEqual(
            completion.call_args.kwargs["api_key"],
            "private-model-key",
        )
        self.assertEqual(
            completion.call_args.kwargs["api_base"],
            "https://models.example/v1",
        )
        self.assertEqual(
            completion.call_args.kwargs["messages"],
            [{"role": "user", "content": "Explain this briefly."}],
        )

    @patch("app.services.llm.completion")
    def test_judge_configuration_does_not_inherit_model_credentials(self, completion) -> None:
        from app.services.deepeval_adapter import LiteLLMJudge

        completion.return_value = {
            "choices": [{"message": {"content": "Judge response."}}],
        }
        LiteLLMJudge(
            "judge/provider-model",
            llm_service=self.service,
        ).generate("Evaluate this answer.")

        self.assertNotIn("api_key", completion.call_args.kwargs)

    def test_invalid_or_credential_like_parameters_are_rejected(self) -> None:
        for parameters in (
            {"api_key": "do-not-log-this"},
            {"nested": [{"openaiApiKey": "do-not-log-this"}]},
            {"model": "different/model"},
            {"messages": []},
            {"stream": True},
        ):
            with self.subTest(parameters=parameters):
                with patch("app.services.llm.completion") as completion:
                    with self.assertRaises(LLMIntegrationError) as raised:
                        self.service.complete(
                            make_model_config(parameters),
                            self.request,
                        )
                self.assertEqual(raised.exception.status_code, 422)
                completion.assert_not_called()

    def test_provider_errors_are_mapped_without_exposing_provider_text(self) -> None:
        cases = (
            (
                AuthenticationError(
                    "upstream credential detail",
                    llm_provider="openai",
                    model="openai/gpt-4o-mini",
                ),
                "provider_authentication_failed",
                502,
            ),
            (
                RateLimitError(
                    "upstream rate limit detail",
                    llm_provider="openai",
                    model="openai/gpt-4o-mini",
                ),
                "provider_rate_limited",
                429,
            ),
            (
                APIError(
                    429,
                    "upstream rate limit detail",
                    llm_provider="openai",
                    model="openai/gpt-4o-mini",
                ),
                "provider_rate_limited",
                429,
            ),
            (
                Timeout(
                    "upstream timeout detail",
                    model="openai/gpt-4o-mini",
                    llm_provider="openai",
                ),
                "provider_timeout",
                504,
            ),
            (
                APIConnectionError(
                    "upstream network detail",
                    llm_provider="openai",
                    model="openai/gpt-4o-mini",
                ),
                "provider_connection_failed",
                503,
            ),
            (
                NotFoundError(
                    "upstream model detail",
                    model="openai/invalid-model",
                    llm_provider="openai",
                ),
                "model_not_found",
                422,
            ),
            (
                BadRequestError(
                    "upstream request detail",
                    model="openai/gpt-4o-mini",
                    llm_provider="openai",
                ),
                "invalid_model_configuration",
                422,
            ),
            (
                ServiceUnavailableError(
                    "upstream unavailable detail",
                    llm_provider="openai",
                    model="openai/gpt-4o-mini",
                ),
                "provider_unavailable",
                503,
            ),
            (
                APIError(
                    402,
                    "upstream billing detail",
                    llm_provider="openai",
                    model="openai/free/glm-5.3-flash",
                ),
                "provider_payment_required",
                402,
            ),
        )
        for provider_error, expected_code, expected_status in cases:
            with self.subTest(expected_code=expected_code):
                with patch(
                    "app.services.llm.completion",
                    side_effect=provider_error,
                ):
                    with self.assertRaises(LLMIntegrationError) as raised:
                        self.service.complete(make_model_config(), self.request)
                self.assertEqual(raised.exception.code, expected_code)
                self.assertEqual(raised.exception.status_code, expected_status)
                self.assertNotIn("upstream", raised.exception.message)

    @patch("app.services.llm.completion")
    def test_rate_limit_has_clear_message_and_redacted_diagnostics(
        self,
        completion,
    ) -> None:
        api_key = "private-rate-limit-key"
        bearer_token = "provider-bearer-token"
        error = RateLimitError(
            f"Rate limited api_key={api_key}; Bearer {bearer_token}",
            model="openai/custom-model",
            llm_provider="openai",
        )
        error.body = {
            "error": {
                "message": f"Limit reached for key {api_key}",
                "api_key": api_key,
                "access_token": bearer_token,
            }
        }
        completion.side_effect = error
        config = make_model_config()
        config.api_base_url = (
            "https://models.example/v1?token=endpoint-query-secret"
        )

        with self.assertLogs("app.services.llm", level="WARNING") as captured:
            with self.assertRaises(LLMIntegrationError) as raised:
                self.service.complete(
                    config,
                    self.request,
                    api_key_override=api_key,
                )

        self.assertEqual(raised.exception.code, "provider_rate_limited")
        self.assertEqual(raised.exception.status_code, 429)
        self.assertIn("Wait before retrying", raised.exception.message)
        self.assertIn("check your provider's quota", raised.exception.message)
        diagnostics = "\n".join(captured.output)
        self.assertIn("status_code=429", diagnostics)
        self.assertIn("exception_type=RateLimitError", diagnostics)
        self.assertNotIn(api_key, diagnostics)
        self.assertNotIn(bearer_token, diagnostics)
        self.assertNotIn("endpoint-query-secret", diagnostics)

    @patch("app.services.llm.sleep")
    @patch("app.services.llm.completion")
    def test_rate_limit_retries_with_bounded_exponential_backoff(
        self,
        completion,
        mocked_sleep,
    ) -> None:
        completion.side_effect = [
            RateLimitError(
                "provider rate limit",
                model="openai/gpt-4o-mini",
                llm_provider="openai",
            ),
            {
                "choices": [{"message": {"content": "Recovered response."}}],
            },
        ]
        with patch.multiple(
            "app.services.llm.settings",
            llm_rate_limit_max_retries=2,
            llm_rate_limit_base_delay_seconds=1.0,
            llm_rate_limit_max_delay_seconds=2.0,
        ):
            result = self.service.complete(make_model_config(), self.request)

        self.assertEqual(result.content, "Recovered response.")
        self.assertEqual(completion.call_count, 2)
        self.assertEqual(len(mocked_sleep.call_args_list), 1)
        self.assertAlmostEqual(
            mocked_sleep.call_args.args[0],
            1.0,
            places=2,
        )
        for call in completion.call_args_list:
            self.assertEqual(call.kwargs["num_retries"], 0)

    @patch("app.services.llm.sleep")
    @patch("app.services.llm.completion")
    def test_rate_limit_retries_are_bounded_and_exhaustion_is_preserved(
        self,
        completion,
        mocked_sleep,
    ) -> None:
        rate_limit = RateLimitError(
            "provider quota reached",
            model="openai/gpt-4o-mini",
            llm_provider="openai",
        )
        completion.side_effect = [rate_limit] * 5
        with patch.multiple(
            "app.services.llm.settings",
            llm_rate_limit_max_retries=2,
            llm_rate_limit_base_delay_seconds=1.0,
            llm_rate_limit_max_delay_seconds=2.0,
        ):
            with self.assertRaises(LLMIntegrationError) as raised:
                self.service.complete(make_model_config(), self.request)

        self.assertEqual(completion.call_count, 3)
        self.assertEqual(len(mocked_sleep.call_args_list), 2)
        self.assertAlmostEqual(mocked_sleep.call_args_list[0].args[0], 1.0, places=2)
        self.assertAlmostEqual(mocked_sleep.call_args_list[1].args[0], 2.0, places=2)
        self.assertEqual(raised.exception.code, "provider_rate_limited")

    def test_retry_after_header_is_honored_with_a_configured_cap(self) -> None:
        error = RateLimitError(
            "provider quota reached",
            model="openai/gpt-4o-mini",
            llm_provider="openai",
        )
        error.response = SimpleNamespace(headers={"Retry-After": "9"})
        with patch.multiple(
            "app.services.llm.settings",
            llm_rate_limit_base_delay_seconds=1.0,
            llm_rate_limit_max_delay_seconds=3.0,
        ):
            delay = LLMService._rate_limit_delay(error, retry_number=1)

        self.assertEqual(delay, 3.0)

    def test_concurrent_requests_for_same_endpoint_are_serialized(self) -> None:
        active_requests = 0
        max_active_requests = 0
        active_lock = Lock()

        def fake_completion(**kwargs):
            nonlocal active_requests, max_active_requests
            with active_lock:
                active_requests += 1
                max_active_requests = max(max_active_requests, active_requests)
            thread_sleep(0.02)
            with active_lock:
                active_requests -= 1
            return {"choices": [{"message": {"content": "OK"}}]}

        configs = [make_model_config(), make_model_config()]
        with patch("app.services.llm.completion", side_effect=fake_completion):
            with ThreadPoolExecutor(max_workers=2) as executor:
                results = list(
                    executor.map(
                        lambda config: self.service.complete(
                            config,
                            self.request,
                        ),
                        configs,
                    )
                )
        self.assertEqual([result.content for result in results], ["OK", "OK"])
        self.assertEqual(max_active_requests, 1)

    @patch("app.services.llm.sleep")
    @patch("app.services.llm.completion")
    def test_configured_minimum_interval_delays_following_request(
        self,
        completion,
        mocked_sleep,
    ) -> None:
        completion.return_value = {
            "choices": [{"message": {"content": "OK"}}],
        }
        config = make_model_config()
        with patch(
            "app.services.llm.settings.llm_min_request_interval_seconds",
            2.0,
        ):
            self.service.complete(config, self.request)
            self.service.complete(config, self.request)

        self.assertEqual(completion.call_count, 2)
        self.assertEqual(len(mocked_sleep.call_args_list), 1)
        self.assertAlmostEqual(
            mocked_sleep.call_args.args[0],
            2.0,
            places=2,
        )

    @patch("app.services.llm.completion")
    def test_provider_error_diagnostics_redact_secrets(self, completion) -> None:
        api_key = "private-provider-key"
        bearer_token = "session-token-that-is-not-the-api-key"
        error = BadRequestError(
            f"Rejected api_key={api_key}; "
            f"Authorization: Bearer {bearer_token}",
            model="openai/custom-model",
            llm_provider="openai",
        )
        error.body = {
            "error": {
                "message": f"Provider rejected credential {api_key}.",
                "api_key": api_key,
                "access_token": bearer_token,
            }
        }
        completion.side_effect = error
        config = make_model_config()
        config.provider = "OpenAI-compatible"
        config.model_identifier = "custom-model"
        config.api_base_url = (
            "https://models.example/v1?token=endpoint-query-secret"
        )

        with self.assertLogs("app.services.llm", level="WARNING") as captured:
            with self.assertRaises(LLMIntegrationError) as raised:
                self.service.complete(
                    config,
                    self.request,
                    api_key_override=api_key,
                )

        diagnostic = "\n".join(captured.output)
        self.assertIn("provider=OpenAI-compatible", diagnostic)
        self.assertIn("model=custom-model", diagnostic)
        self.assertIn("api_base=https://models.example/v1", diagnostic)
        self.assertIn("status_code=400", diagnostic)
        self.assertIn("exception_type=BadRequestError", diagnostic)
        self.assertIn("response_body=", diagnostic)
        self.assertIn("[REDACTED]", diagnostic)
        self.assertNotIn(api_key, diagnostic)
        self.assertNotIn(bearer_token, diagnostic)
        self.assertNotIn("endpoint-query-secret", diagnostic)
        self.assertNotIn(api_key, raised.exception.message)

    @patch("app.services.llm.completion")
    def test_empty_provider_choices_fail_explicitly(self, completion) -> None:
        completion.return_value = {"choices": []}

        with self.assertRaises(LLMIntegrationError) as raised:
            self.service.complete(make_model_config(), self.request)

        self.assertEqual(raised.exception.code, "invalid_provider_response")

    @patch("app.services.llm.completion")
    def test_missing_completion_content_reports_safe_response_metadata(
        self,
        completion,
    ) -> None:
        config = make_model_config()
        model_name = "nvidia/nemotron-3.5-lightning:free"
        for content in (None, ""):
            with self.subTest(content=content):
                completion.return_value = {
                    "model": model_name,
                    "choices": [
                        {
                            "message": {
                                "content": content,
                                "reasoning": "private reasoning text",
                            },
                            "finish_reason": "length",
                        }
                    ],
                    "usage": {
                        "completion_tokens": 100,
                        "completion_tokens_details": {
                            "reasoning_tokens": 100,
                        },
                    },
                }

                with self.assertRaises(LLMIntegrationError) as raised:
                    self.service.complete(config, self.request)

                error = raised.exception
                self.assertEqual(error.code, "invalid_provider_response")
                self.assertIn(f"model={model_name}", error.message)
                self.assertIn("finish_reason=length", error.message)
                self.assertIn("completion_tokens=100", error.message)
                self.assertIn("reasoning_tokens=100", error.message)
                self.assertNotIn("private reasoning text", error.message)


class ModelConfigCredentialTests(TestCase):
    def test_model_pricing_must_be_nonnegative_and_currency_uppercase(self) -> None:
        for schema in (ModelConfigCreate, ModelConfigUpdate):
            valid = {
                "name": "Priced model",
                "provider": "openai",
                "model_identifier": "openai/gpt-4o-mini",
                "input_token_price": 0,
                "output_token_price": 0.25,
                "currency": "USD",
            }
            self.assertEqual(schema(**valid).input_token_price, 0)
            for invalid in (
                {**valid, "input_token_price": -0.01},
                {**valid, "output_token_price": -1},
                {**valid, "currency": "usd"},
            ):
                with self.subTest(schema=schema.__name__, invalid=invalid):
                    with self.assertRaises(ValidationError):
                        schema(**invalid)

    def test_sensitive_parameter_keys_rejected_but_model_options_are_allowed(self) -> None:
        for schema in (ModelConfigCreate, ModelConfigUpdate):
            valid = schema(
                name="Example",
                provider="openai",
                model_identifier="openai/gpt-4o-mini",
                parameters={
                    "max_tokens": 100,
                    "max_completion_tokens": 80,
                    "temperature": 0.3,
                },
            )
            self.assertEqual(valid.parameters["max_tokens"], 100)

            with self.subTest(schema=schema.__name__):
                with self.assertRaises(ValidationError):
                    schema(
                        name="Example",
                        provider="openai",
                        model_identifier="openai/gpt-4o-mini",
                        parameters={"client_secret": "never-store-this"},
                    )

    def test_response_redacts_credentials_already_in_persisted_data(self) -> None:
        config = make_model_config(
            {
                "max_tokens": 100,
                "api_key": "never-return-this",
                "nested": {"accessToken": "never-return-this-either"},
            }
        )
        config.created_at = datetime.now(timezone.utc)
        config.updated_at = datetime.now(timezone.utc)

        response = ModelConfigResponse.model_validate(config).model_dump()

        self.assertEqual(response["parameters"], {"max_tokens": 100, "nested": {}})
        self.assertNotIn("never-return-this", str(response))

    def test_endpoint_url_rejects_credentials_and_query_parameters(self) -> None:
        for endpoint in (
            "https://user:password@provider.example/v1",
            "https://provider.example/v1?api_key=secret",
            "ftp://provider.example/v1",
        ):
            with self.subTest(endpoint=endpoint):
                with self.assertRaises(ValidationError):
                    ModelConfigConnectionTest(
                        provider="openai",
                        model_identifier="openai-compatible/model",
                        api_base_url=endpoint,
                    )


class PhaseRegressionAndConnectionRouteTests(TestCase):
    def setUp(self) -> None:
        self.engine = create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        Base.metadata.create_all(bind=self.engine)
        self.session_factory = sessionmaker(bind=self.engine, autoflush=False)

        def override_get_db():
            with self.session_factory() as session:
                yield session

        app.dependency_overrides[get_db] = override_get_db
        self.client = TestClient(app)

    def tearDown(self) -> None:
        app.dependency_overrides.pop(get_db, None)
        self.engine.dispose()

    def test_database_initialization_adds_credential_columns_to_existing_tables(self) -> None:
        legacy_engine = create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        try:
            with legacy_engine.begin() as connection:
                connection.exec_driver_sql(
                    "CREATE TABLE model_configs (id INTEGER PRIMARY KEY)"
                )
                connection.exec_driver_sql(
                    "CREATE TABLE model_executions (id INTEGER PRIMARY KEY)"
                )

            initialize_database(bind=legacy_engine)

            inspector = inspect(legacy_engine)
            self.assertTrue(
                {
                    "api_base_url",
                    "api_key_encrypted",
                    "input_token_price",
                    "output_token_price",
                    "currency",
                }.issubset(
                    {column["name"] for column in inspector.get_columns("model_configs")}
                )
            )
            self.assertTrue(
                {
                    "api_base_url_snapshot",
                    "api_key_encrypted_snapshot",
                    "input_token_price_snapshot",
                    "output_token_price_snapshot",
                    "currency_snapshot",
                }.issubset(
                    {
                        column["name"]
                        for column in inspector.get_columns("model_executions")
                    }
                )
            )
            for table, expected_columns in {
                "datasets": {"task_type", "positive_label"},
                "test_cases": {
                    "expected_label",
                    "label_category",
                    "context",
                },
                "evaluation_runs": {
                    "task_type_snapshot",
                    "positive_label_snapshot",
                },
                "execution_results": {
                    "expected_label_snapshot",
                    "label_category_snapshot",
                    "context_snapshot",
                    "request_cost",
                    "cost_currency",
                    "cost_status",
                    "cost_reason",
                },
            }.items():
                self.assertTrue(
                    expected_columns.issubset(
                        {
                            column["name"]
                            for column in inspector.get_columns(table)
                        }
                    ),
                    table,
                )
            self.assertIn("model_metric_aggregates", inspector.get_table_names())
        finally:
            legacy_engine.dispose()

    def test_existing_project_dataset_and_model_config_workflow(self) -> None:
        self.assertEqual(self.client.get("/").status_code, 200)
        self.assertEqual(self.client.get("/health").json(), {"status": "healthy"})

        project_response = self.client.post(
            "/projects",
            json={"name": "Regression project", "description": "temporary"},
        )
        self.assertEqual(project_response.status_code, 201)
        project_id = project_response.json()["id"]
        self.assertEqual(self.client.get(f"/projects/{project_id}").status_code, 200)
        self.assertEqual(self.client.get("/projects").status_code, 200)

        dataset_response = self.client.post(
            f"/projects/{project_id}/datasets",
            files={
                "file": (
                    "test-cases.csv",
                    b"input,expected_output\nQuestion,Answer\n",
                    "text/csv",
                )
            },
        )
        self.assertEqual(dataset_response.status_code, 201)
        dataset_id = dataset_response.json()["id"]
        self.assertEqual(
            self.client.get(f"/projects/{project_id}/datasets").status_code,
            200,
        )
        self.assertEqual(self.client.get(f"/datasets/{dataset_id}").status_code, 200)
        cases_response = self.client.get(
            f"/datasets/{dataset_id}/test-cases"
        )
        self.assertEqual(cases_response.status_code, 200)
        self.assertEqual(cases_response.json()[0]["input"], "Question")
        self.assertEqual(cases_response.json()[0]["expected_output"], "Answer")

        model_response = self.client.post(
            f"/projects/{project_id}/model-configs",
            json={
                "name": "Regression model",
                "provider": "openai",
                "model_identifier": "openai/gpt-4o-mini",
                "input_token_price": 0.15,
                "output_token_price": 0.6,
                "currency": "USD",
                "parameters": {"max_tokens": 50},
            },
        )
        self.assertEqual(model_response.status_code, 201)
        self.assertEqual(model_response.json()["input_token_price"], 0.15)
        self.assertEqual(model_response.json()["output_token_price"], 0.6)
        self.assertEqual(model_response.json()["currency"], "USD")
        model_config_id = model_response.json()["id"]
        self.assertEqual(
            self.client.get(
                f"/projects/{project_id}/model-configs"
            ).status_code,
            200,
        )
        self.assertEqual(
            self.client.get(f"/model-configs/{model_config_id}").status_code,
            200,
        )
        update_response = self.client.put(
            f"/model-configs/{model_config_id}",
            json={
                "name": "Updated model",
                "provider": "openai",
                "model_identifier": "openai/gpt-4o-mini",
                "input_token_price": 0,
                "output_token_price": None,
                "currency": "USD",
                "parameters": {"max_tokens": 25},
            },
        )
        self.assertEqual(update_response.status_code, 200)
        self.assertEqual(update_response.json()["parameters"]["max_tokens"], 25)
        self.assertEqual(update_response.json()["input_token_price"], 0)
        self.assertIsNone(update_response.json()["output_token_price"])
        self.assertEqual(self.client.delete(f"/projects/{project_id}").status_code, 409)
        self.assertEqual(
            self.client.delete(f"/model-configs/{model_config_id}").status_code,
            200,
        )
        self.assertEqual(self.client.delete(f"/projects/{project_id}").status_code, 409)

    def test_dataset_accepts_optional_classification_and_context_fields(self) -> None:
        project = self.client.post(
            "/projects",
            json={"name": "Structured dataset", "description": None},
        )
        project_id = project.json()["id"]
        response = self.client.post(
            f"/projects/{project_id}/datasets",
            data={
                "task_type": "classification",
                "positive_label": "positive",
            },
            files={
                "file": (
                    "classified.csv",
                    (
                        b'input,expected_output,expected_label,label_category,context\n'
                        b'"Classify this review",,positive,sentiment,'
                        b'"[""The review shows positive sentiment."",""The author praises it.""]"\n'
                        b'"Classify that review",,negative,sentiment,'
                        b'"A negative review passage."\n'
                    ),
                    "text/csv",
                )
            },
        )

        self.assertEqual(response.status_code, 201, response.text)
        dataset = response.json()
        self.assertEqual(dataset["task_type"], "classification")
        self.assertEqual(dataset["positive_label"], "positive")
        cases = self.client.get(
            f"/datasets/{dataset['id']}/test-cases"
        ).json()
        self.assertEqual(cases[0]["expected_label"], "positive")
        self.assertEqual(cases[0]["label_category"], "sentiment")
        self.assertEqual(
            cases[0]["context"],
            [
                "The review shows positive sentiment.",
                "The author praises it.",
            ],
        )
        self.assertEqual(cases[1]["context"], ["A negative review passage."])

    def test_dataset_rejects_positive_label_not_in_ground_truth(self) -> None:
        project = self.client.post(
            "/projects",
            json={"name": "Invalid label dataset", "description": None},
        )
        response = self.client.post(
            f"/projects/{project.json()['id']}/datasets",
            data={
                "task_type": "classification",
                "positive_label": "maybe",
            },
            files={
                "file": (
                    "invalid.csv",
                    b"input,expected_label\nClassify,yes\n",
                    "text/csv",
                )
            },
        )
        self.assertEqual(response.status_code, 422)

    def test_connection_endpoint_success_error_not_found_and_openapi(self) -> None:
        project = self.client.post(
            "/projects",
            json={"name": "Connection tests", "description": None},
        )
        project_id = project.json()["id"]
        model_response = self.client.post(
            f"/projects/{project_id}/model-configs",
            json={
                "name": "Connection model",
                "provider": "openai",
                "model_identifier": "openai/gpt-4o-mini",
                "parameters": {"max_tokens": 10},
            },
        )
        model_config_id = model_response.json()["id"]
        normalized = NormalizedLLMResponse(
            model_identifier="openai/gpt-4o-mini",
            model="provider-model",
            content="OK",
            input_tokens=2,
            output_tokens=1,
            total_tokens=3,
            finish_reason="stop",
            duration_ms=12.5,
        )
        endpoint = f"/model-configs/{model_config_id}/test-connection"

        with patch(
            "app.routers.model_configs.llm_service.test_connection",
            return_value=normalized,
        ):
            success = self.client.post(endpoint)
        self.assertEqual(success.status_code, 200)
        self.assertEqual(success.json()["success"], True)
        self.assertEqual(success.json()["content"], "OK")
        self.assertEqual(success.json()["model_config_id"], model_config_id)

        with patch(
            "app.routers.model_configs.llm_service.test_connection",
            side_effect=LLMIntegrationError(
                "provider_authentication_failed",
                "Provider authentication failed. Configure valid credentials "
                "in the backend environment.",
                502,
            ),
        ):
            failure = self.client.post(endpoint)
        self.assertEqual(failure.status_code, 502)
        self.assertEqual(
            failure.json()["error"]["code"],
            "provider_authentication_failed",
        )
        self.assertNotIn("api_key", str(failure.json()).casefold())

        missing = self.client.post("/model-configs/9999/test-connection")
        self.assertEqual(missing.status_code, 404)

        openapi = self.client.get("/openapi.json").json()
        operation = openapi["paths"][
            "/model-configs/{model_config_id}/test-connection"
        ]["post"]
        self.assertIn("200", operation["responses"])
        self.assertIn("422", operation["responses"])
        self.assertNotIn("requestBody", operation)
        input_schema = openapi["components"]["schemas"]["ModelConfigCreate"]
        response_schema = openapi["components"]["schemas"]["ModelConfigResponse"]
        self.assertTrue(input_schema["properties"]["api_key"]["writeOnly"])
        self.assertNotIn("api_key", response_schema["properties"])
        self.assertNotIn("api_key_encrypted", response_schema["properties"])

    @patch("app.services.llm.completion")
    def test_saved_liquid_ai_test_connection_uses_custom_openai_route(
        self,
        completion,
    ) -> None:
        project = self.client.post(
            "/projects",
            json={"name": "Liquid AI connection", "description": None},
        )
        project_id = project.json()["id"]
        master_key = Fernet.generate_key().decode("ascii")
        endpoint = "https://models.example/api/v1"
        api_key = "private-liquid-model-key"
        completion.return_value = {
            "choices": [{"message": {"content": "OK"}}],
        }

        with patch(
            "app.services.credentials.settings.model_credential_encryption_key",
            SecretStr(master_key),
        ):
            model_response = self.client.post(
                f"/projects/{project_id}/model-configs",
                json={
                    "name": "Liquid AI",
                    "provider": "Liquid AI",
                    "model_identifier": "liquid/lfm-3-1.7b:free",
                    "api_base_url": endpoint,
                    "api_key": api_key,
                    "parameters": {"temperature": 0.3},
                },
            )
            self.assertEqual(model_response.status_code, 201)
            connection = self.client.post(
                f"/model-configs/{model_response.json()['id']}/test-connection"
            )

        self.assertEqual(connection.status_code, 200)
        self.assertNotIn(api_key, str(connection.json()))
        call = completion.call_args.kwargs
        self.assertEqual(
            call["model"],
            "openai/liquid/lfm-3-1.7b:free",
        )
        self.assertEqual(call["api_base"], endpoint)
        self.assertEqual(call["api_key"], api_key)
        self.assertEqual(call["temperature"], 0.3)
        self.assertEqual(
            call["messages"],
            [{"role": "user", "content": "Reply with OK."}],
        )

    def test_unsaved_connection_test_is_write_only_and_never_persists_key(self) -> None:
        project = self.client.post(
            "/projects",
            json={"name": "Draft model test", "description": None},
        )
        project_id = project.json()["id"]
        normalized = NormalizedLLMResponse(
            model_identifier="openai-compatible/model",
            model="provider-model",
            content="Must not be returned from the draft test.",
            input_tokens=2,
            output_tokens=1,
            total_tokens=3,
            finish_reason="stop",
            duration_ms=8.5,
        )
        payload = {
            "provider": "openai",
            "model_identifier": "openai-compatible/model",
            "api_base_url": "https://provider.example/v1",
            "api_key": "draft-only-private-key",
            "parameters": {"temperature": 0.1},
        }
        with patch(
            "app.routers.model_configs.llm_service.test_connection",
            return_value=normalized,
        ) as test_connection:
            response = self.client.post(
                "/model-configs/test-connection",
                json=payload,
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["success"], True)
        self.assertNotIn("content", response.json())
        self.assertNotIn("api_key", str(response.json()).casefold())
        tested_config = test_connection.call_args.args[0]
        self.assertEqual(tested_config.api_base_url, payload["api_base_url"])
        self.assertEqual(
            test_connection.call_args.kwargs["api_key_override"],
            payload["api_key"],
        )
        self.assertEqual(
            self.client.get(
                f"/projects/{project_id}/model-configs"
            ).json(),
            [],
        )

        invalid = self.client.post(
            "/model-configs/test-connection",
            json={**payload, "api_base_url": "ftp://invalid.example"},
        )
        self.assertEqual(invalid.status_code, 422)
        self.assertNotIn(payload["api_key"], str(invalid.json()))

    def test_saved_model_key_is_encrypted_rotatable_and_never_returned(self) -> None:
        project = self.client.post(
            "/projects",
            json={"name": "Encrypted model key", "description": None},
        )
        project_id = project.json()["id"]
        master_key = Fernet.generate_key().decode("ascii")
        payload = {
            "name": "Private-key model",
            "provider": "openai",
            "model_identifier": "openai-compatible/model",
            "api_base_url": "https://provider.example/v1",
            "api_key": "first-private-key",
            "parameters": {},
        }
        with patch(
            "app.services.credentials.settings.model_credential_encryption_key",
            SecretStr(master_key),
        ):
            created = self.client.post(
                f"/projects/{project_id}/model-configs",
                json=payload,
            )
            self.assertEqual(created.status_code, 201)
            self.assertTrue(created.json()["api_key_configured"])
            self.assertNotIn("api_key", created.json())
            self.assertNotIn(payload["api_key"], str(created.json()))

            model_id = created.json()["id"]
            with self.session_factory() as db:
                stored = db.get(ModelConfig, model_id)
                assert stored is not None
                encrypted_key = stored.api_key_encrypted
                assert encrypted_key is not None
                self.assertNotEqual(encrypted_key, payload["api_key"])
                self.assertNotIn(payload["api_key"], encrypted_key)

            fetched = self.client.get(f"/model-configs/{model_id}")
            self.assertNotIn(payload["api_key"], str(fetched.json()))

            metadata_update = {
                key: value
                for key, value in payload.items()
                if key != "api_key"
            }
            preserved = self.client.put(
                f"/model-configs/{model_id}",
                json=metadata_update,
            )
            self.assertEqual(preserved.status_code, 200)
            with self.session_factory() as db:
                stored = db.get(ModelConfig, model_id)
                assert stored is not None
                self.assertEqual(stored.api_key_encrypted, encrypted_key)

            update_payload = {
                **metadata_update,
                "api_key": "replacement-private-key",
            }
            updated = self.client.put(
                f"/model-configs/{model_id}",
                json=update_payload,
            )
            self.assertEqual(updated.status_code, 200)
            self.assertNotIn("api_key", updated.json())
            self.assertNotIn("replacement-private-key", str(updated.json()))
            with self.session_factory() as db:
                stored = db.get(ModelConfig, model_id)
                assert stored is not None
                assert stored.api_key_encrypted is not None
                self.assertNotEqual(stored.api_key_encrypted, encrypted_key)
                self.assertNotIn("replacement-private-key", stored.api_key_encrypted)

    def test_edit_connection_test_uses_saved_key_without_saving_draft(self) -> None:
        project = self.client.post(
            "/projects",
            json={"name": "Edit test key reuse", "description": None},
        )
        project_id = project.json()["id"]
        master_key = Fernet.generate_key().decode("ascii")
        with patch(
            "app.services.credentials.settings.model_credential_encryption_key",
            SecretStr(master_key),
        ):
            created = self.client.post(
                f"/projects/{project_id}/model-configs",
                json={
                    "name": "Saved model",
                    "provider": "openai",
                    "model_identifier": "openai-compatible/model",
                    "api_base_url": "https://old-provider.example/v1",
                    "api_key": "existing-private-key",
                },
            )
        model_id = created.json()["id"]
        with self.session_factory() as db:
            stored = db.get(ModelConfig, model_id)
            assert stored is not None
            encrypted_key = stored.api_key_encrypted
            assert encrypted_key is not None

        normalized = NormalizedLLMResponse(
            model_identifier="openai-compatible/updated-model",
            model="updated-model",
            content="Must not be returned.",
            input_tokens=None,
            output_tokens=None,
            total_tokens=None,
            finish_reason=None,
            duration_ms=4.0,
        )
        with patch(
            "app.routers.model_configs.llm_service.test_connection",
            return_value=normalized,
        ) as test_connection:
            response = self.client.post(
                f"/model-configs/{model_id}/test-connection-draft",
                json={
                    "provider": "openai",
                    "model_identifier": "openai-compatible/updated-model",
                    "api_base_url": "https://updated-provider.example/v1",
                    "parameters": {},
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertNotIn("content", response.json())
        self.assertNotIn("existing-private-key", str(response.json()))
        tested_config = test_connection.call_args.args[0]
        self.assertEqual(tested_config.api_key_encrypted, encrypted_key)
        self.assertEqual(
            tested_config.api_base_url,
            "https://updated-provider.example/v1",
        )
        with self.session_factory() as db:
            stored = db.get(ModelConfig, model_id)
            assert stored is not None
            self.assertEqual(stored.api_key_encrypted, encrypted_key)
            self.assertEqual(stored.api_base_url, "https://old-provider.example/v1")

    def test_saving_a_key_requires_encryption_configuration(self) -> None:
        project = self.client.post(
            "/projects",
            json={"name": "Missing encryption key", "description": None},
        )
        with patch(
            "app.services.credentials.settings.model_credential_encryption_key",
            None,
        ):
            response = self.client.post(
                f"/projects/{project.json()['id']}/model-configs",
                json={
                    "name": "Keyed model",
                    "provider": "openai",
                    "model_identifier": "openai/gpt-4o-mini",
                    "api_key": "must-not-be-persisted",
                },
            )
        self.assertEqual(response.status_code, 503)
        self.assertNotIn("must-not-be-persisted", str(response.json()))


if __name__ == "__main__":
    import unittest

    unittest.main()
