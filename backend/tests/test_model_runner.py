from decimal import Decimal
import csv
from io import StringIO
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from time import sleep
from unittest import TestCase
from unittest.mock import Mock, patch

from cryptography.fernet import Fernet
from fastapi.testclient import TestClient
from litellm import RateLimitError
from pydantic import SecretStr
from sqlalchemy import create_engine, delete, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.database import Base, get_db
from app.main import app
from app.models import (
    Dataset,
    EvaluationRun,
    ExecutionResult,
    ModelConfig,
    ModelExecution,
    ModelMetricAggregate,
    TestCase as DatasetTestCase,
)
from app.routers import evaluation_runs as evaluation_runs_router
from app.schemas.llm import LLMRequest, NormalizedLLMResponse
from app.services.llm import LLMIntegrationError, LLMService
from app.services.model_runner import ModelRunner


class MockLLMService(LLMService):
    def __init__(self) -> None:
        self.complete_mock = Mock()

    def complete(
        self,
        model_config: ModelConfig,
        request: LLMRequest,
        default_max_tokens: int | None = None,
    ) -> NormalizedLLMResponse:
        return self.complete_mock(
            model_config,
            request,
            default_max_tokens=default_max_tokens,
        )


class ModelRunnerApiTests(TestCase):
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
        self.original_runner = evaluation_runs_router.model_runner
        self.llm_service = MockLLMService()
        self.runner = ModelRunner(
            session_factory=self.session_factory,
            llm_service=self.llm_service,
        )
        evaluation_runs_router.model_runner = self.runner

    def tearDown(self) -> None:
        evaluation_runs_router.model_runner = self.original_runner
        app.dependency_overrides.pop(get_db, None)
        self.engine.dispose()

    def _create_project_and_dataset(
        self,
        name: str,
        questions: list[tuple[str, str | None]],
    ) -> tuple[int, int]:
        project = self.client.post(
            "/projects",
            json={"name": name, "description": None},
        )
        self.assertEqual(project.status_code, 201)
        project_id = project.json()["id"]

        csv_buffer = StringIO()
        writer = csv.writer(csv_buffer)
        writer.writerow(["input", "expected_output"])
        for question, expected in questions:
            writer.writerow([question, expected or ""])
        dataset = self.client.post(
            f"/projects/{project_id}/datasets",
            files={
                "file": (
                    "runner-cases.csv",
                    csv_buffer.getvalue().encode("utf-8"),
                    "text/csv",
                )
            },
        )
        self.assertEqual(dataset.status_code, 201)
        return project_id, dataset.json()["id"]

    def _create_model_config(self, project_id: int, name: str) -> int:
        response = self.client.post(
            f"/projects/{project_id}/model-configs",
            json={
                "name": name,
                "provider": "openai",
                "model_identifier": "openai/gpt-4o-mini",
                "parameters": {"temperature": 0.1, "max_tokens": 40},
            },
        )
        self.assertEqual(response.status_code, 201)
        return response.json()["id"]

    @staticmethod
    def _response(content: str, tokens: int = 5) -> NormalizedLLMResponse:
        return NormalizedLLMResponse(
            model_identifier="openai/gpt-4o-mini",
            model="provider-model",
            content=content,
            input_tokens=tokens - 2,
            output_tokens=2,
            total_tokens=tokens,
            finish_reason="stop",
            duration_ms=13.0,
        )

    def test_multiple_models_and_cases_persist_results_and_progress(self) -> None:
        project_id, dataset_id = self._create_project_and_dataset(
            "Successful run",
            [("Question one?", "Answer one."), ("Question two?", None)],
        )
        model_ids = [
            self._create_model_config(project_id, "Model A"),
            self._create_model_config(project_id, "Model B"),
        ]
        self.llm_service.complete_mock.side_effect = [
            self._response("A1"),
            self._response("A2"),
            self._response("B1"),
            self._response("B2"),
        ]

        started = self.client.post(
            f"/projects/{project_id}/evaluation-runs",
            json={
                "dataset_id": dataset_id,
                "model_config_ids": model_ids,
                "metric_names": ["answer_relevancy"],
            },
        )

        self.assertEqual(started.status_code, 202)
        self.assertEqual(started.json()["status"], "pending")
        self.assertEqual(started.json()["total_executions"], 4)
        self.assertEqual(len(started.json()["model_executions"]), 2)
        run_id = started.json()["id"]

        run = self.client.get(f"/evaluation-runs/{run_id}")
        self.assertEqual(run.status_code, 200)
        self.assertEqual(run.json()["status"], "completed")
        self.assertEqual(run.json()["completed_executions"], 4)
        self.assertEqual(run.json()["failed_executions"], 0)
        self.assertEqual(
            [model["status"] for model in run.json()["model_executions"]],
            ["completed", "completed"],
        )
        self.assertEqual(
            self.client.get(
                f"/projects/{project_id}/evaluation-runs"
            ).json()[0]["id"],
            run_id,
        )

        model_execution_id = run.json()["model_executions"][0]["id"]
        model_execution = self.client.get(
            f"/evaluation-runs/{run_id}/model-executions/{model_execution_id}"
        )
        self.assertEqual(model_execution.status_code, 200)
        self.assertEqual(model_execution.json()["model_config_id"], model_ids[0])
        self.assertEqual(model_execution.json()["completed_executions"], 2)

        results = self.client.get(f"/evaluation-runs/{run_id}/results")
        self.assertEqual(results.status_code, 200)
        self.assertEqual(len(results.json()), 4)
        first_result = results.json()[0]
        self.assertEqual(first_result["input"], "Question one?")
        self.assertEqual(first_result["expected_output"], "Answer one.")
        self.assertEqual(first_result["actual_output"], "A1")
        self.assertEqual(first_result["model_identifier"], "openai/gpt-4o-mini")
        self.assertEqual(first_result["input_tokens"], 3)
        self.assertEqual(first_result["output_tokens"], 2)
        self.assertEqual(first_result["total_tokens"], 5)
        self.assertEqual(first_result["duration_ms"], 13.0)
        self.assertEqual(first_result["status"], "succeeded")
        self.assertIsNone(first_result["request_cost"])
        self.assertEqual(first_result["cost_currency"], "USD")
        self.assertEqual(first_result["cost_status"], "missing_data")

        filtered = self.client.get(
            f"/evaluation-runs/{run_id}/results",
            params={
                "model_execution_id": model_execution_id,
                "test_case_id": first_result["test_case_id"],
                "limit": 1,
            },
        )
        self.assertEqual(filtered.status_code, 200)
        self.assertEqual(len(filtered.json()), 1)
        self.assertEqual(
            filtered.json()[0]["model_execution_id"],
            model_execution_id,
        )
        self.assertEqual(self.llm_service.complete_mock.call_count, 4)
        with self.session_factory() as db:
            aggregate = db.scalar(
                select(ModelMetricAggregate).where(
                    ModelMetricAggregate.model_execution_id == model_execution_id
                )
            )
            assert aggregate is not None
            self.assertEqual(aggregate.execution_status, "available")
            self.assertEqual(aggregate.token_usage_status, "available")
            self.assertEqual(aggregate.prompt_tokens, 6)
            self.assertEqual(aggregate.completion_tokens, 4)
            self.assertEqual(aggregate.total_tokens, 10)
            self.assertEqual(aggregate.average_latency_ms, 13.0)
            self.assertEqual(aggregate.total_latency_ms, 26.0)
            self.assertEqual(aggregate.cost_status, "missing_data")

    def test_invalid_project_dataset_and_model_selections_are_rejected(self) -> None:
        project_id, dataset_id = self._create_project_and_dataset(
            "Validation project",
            [("Question?", "Answer.")],
        )
        other_project_id, other_dataset_id = self._create_project_and_dataset(
            "Other project",
            [("Other question?", None)],
        )
        own_config_id = self._create_model_config(project_id, "Owned config")
        foreign_config_id = self._create_model_config(other_project_id, "Foreign config")
        valid_payload = {
            "dataset_id": dataset_id,
            "model_config_ids": [own_config_id],
            "metric_names": ["answer_relevancy"],
        }

        self.assertEqual(
            self.client.post(
                "/projects/99999/evaluation-runs",
                json=valid_payload,
            ).status_code,
            404,
        )
        self.assertEqual(
            self.client.post(
                f"/projects/{project_id}/evaluation-runs",
                json={
                    "dataset_id": other_dataset_id,
                    "model_config_ids": [own_config_id],
                    "metric_names": ["answer_relevancy"],
                },
            ).status_code,
            404,
        )
        for invalid_ids in ([99999], [foreign_config_id], [own_config_id, own_config_id]):
            with self.subTest(model_config_ids=invalid_ids):
                response = self.client.post(
                    f"/projects/{project_id}/evaluation-runs",
                    json={
                        "dataset_id": dataset_id,
                        "model_config_ids": invalid_ids,
                        "metric_names": ["answer_relevancy"],
                    },
                )
                self.assertEqual(response.status_code, 422)

    def test_partial_failures_continue_and_record_timeout_details(self) -> None:
        project_id, dataset_id = self._create_project_and_dataset(
            "Partial failure run",
            [("First?", "First answer."), ("Second?", None), ("Third?", None)],
        )
        model_id = self._create_model_config(project_id, "Partial model")
        self.llm_service.complete_mock.side_effect = [
            self._response("First result"),
            LLMIntegrationError(
                "provider_timeout",
                "The model provider request timed out.",
                504,
            ),
            self._response("Third result"),
        ]

        started = self.client.post(
            f"/projects/{project_id}/evaluation-runs",
            json={
                "dataset_id": dataset_id,
                "model_config_ids": [model_id],
                "metric_names": ["answer_relevancy"],
            },
        )
        run_id = started.json()["id"]

        run = self.client.get(f"/evaluation-runs/{run_id}").json()
        model_execution = run["model_executions"][0]
        self.assertEqual(run["status"], "completed_with_failures")
        self.assertEqual(run["completed_executions"], 3)
        self.assertEqual(run["failed_executions"], 1)
        self.assertEqual(model_execution["status"], "completed_with_failures")
        self.assertEqual(model_execution["completed_executions"], 3)
        self.assertEqual(model_execution["failed_executions"], 1)
        self.assertEqual(self.llm_service.complete_mock.call_count, 3)

        results = self.client.get(f"/evaluation-runs/{run_id}/results").json()
        failed = [result for result in results if result["status"] == "failed"]
        self.assertEqual(len(failed), 1)
        self.assertEqual(failed[0]["error_code"], "provider_timeout")
        self.assertIn("timed out", failed[0]["error_message"])
        self.assertIsNone(failed[0]["actual_output"])

    def test_all_provider_failures_mark_run_and_model_failed(self) -> None:
        project_id, dataset_id = self._create_project_and_dataset(
            "Failed run",
            [("Question one?", None), ("Question two?", None)],
        )
        model_id = self._create_model_config(project_id, "Failing model")
        self.llm_service.complete_mock.side_effect = LLMIntegrationError(
            "provider_authentication_failed",
            "Provider authentication failed. Configure valid credentials "
            "in the backend environment.",
            502,
        )

        started = self.client.post(
            f"/projects/{project_id}/evaluation-runs",
            json={
                "dataset_id": dataset_id,
                "model_config_ids": [model_id],
                "metric_names": ["answer_relevancy"],
            },
        )
        run = self.client.get(
            f"/evaluation-runs/{started.json()['id']}"
        ).json()

        self.assertEqual(run["status"], "failed")
        self.assertEqual(run["completed_executions"], 2)
        self.assertEqual(run["failed_executions"], 2)
        self.assertEqual(run["model_executions"][0]["status"], "failed")
        self.assertEqual(
            self.llm_service.complete_mock.call_count,
            2,
        )

    def test_rate_limit_exhaustion_preserves_case_failure_and_continues(self) -> None:
        project_id, dataset_id = self._create_project_and_dataset(
            "Rate limit continuation",
            [("Limited question?", None), ("Next question?", None)],
        )
        model_id = self._create_model_config(project_id, "Rate limited model")
        self.runner.llm_service = LLMService()
        rate_limit = RateLimitError(
            "provider quota reached",
            model="openai/gpt-4o-mini",
            llm_provider="openai",
        )

        with patch.multiple(
            "app.services.llm.settings",
            llm_min_request_interval_seconds=0,
            llm_rate_limit_max_retries=0,
        ):
            with patch(
                "app.services.llm.completion",
                side_effect=[
                    rate_limit,
                    {"choices": [{"message": {"content": "Second case succeeded."}}]},
                ],
            ) as completion:
                started = self.client.post(
                    f"/projects/{project_id}/evaluation-runs",
                    json={
                        "dataset_id": dataset_id,
                        "model_config_ids": [model_id],
                        "metric_names": ["answer_relevancy"],
                    },
                )

        self.assertEqual(started.status_code, 202)
        self.assertEqual(completion.call_count, 2)
        run_id = started.json()["id"]
        run = self.client.get(f"/evaluation-runs/{run_id}").json()
        self.assertEqual(run["status"], "completed_with_failures")
        results = self.client.get(f"/evaluation-runs/{run_id}/results").json()
        self.assertEqual(results[0]["status"], "failed")
        self.assertEqual(results[0]["error_code"], "provider_rate_limited")
        self.assertEqual(results[1]["status"], "succeeded")
        self.assertEqual(results[1]["actual_output"], "Second case succeeded.")

    def test_runner_error_marks_remaining_results_failed_and_preserves_history(self) -> None:
        project_id, dataset_id = self._create_project_and_dataset(
            "Runner error",
            [("First?", None), ("Second?", None)],
        )
        model_id = self._create_model_config(project_id, "Runner error model")
        self.llm_service.complete_mock.side_effect = [
            self._response("First result"),
            RuntimeError("an unexpected private provider detail"),
        ]

        started = self.client.post(
            f"/projects/{project_id}/evaluation-runs",
            json={
                "dataset_id": dataset_id,
                "model_config_ids": [model_id],
                "metric_names": ["answer_relevancy"],
            },
        )
        run_id = started.json()["id"]

        run = self.client.get(f"/evaluation-runs/{run_id}").json()
        self.assertEqual(run["status"], "failed")
        self.assertEqual(run["completed_executions"], 2)
        self.assertEqual(run["failed_executions"], 1)
        results = self.client.get(f"/evaluation-runs/{run_id}/results").json()
        self.assertEqual(results[0]["actual_output"], "First result")
        self.assertEqual(results[1]["error_code"], "runner_aborted")
        self.assertNotIn("private provider detail", str(results))

    def test_model_config_deletion_preserves_run_snapshot(self) -> None:
        project_id, dataset_id = self._create_project_and_dataset(
            "Snapshot project",
            [("Question?", "Expected.")],
        )
        model_id = self._create_model_config(project_id, "Snapshot model")
        self.llm_service.complete_mock.return_value = self._response("Generated.")
        started = self.client.post(
            f"/projects/{project_id}/evaluation-runs",
            json={
                "dataset_id": dataset_id,
                "model_config_ids": [model_id],
                "metric_names": ["answer_relevancy"],
            },
        )
        run_id = started.json()["id"]
        model_execution_id = started.json()["model_executions"][0]["id"]

        deleted = self.client.delete(f"/model-configs/{model_id}")
        self.assertEqual(deleted.status_code, 200)

        model_execution = self.client.get(
            f"/evaluation-runs/{run_id}/model-executions/{model_execution_id}"
        ).json()
        self.assertIsNone(model_execution["model_config_id"])
        self.assertEqual(model_execution["model_config_id_snapshot"], model_id)
        self.assertEqual(
            model_execution["model_identifier_snapshot"],
            "openai/gpt-4o-mini",
        )

    def test_run_uses_model_configuration_snapshot_after_update(self) -> None:
        project_id, dataset_id = self._create_project_and_dataset(
            "Configuration snapshot",
            [("Question?", None)],
        )
        model_id = self._create_model_config(project_id, "Snapshot model")
        with patch.object(self.runner, "execute_run"):
            started = self.client.post(
                f"/projects/{project_id}/evaluation-runs",
                json={
                    "dataset_id": dataset_id,
                    "model_config_ids": [model_id],
                    "metric_names": ["answer_relevancy"],
                },
            )
        run_id = started.json()["id"]

        updated = self.client.put(
            f"/model-configs/{model_id}",
            json={
                "name": "Changed model",
                "provider": "anthropic",
                "model_identifier": "anthropic/changed-model",
                "parameters": {"temperature": 0.9, "max_tokens": 2},
            },
        )
        self.assertEqual(updated.status_code, 200)
        self.llm_service.complete_mock.return_value = self._response("Generated.")

        self.runner.execute_run(run_id)

        used_config = self.llm_service.complete_mock.call_args.args[0]
        self.assertEqual(used_config.name, "Snapshot model")
        self.assertEqual(used_config.provider, "openai")
        self.assertEqual(used_config.model_identifier, "openai/gpt-4o-mini")
        self.assertEqual(used_config.parameters["temperature"], 0.1)
        self.assertEqual(used_config.parameters["max_tokens"], 40)

    def test_run_snapshots_optional_dataset_metadata_and_model_pricing(self) -> None:
        project_id, dataset_id = self._create_project_and_dataset(
            "Metrics metadata snapshot",
            [("Classify this.", "This is positive.")],
        )
        model_id = self._create_model_config(project_id, "Priced model")
        with self.session_factory() as db:
            dataset = db.get(Dataset, dataset_id)
            config = db.get(ModelConfig, model_id)
            case = db.scalar(
                select(DatasetTestCase).where(
                    DatasetTestCase.dataset_id == dataset_id
                )
            )
            assert dataset is not None
            assert config is not None
            assert case is not None
            dataset.task_type = "classification"
            dataset.positive_label = "positive"
            case.expected_label = "positive"
            case.label_category = "sentiment"
            case.context = ["A positive example."]
            config.input_token_price = Decimal("0.15")
            config.output_token_price = Decimal("0.6")
            config.currency = "USD"
            db.commit()

        with patch.object(self.runner, "execute_run"):
            started = self.client.post(
                f"/projects/{project_id}/evaluation-runs",
                json={
                    "dataset_id": dataset_id,
                    "model_config_ids": [model_id],
                    "metric_names": ["answer_relevancy"],
                },
            )

        self.assertEqual(started.status_code, 202)
        with self.session_factory() as db:
            run = db.get(EvaluationRun, started.json()["id"])
            assert run is not None
            model_execution = run.model_executions[0]
            result = model_execution.results[0]
            self.assertEqual(run.task_type_snapshot, "classification")
            self.assertEqual(run.positive_label_snapshot, "positive")
            self.assertEqual(result.expected_label_snapshot, "positive")
            self.assertEqual(result.label_category_snapshot, "sentiment")
            self.assertEqual(result.context_snapshot, ["A positive example."])
            self.assertEqual(
                model_execution.input_token_price_snapshot,
                Decimal("0.150000000000"),
            )
            self.assertEqual(
                model_execution.output_token_price_snapshot,
                Decimal("0.600000000000"),
            )
            self.assertEqual(
                model_execution.pricing_source_snapshot,
                "custom",
            )
            assert model_execution.pricing_snapshot is not None
            self.assertEqual(
                model_execution.pricing_snapshot["input_source"],
                "custom",
            )
            self.assertEqual(model_execution.currency_snapshot, "USD")

    def test_run_uses_encrypted_model_key_snapshot_and_clears_it(self) -> None:
        project_id, dataset_id = self._create_project_and_dataset(
            "Credential snapshot",
            [("Question?", None)],
        )
        master_key = Fernet.generate_key().decode("ascii")
        with patch(
            "app.services.credentials.settings.model_credential_encryption_key",
            SecretStr(master_key),
        ):
            model_response = self.client.post(
                f"/projects/{project_id}/model-configs",
                json={
                    "name": "Credential model",
                    "provider": "openai",
                    "model_identifier": "openai-compatible/model",
                    "api_base_url": "https://provider.example/v1",
                    "api_key": "execution-private-key",
                    "parameters": {},
                },
            )
            self.assertEqual(model_response.status_code, 201)
            model_id = model_response.json()["id"]
            self.llm_service.complete_mock.return_value = self._response("Generated.")
            started = self.client.post(
                f"/projects/{project_id}/evaluation-runs",
                json={
                    "dataset_id": dataset_id,
                    "model_config_ids": [model_id],
                    "metric_names": ["answer_relevancy"],
                },
            )

        self.assertEqual(started.status_code, 202)
        run_id = started.json()["id"]
        model_execution_id = started.json()["model_executions"][0]["id"]
        used_config = self.llm_service.complete_mock.call_args.args[0]
        self.assertEqual(used_config.api_base_url, "https://provider.example/v1")
        self.assertNotEqual(
            used_config.api_key_encrypted,
            "execution-private-key",
        )
        self.assertNotIn("execution-private-key", str(started.json()))
        execution_response = self.client.get(
            f"/evaluation-runs/{run_id}/model-executions/{model_execution_id}"
        )
        self.assertNotIn("api_key", str(execution_response.json()).casefold())
        with self.session_factory() as db:
            execution = db.get(ModelExecution, model_execution_id)
            assert execution is not None
            self.assertIsNone(execution.api_key_encrypted_snapshot)

    @patch("app.services.llm.completion")
    def test_evaluation_uses_shared_llm_service_for_compatible_models(
        self,
        completion,
    ) -> None:
        project_id, dataset_id = self._create_project_and_dataset(
            "Compatible provider",
            [("Question?", None)],
        )
        completion.return_value = {
            "choices": [{"message": {"content": "Generated."}}],
        }
        self.runner.llm_service = LLMService()
        master_key = Fernet.generate_key().decode("ascii")
        with patch(
            "app.services.credentials.settings.model_credential_encryption_key",
            SecretStr(master_key),
        ):
            model_response = self.client.post(
                f"/projects/{project_id}/model-configs",
                json={
                    "name": "Compatible model",
                    "provider": "OpenAI Compatible",
                    "model_identifier": "vendor/custom-chat-model",
                    "api_base_url": "https://models.example/v1",
                    "api_key": "evaluation-private-key",
                    "parameters": {"temperature": 0.25, "max_tokens": 64},
                },
            )
            self.assertEqual(model_response.status_code, 201)
            started = self.client.post(
                f"/projects/{project_id}/evaluation-runs",
                json={
                    "dataset_id": dataset_id,
                    "model_config_ids": [model_response.json()["id"]],
                    "metric_names": ["answer_relevancy"],
                },
            )

        self.assertEqual(started.status_code, 202)
        completion.assert_called_once()
        call = completion.call_args.kwargs
        self.assertEqual(call["model"], "openai/vendor/custom-chat-model")
        self.assertEqual(call["api_base"], "https://models.example/v1")
        self.assertEqual(call["api_key"], "evaluation-private-key")
        self.assertEqual(call["temperature"], 0.25)
        self.assertEqual(call["max_tokens"], 64)
        self.assertEqual(
            call["messages"],
            [{"role": "user", "content": "Question?"}],
        )

    def test_project_with_run_cannot_be_deleted(self) -> None:
        project_id, dataset_id = self._create_project_and_dataset(
            "Protected project",
            [("Question?", None)],
        )
        model_id = self._create_model_config(project_id, "Protected model")
        self.llm_service.complete_mock.return_value = self._response("Generated.")
        started = self.client.post(
            f"/projects/{project_id}/evaluation-runs",
            json={
                "dataset_id": dataset_id,
                "model_config_ids": [model_id],
                "metric_names": ["answer_relevancy"],
            },
        )
        self.assertEqual(started.status_code, 202)
        with self.session_factory() as db:
            db.execute(
                delete(ModelConfig).where(ModelConfig.project_id == project_id)
            )
            db.execute(
                delete(DatasetTestCase).where(
                    DatasetTestCase.dataset_id == dataset_id
                )
            )
            db.execute(delete(Dataset).where(Dataset.id == dataset_id))
            db.commit()

        self.assertEqual(self.client.delete(f"/projects/{project_id}").status_code, 409)

    def test_result_pagination_and_model_execution_scope(self) -> None:
        project_id, dataset_id = self._create_project_and_dataset(
            "Pagination project",
            [("First?", None), ("Second?", None)],
        )
        model_id = self._create_model_config(project_id, "Pagination model")
        self.llm_service.complete_mock.side_effect = [
            self._response("First"),
            self._response("Second"),
        ]
        started = self.client.post(
            f"/projects/{project_id}/evaluation-runs",
            json={
                "dataset_id": dataset_id,
                "model_config_ids": [model_id],
                "metric_names": ["answer_relevancy"],
            },
        )
        run_id = started.json()["id"]

        page = self.client.get(
            f"/evaluation-runs/{run_id}/results",
            params={"limit": 1, "offset": 1},
        )
        self.assertEqual(page.status_code, 200)
        self.assertEqual(len(page.json()), 1)
        self.assertEqual(page.json()[0]["input"], "Second?")
        self.assertEqual(
            self.client.get(
                f"/evaluation-runs/{run_id}/results",
                params={"limit": 501},
            ).status_code,
            422,
        )

    def test_completed_run_counts_match_persisted_records(self) -> None:
        project_id, dataset_id = self._create_project_and_dataset(
            "Database count check",
            [("Question?", None)],
        )
        model_id = self._create_model_config(project_id, "Count model")
        self.llm_service.complete_mock.return_value = self._response("Answer")
        started = self.client.post(
            f"/projects/{project_id}/evaluation-runs",
            json={
                "dataset_id": dataset_id,
                "model_config_ids": [model_id],
                "metric_names": ["answer_relevancy"],
            },
        )
        run_id = started.json()["id"]

        with self.session_factory() as db:
            run = db.get(EvaluationRun, run_id)
            self.assertIsNotNone(run)
            assert run is not None
            result_count = len(
                list(
                    db.scalars(
                        select(ExecutionResult).where(
                            ExecutionResult.model_execution_id
                            == run.model_executions[0].id
                        )
                    ).all()
                )
            )
            self.assertEqual(result_count, 1)
            self.assertEqual(run.total_executions, result_count)
            self.assertEqual(run.completed_executions, result_count)

    def test_runs_are_serialized_across_background_workers(self) -> None:
        run_ids = []
        with patch.object(self.runner, "execute_run"):
            for index in range(2):
                project_id, dataset_id = self._create_project_and_dataset(
                    f"Concurrent project {index}",
                    [("Question one?", None), ("Question two?", None)],
                )
                model_id = self._create_model_config(
                    project_id,
                    f"Concurrent model {index}",
                )
                response = self.client.post(
                    f"/projects/{project_id}/evaluation-runs",
                    json={
                        "dataset_id": dataset_id,
                        "model_config_ids": [model_id],
                        "metric_names": ["answer_relevancy"],
                    },
                )
                self.assertEqual(response.status_code, 202)
                run_ids.append(response.json()["id"])

        active_requests = 0
        max_active_requests = 0
        guard = Lock()

        def delayed_completion(
            model_config: ModelConfig,
            request: LLMRequest,
            default_max_tokens: int | None = None,
        ) -> NormalizedLLMResponse:
            nonlocal active_requests, max_active_requests
            self.assertEqual(model_config.model_identifier, "openai/gpt-4o-mini")
            self.assertEqual(request.messages[0].role, "user")
            self.assertIsNone(default_max_tokens)
            with guard:
                active_requests += 1
                max_active_requests = max(
                    max_active_requests,
                    active_requests,
                )
            sleep(0.01)
            with guard:
                active_requests -= 1
            return self._response("Serialized response")

        self.llm_service.complete_mock.side_effect = delayed_completion
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [
                executor.submit(self.runner.execute_run, run_id)
                for run_id in run_ids
            ]
            for future in futures:
                future.result()

        self.assertEqual(max_active_requests, 1)
        for run_id in run_ids:
            self.assertEqual(
                self.client.get(f"/evaluation-runs/{run_id}").json()["status"],
                "completed",
            )


if __name__ == "__main__":
    import unittest

    unittest.main()
