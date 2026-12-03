from unittest import TestCase

from fastapi.testclient import TestClient
from deepeval.test_case import LLMTestCase
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.database import Base, get_db
from app.main import app
from app.models import (
    Dataset,
    EvaluationJob,
    EvaluationOrchestration,
    EvaluationRun,
    ExecutionResult,
    MetricResult,
    ModelConfig,
)
from app.routers import model_configs as model_configs_router
from app.routers.orchestrations import get_orchestration_service
from app.schemas.llm import LLMRequest, NormalizedLLMResponse
from app.services.evaluation_engine import (
    EVALUATION_METRIC_NAMES,
    EvaluationEngine,
)
from app.services.evaluation_orchestrator import EvaluationOrchestrator
from app.services.llm import LLMIntegrationError, LLMService
from app.services.model_runner import ModelRunner


class FixtureModelService(LLMService):
    def complete(
        self,
        model_config: ModelConfig,
        request: LLMRequest,
        default_max_tokens: int | None = None,
    ) -> NormalizedLLMResponse:
        prompt = "\n".join(message.content for message in request.messages)
        if model_config.name == "Model Beta" and "Question two?" in prompt:
            raise LLMIntegrationError(
                "provider_timeout",
                "The model provider request timed out.",
                504,
            )
        return NormalizedLLMResponse(
            model_identifier=model_config.model_identifier,
            model=model_config.model_identifier,
            content=f"{model_config.name} response for {prompt}",
            input_tokens=8,
            output_tokens=5,
            total_tokens=13,
            finish_reason="stop",
            duration_ms=12.5,
        )


class FixtureConnectionService:
    def __init__(self) -> None:
        self.fail = False

    def test_connection(self, model_config: ModelConfig) -> NormalizedLLMResponse:
        if self.fail:
            raise LLMIntegrationError(
                "provider_timeout",
                "The model provider request timed out.",
                504,
            )
        return NormalizedLLMResponse(
            model_identifier=model_config.model_identifier,
            model=model_config.model_identifier,
            content="OK",
            input_tokens=2,
            output_tokens=1,
            total_tokens=3,
            finish_reason="stop",
            duration_ms=1.0,
        )


class FixtureMetric:
    def __init__(self, metric_name: str) -> None:
        self.name = metric_name
        self.score: float | None = None
        self.reason: str | None = None

    def measure(self, test_case: LLMTestCase) -> None:
        output = test_case.actual_output
        if self.name == "answer_relevancy":
            if output.startswith("Model Alpha") and "Question one?" in output:
                raise RuntimeError("Private fixture metric failure.")
            self.score = 0.9 if output.startswith("Model Alpha") else 0.8
        else:
            self.score = 0.65 if output.startswith("Model Alpha") else 0.95
        self.reason = f"Deterministic {self.name} fixture score."


class EndToEndWorkflowApiTests(TestCase):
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

        self.model_service = FixtureModelService()
        self.connection_service = FixtureConnectionService()
        self.original_connection_service = model_configs_router.llm_service
        model_configs_router.llm_service = self.connection_service
        self.evaluation_engine = EvaluationEngine(
            session_factory=self.session_factory,
            judge_model="fixture/judge",
            metric_factory=lambda _: [
                (name, FixtureMetric(name)) for name in EVALUATION_METRIC_NAMES
            ],
        )
        self.orchestrator = EvaluationOrchestrator(
            session_factory=self.session_factory,
            model_runner=ModelRunner(
                session_factory=self.session_factory,
                llm_service=self.model_service,
            ),
            evaluation_engine=self.evaluation_engine,
        )
        app.dependency_overrides[get_db] = override_get_db
        app.dependency_overrides[get_orchestration_service] = (
            lambda: self.orchestrator
        )
        self.client = TestClient(app)

    def tearDown(self) -> None:
        model_configs_router.llm_service = self.original_connection_service
        app.dependency_overrides.pop(get_db, None)
        app.dependency_overrides.pop(get_orchestration_service, None)
        self.engine.dispose()

    def test_project_to_dashboard_workflow_preserves_partial_results(self) -> None:
        project_response = self.client.post(
            "/projects",
            json={"name": "Phase 13 integration", "description": "Fixture run"},
        )
        self.assertEqual(project_response.status_code, 201, project_response.text)
        project_id = project_response.json()["id"]

        dataset_response = self.client.post(
            f"/projects/{project_id}/datasets",
            files={
                "file": (
                    "questions.csv",
                    (
                        "input,expected_output\n"
                        "Question one?,Expected one.\n"
                        "Question two?,\n"
                    ).encode("utf-8"),
                    "text/csv",
                )
            },
        )
        self.assertEqual(dataset_response.status_code, 201, dataset_response.text)
        dataset_id = dataset_response.json()["id"]
        self.assertEqual(dataset_response.json()["test_case_count"], 2)

        saved_cases = self.client.get(
            f"/datasets/{dataset_id}/test-cases"
        )
        self.assertEqual(saved_cases.status_code, 200)
        self.assertEqual(
            [(case["input"], case["expected_output"]) for case in saved_cases.json()],
            [
                ("Question one?", "Expected one."),
                ("Question two?", None),
            ],
        )

        model_ids = []
        for model_name, model_identifier in (
            ("Model Alpha", "fixture/alpha"),
            ("Model Beta", "fixture/beta"),
        ):
            model_response = self.client.post(
                f"/projects/{project_id}/model-configs",
                json={
                    "name": model_name,
                    "provider": "fixture",
                    "model_identifier": model_identifier,
                    "parameters": {"temperature": 0.0},
                },
            )
            self.assertEqual(model_response.status_code, 201, model_response.text)
            model_id = model_response.json()["id"]
            model_ids.append(model_id)
            connection = self.client.post(
                f"/model-configs/{model_id}/test-connection"
            )
            self.assertEqual(connection.status_code, 200, connection.text)
            self.assertTrue(connection.json()["success"])

        accepted = self.client.post(
            f"/projects/{project_id}/evaluation-orchestrations",
            json={
                "dataset_id": dataset_id,
                "model_config_ids": model_ids,
                "metric_names": ["answer_relevancy"],
            },
        )
        self.assertEqual(accepted.status_code, 202, accepted.text)
        self.assertEqual(accepted.json()["status"], "pending")
        orchestration_id = accepted.json()["id"]
        run_id = accepted.json()["evaluation_run_id"]

        run_response = self.client.get(f"/evaluation-runs/{run_id}")
        self.assertEqual(run_response.status_code, 200)
        run = run_response.json()
        self.assertEqual(run["total_models"], 2)
        self.assertEqual(run["total_executions"], 4)
        self.assertEqual(run["metric_names"], ["answer_relevancy"])
        self.assertEqual(run["status"], "completed_with_failures")
        self.assertEqual(run["completed_executions"], 4)
        self.assertEqual(run["failed_executions"], 1)

        execution_results = self.client.get(
            f"/evaluation-runs/{run_id}/results"
        )
        self.assertEqual(execution_results.status_code, 200)
        generated = execution_results.json()
        self.assertEqual(len(generated), 4)
        successes = [result for result in generated if result["status"] == "succeeded"]
        failures = [result for result in generated if result["status"] == "failed"]
        self.assertEqual(len(successes), 3)
        self.assertEqual(len(failures), 1)
        self.assertTrue(all(result["actual_output"] for result in successes))
        self.assertIsNone(failures[0]["actual_output"])

        orchestration_response = self.client.get(
            f"/evaluation-orchestrations/{orchestration_id}"
        )
        self.assertEqual(orchestration_response.status_code, 200)
        workflow = orchestration_response.json()
        self.assertEqual(workflow["status"], "partially_completed")
        self.assertEqual(workflow["current_stage"], "completed")
        self.assertEqual(workflow["progress"]["failed_execution_cases"], 1)
        self.assertEqual(workflow["progress"]["execution_progress_percent"], 100)
        self.assertEqual(workflow["progress"]["evaluation_progress_percent"], 100)
        self.assertEqual(workflow["progress"]["overall_progress_percent"], 100)
        evaluation_id = workflow["evaluation_job_id"]
        self.assertIsNotNone(evaluation_id)

        evaluation_response = self.client.get(f"/evaluations/{evaluation_id}")
        self.assertEqual(evaluation_response.status_code, 200)
        self.assertEqual(
            evaluation_response.json()["status"],
            "completed_with_failures",
        )
        evaluation_rows = self.client.get(
            f"/evaluations/{evaluation_id}/results"
        )
        self.assertEqual(evaluation_rows.status_code, 200)
        self.assertEqual(len(evaluation_rows.json()), 3)
        metric_outcomes = [
            metric
            for result in evaluation_rows.json()
            for metric in result["metric_results"]
        ]
        self.assertIn("completed", [metric["status"] for metric in metric_outcomes])
        self.assertIn("failed", [metric["status"] for metric in metric_outcomes])
        self.assertNotIn("correctness", [metric["metric_name"] for metric in metric_outcomes])
        failed_metric = next(
            metric for metric in metric_outcomes if metric["status"] == "failed"
        )
        self.assertEqual(failed_metric["error_code"], "metric_evaluation_failed")
        self.assertNotIn("Private fixture", failed_metric["error_message"])

        summary = self.client.get(
            f"/evaluations/{evaluation_id}/summary"
        )
        self.assertEqual(summary.status_code, 200)
        summary_metrics = {
            metric["metric_name"]: metric
            for metric in summary.json()["metrics"]
        }
        self.assertEqual(summary_metrics["answer_relevancy"]["scored_responses"], 2)
        self.assertEqual(summary_metrics["answer_relevancy"]["failed_responses"], 1)
        self.assertEqual(set(summary_metrics), {"answer_relevancy"})

        comparison_response = self.client.get(
            f"/evaluations/{evaluation_id}/comparison"
        )
        self.assertEqual(comparison_response.status_code, 200)
        comparison = comparison_response.json()
        self.assertEqual(comparison["comparison_status"], "partial")
        self.assertIsNone(comparison["overall_winner"])
        self.assertEqual(
            comparison["best_by_metric"]["answer_relevancy"]["model_execution_ids"],
            [run["model_executions"][0]["id"]],
        )
        self.assertEqual(set(comparison["best_by_metric"]), {"answer_relevancy"})

        case_comparison = self.client.get(
            f"/evaluations/{evaluation_id}/comparison/test-cases",
            params={"limit": 10},
        )
        self.assertEqual(case_comparison.status_code, 200)
        self.assertEqual(case_comparison.json()["total_test_cases"], 2)
        second_case = case_comparison.json()["items"][1]
        self.assertEqual(second_case["input"], "Question two?")
        self.assertEqual(
            [model["execution_status"] for model in second_case["models"]],
            ["succeeded", "failed"],
        )
        alpha_relevancy = next(
            metric
            for metric in second_case["models"][0]["metrics"]
            if metric["metric_name"] == "answer_relevancy"
        )
        self.assertEqual(alpha_relevancy["status"], "completed")

        workflow_results = self.client.get(
            f"/evaluation-orchestrations/{orchestration_id}/results"
        )
        self.assertEqual(workflow_results.status_code, 200)
        self.assertEqual(
            workflow_results.json()["evaluation_job"]["id"],
            evaluation_id,
        )
        self.assertEqual(
            workflow_results.json()["comparison"]["comparison_status"],
            "partial",
        )

        dashboard_response = self.client.get("/dashboard/insights")
        self.assertEqual(dashboard_response.status_code, 200)
        dashboard = dashboard_response.json()
        dashboard_metrics = {
            metric["metric_name"]: metric for metric in dashboard["metrics"]
        }
        self.assertEqual(
            dashboard_metrics["answer_relevancy"]["scored_results"],
            2,
        )
        for metric_name in (
            "correctness",
            "completeness",
            "faithfulness",
            "hallucination_detection",
            "contextual_recall",
        ):
            with self.subTest(unselected_metric=metric_name):
                self.assertEqual(dashboard_metrics[metric_name]["scored_results"], 0)
                self.assertEqual(dashboard_metrics[metric_name]["failed_results"], 0)
                self.assertEqual(dashboard_metrics[metric_name]["pending_results"], 0)
                self.assertEqual(
                    dashboard_metrics[metric_name]["missing_score_results"],
                    0,
                )
        self.assertEqual(dashboard["overview"]["total_projects"], 1)
        self.assertEqual(dashboard["overview"]["total_datasets"], 1)
        self.assertEqual(dashboard["overview"]["total_configured_models"], 2)
        self.assertEqual(dashboard["overview"]["total_evaluation_runs"], 1)
        self.assertEqual(dashboard["overview"]["partially_completed_evaluations"], 1)
        self.assertEqual(
            dashboard["recent_evaluations"][0]["orchestration_id"],
            orchestration_id,
        )
        self.assertEqual(
            dashboard["latest_comparison"]["evaluation_id"],
            evaluation_id,
        )

        with self.session_factory() as db:
            self.assertEqual(
                db.scalar(select(Dataset).where(Dataset.id == dataset_id)).test_case_count,
                2,
            )
            self.assertIsNotNone(db.get(EvaluationRun, run_id))
            self.assertIsNotNone(db.get(EvaluationJob, evaluation_id))
            self.assertIsNotNone(db.get(EvaluationOrchestration, orchestration_id))
            self.assertEqual(
                db.scalar(
                    select(ExecutionResult.id).where(
                        ExecutionResult.model_execution_id
                        == run["model_executions"][0]["id"]
                    )
                )
                is not None,
                True,
            )
            self.assertGreater(
                db.scalar(select(MetricResult.id).limit(1)) or 0,
                0,
            )

    def test_invalid_uploads_and_provider_connection_failure_are_safe(self) -> None:
        project_response = self.client.post(
            "/projects",
            json={"name": "Validation checks", "description": None},
        )
        self.assertEqual(project_response.status_code, 201)
        project_id = project_response.json()["id"]

        invalid_uploads = (
            ("wrong extension", "data.txt", b"input\nQuestion\n", 415),
            ("bad utf8", "data.csv", b"\xff\xfe", 400),
            ("malformed csv", "data.csv", b'input\n"unterminated\n', 400),
            ("missing input", "data.csv", b"question\nQuestion\n", 422),
            ("duplicate headers", "data.csv", b"input,input\nA,B\n", 422),
            ("empty dataset", "data.csv", b"input\n", 422),
            ("blank input", "data.csv", b"input\n\n", 422),
            ("extra values", "data.csv", b"input\nA,B\n", 422),
        )
        for label, filename, content, status_code in invalid_uploads:
            with self.subTest(upload=label):
                response = self.client.post(
                    f"/projects/{project_id}/datasets",
                    files={"file": (filename, content, "text/csv")},
                )
                self.assertEqual(response.status_code, status_code, response.text)

        self.assertEqual(
            self.client.get(f"/projects/{project_id}/datasets").json(),
            [],
        )
        invalid_config = self.client.post(
            f"/projects/{project_id}/model-configs",
            json={
                "name": "Invalid config",
                "provider": "fixture",
                "model_identifier": "fixture/invalid",
                "parameters": {"api_key": "must-not-be-saved"},
            },
        )
        self.assertEqual(invalid_config.status_code, 422)

        config = self.client.post(
            f"/projects/{project_id}/model-configs",
            json={
                "name": "Connection failure config",
                "provider": "fixture",
                "model_identifier": "fixture/unavailable",
                "parameters": {},
            },
        )
        self.assertEqual(config.status_code, 201)
        self.connection_service.fail = True
        failed_connection = self.client.post(
            f"/model-configs/{config.json()['id']}/test-connection"
        )
        self.assertEqual(failed_connection.status_code, 504)
        self.assertEqual(
            failed_connection.json()["error"]["code"],
            "provider_timeout",
        )
        self.assertEqual(
            failed_connection.json()["error"]["message"],
            "The model provider request timed out.",
        )
