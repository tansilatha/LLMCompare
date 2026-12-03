import asyncio
from collections import defaultdict
from unittest import TestCase
from unittest.mock import patch

from litellm import RateLimitError
from fastapi.testclient import TestClient
from pydantic import BaseModel, ValidationError
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.database import Base, get_db
from app.main import app
from app.models import (
    EvaluationRun,
    ExecutionResult,
    ModelConfig,
    ModelExecution,
    Project,
    Dataset,
    ResponseEvaluation,
    TestCase as DatasetTestCase,
)
from app.routers import evaluations as evaluations_router
from app.schemas.evaluation_run import EvaluationRunCreate
from app.schemas.llm import LLMRequest, NormalizedLLMResponse
from app.services.deepeval_adapter import LiteLLMJudge
from app.services.evaluation_engine import (
    EVALUATION_METRIC_NAMES,
    EvaluationEngine,
    build_metrics,
)
from app.services.llm import LLMIntegrationError, LLMService
from deepeval.test_case import LLMTestCase


class FakeMetric:
    def __init__(self, name: str, behavior: "MetricBehavior") -> None:
        self.name = name
        self.behavior = behavior
        self.score: float | None = None
        self.reason: str | None = None

    def measure(self, test_case: object) -> None:
        outcome = self.behavior.next(self.name)
        if isinstance(outcome, Exception):
            raise outcome
        self.score = outcome
        self.reason = f"Mocked {self.name} reason."
        self.behavior.measured.append((self.name, test_case))


class MetricBehavior:
    def __init__(self, outcomes: dict[str, list[float | Exception]]) -> None:
        self.outcomes = {name: list(values) for name, values in outcomes.items()}
        self.call_counts: dict[str, int] = defaultdict(int)
        self.measured: list[tuple[str, object]] = []

    def next(self, name: str) -> float | Exception:
        index = self.call_counts[name]
        self.call_counts[name] += 1
        outcomes = self.outcomes.get(name)
        if outcomes is None:
            return 0.75
        return outcomes[index]

    def factory(self, _: LiteLLMJudge) -> list[tuple[str, FakeMetric]]:
        return [
            (name, FakeMetric(name, self))
            for name in EVALUATION_METRIC_NAMES
        ]


class MockJudgeService(LLMService):
    def __init__(self) -> None:
        self.requests = []

    def complete(
        self,
        model_config: ModelConfig,
        request: LLMRequest,
        default_max_tokens: int | None = None,
    ) -> NormalizedLLMResponse:
        self.requests.append((model_config, request))
        content = '{"value":"parsed"}' if len(self.requests) == 2 else "plain response"
        return NormalizedLLMResponse(
            model_identifier=model_config.model_identifier,
            model=model_config.model_identifier,
            content=content,
            input_tokens=2,
            output_tokens=2,
            total_tokens=4,
            finish_reason="stop",
            duration_ms=1.0,
        )


class JudgeResponse(BaseModel):
    value: str


class FixtureJudge(LiteLLMJudge):
    def __init__(self) -> None:
        super().__init__("fixture/judge")

    def generate(
        self,
        prompt: str,
        schema: type[BaseModel] | None = None,
    ) -> str | BaseModel:
        if schema is None:
            return "Evaluation steps: compare the answer with the reference."

        fields = schema.model_fields
        if "statements" in fields:
            data = {"statements": ["The answer addresses the question."]}
        elif "truths" in fields:
            data = {"truths": ["Two plus two equals four."]}
        elif "claims" in fields:
            data = {"claims": ["The answer is four."]}
        elif "verdicts" in fields:
            data = {
                "verdicts": [
                    {"verdict": "yes", "reason": "The answer is relevant."}
                ]
            }
        elif "steps" in fields:
            data = {"steps": ["Compare the answer with the reference."]}
        elif "score" in fields:
            data = {"score": 1.0, "reason": "The answer matches the reference."}
        elif "reason" in fields:
            data = {"reason": "The answer is relevant."}
        else:
            raise AssertionError(f"Unexpected DeepEval schema: {schema.__name__}")
        return schema(**data)


class EvaluationApiTests(TestCase):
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
        self.original_evaluation_engine = evaluations_router.evaluation_engine
        self.behavior = MetricBehavior(
            {
                "answer_relevancy": [0.8, 0.6, 0.7],
                "correctness": [0.9, 0.75],
            }
        )
        self.evaluation_engine = EvaluationEngine(
            session_factory=self.session_factory,
            judge_model="openai/gpt-4o-mini",
            metric_factory=self.behavior.factory,
        )
        evaluations_router.evaluation_engine = self.evaluation_engine

    def tearDown(self) -> None:
        evaluations_router.evaluation_engine = self.original_evaluation_engine
        app.dependency_overrides.pop(get_db, None)
        self.engine.dispose()

    def _create_run(
        self,
        cases: list[tuple[str, str | None, str | None, str]],
        status: str = "completed",
        metric_names: list[str] | None = None,
    ) -> tuple[int, list[int]]:
        with self.session_factory() as db:
            project = Project(name="Evaluation project", description=None)
            db.add(project)
            db.flush()
            dataset = Dataset(
                project_id=project.id,
                name="Evaluation dataset",
                original_filename="cases.csv",
                test_case_count=len(cases),
            )
            db.add(dataset)
            db.flush()
            run = EvaluationRun(
                project_id=project.id,
                dataset_id=dataset.id,
                status=status,
                total_test_cases=len(cases),
                total_models=1,
                total_executions=len(cases),
                metric_names=metric_names,
            )
            db.add(run)
            db.flush()
            model_execution = ModelExecution(
                evaluation_run_id=run.id,
                model_config_id_snapshot=1,
                model_name_snapshot="Model under test",
                provider_snapshot="openai",
                model_identifier_snapshot="openai/gpt-4o-mini",
                parameters_snapshot={},
                status=status,
                total_test_cases=len(cases),
                completed_executions=len(cases),
            )
            db.add(model_execution)
            db.flush()

            result_ids = []
            for test_input, expected, actual, result_status in cases:
                test_case = DatasetTestCase(
                    dataset_id=dataset.id,
                    input=test_input,
                    expected_output=expected,
                )
                db.add(test_case)
                db.flush()
                result = ExecutionResult(
                    model_execution_id=model_execution.id,
                    test_case_id=test_case.id,
                    input_snapshot=test_input,
                    expected_output_snapshot=expected,
                    actual_output=actual,
                    status=result_status,
                )
                db.add(result)
                db.flush()
                result_ids.append(result.id)
            db.commit()
            return run.id, result_ids

    def _start_evaluation(self, run_id: int):
        return self.client.post(f"/evaluation-runs/{run_id}/evaluations")

    def test_metric_catalog_and_selection_request_validation(self) -> None:
        catalog = self.client.get("/evaluation-metrics")
        self.assertEqual(catalog.status_code, 200)
        self.assertEqual(
            [metric["name"] for metric in catalog.json()],
            list(EVALUATION_METRIC_NAMES),
        )
        self.assertTrue(all(metric["description"] for metric in catalog.json()))

        default_selection = EvaluationRunCreate(
            dataset_id=1,
            model_config_ids=[1],
        )
        self.assertEqual(
            default_selection.metric_names,
            list(EVALUATION_METRIC_NAMES),
        )
        selected = EvaluationRunCreate(
            dataset_id=1,
            model_config_ids=[1],
            metric_names=["correctness"],
        )
        self.assertEqual(selected.metric_names, ["correctness"])
        selected_all = EvaluationRunCreate(
            dataset_id=1,
            model_config_ids=[1],
            metric_names=list(EVALUATION_METRIC_NAMES),
        )
        self.assertEqual(
            selected_all.metric_names,
            list(EVALUATION_METRIC_NAMES),
        )
        for metric_names, expected_error in (
            ([], "Select at least one"),
            (["unsupported_metric"], "Unsupported metric"),
            (["correctness", "correctness"], "Duplicate metric"),
        ):
            with self.subTest(metric_names=metric_names):
                with self.assertRaises(ValidationError) as context:
                    EvaluationRunCreate(
                        dataset_id=1,
                        model_config_ids=[1],
                        metric_names=metric_names,
                    )
                self.assertIn(expected_error, str(context.exception))

    def test_persists_metrics_skips_missing_reference_and_returns_summary(self) -> None:
        run_id, result_ids = self._create_run(
            [
                ("Question one?", "Reference one.", "Answer one.", "succeeded"),
                ("Question two?", None, "Answer two.", "succeeded"),
                ("Question failed?", "Reference.", None, "failed"),
            ]
        )

        started = self._start_evaluation(run_id)

        self.assertEqual(started.status_code, 202)
        self.assertEqual(started.json()["status"], "pending")
        evaluation_id = started.json()["id"]
        progress = self.client.get(f"/evaluations/{evaluation_id}").json()
        self.assertEqual(progress["status"], "completed")
        self.assertEqual(progress["total_responses"], 2)
        self.assertEqual(progress["processed_responses"], 2)
        self.assertEqual(progress["failed_responses"], 0)

        results_response = self.client.get(
            f"/evaluations/{evaluation_id}/results"
        )
        self.assertEqual(results_response.status_code, 200)
        results = results_response.json()
        self.assertEqual(len(results), 2)
        self.assertEqual(
            {result["execution_result_id"] for result in results},
            set(result_ids[:2]),
        )
        first_metrics = {metric["metric_name"]: metric for metric in results[0]["metric_results"]}
        second_metrics = {metric["metric_name"]: metric for metric in results[1]["metric_results"]}
        self.assertEqual(first_metrics["answer_relevancy"]["score"], 0.8)
        self.assertEqual(first_metrics["correctness"]["score"], 0.9)
        self.assertEqual(first_metrics["correctness"]["status"], "completed")
        self.assertEqual(second_metrics["correctness"]["status"], "missing_data")
        self.assertIsNone(second_metrics["correctness"]["score"])
        self.assertEqual(
            second_metrics["faithfulness"]["status"],
            "not_applicable",
        )
        self.assertEqual(self.behavior.call_counts["answer_relevancy"], 2)
        self.assertEqual(self.behavior.call_counts["correctness"], 1)
        measured_case = self.behavior.measured[0][1]
        self.assertIsInstance(measured_case, LLMTestCase)
        self.assertEqual(measured_case.input, "Question one?")
        self.assertEqual(measured_case.actual_output, "Answer one.")
        self.assertEqual(measured_case.expected_output, "Reference one.")

        one_result = self.client.get(
            f"/evaluations/{evaluation_id}/results/{result_ids[1]}"
        )
        self.assertEqual(one_result.status_code, 200)
        self.assertEqual(one_result.json()["execution_result_id"], result_ids[1])

        summary = self.client.get(
            f"/evaluations/{evaluation_id}/summary"
        ).json()
        aggregates = {metric["metric_name"]: metric for metric in summary["metrics"]}
        self.assertAlmostEqual(aggregates["answer_relevancy"]["average_score"], 0.7)
        self.assertEqual(aggregates["answer_relevancy"]["scored_responses"], 2)
        self.assertEqual(aggregates["correctness"]["scored_responses"], 1)
        self.assertEqual(aggregates["correctness"]["missing_data_responses"], 1)
        self.assertEqual(
            aggregates["faithfulness"]["not_applicable_responses"],
            2,
        )

    def test_only_selected_metrics_execute_and_are_summarized(self) -> None:
        run_id, _ = self._create_run(
            [("Question?", "Reference.", "Answer.", "succeeded")],
            metric_names=["answer_relevancy"],
        )

        started = self._start_evaluation(run_id)
        evaluation_id = started.json()["id"]
        results = self.client.get(
            f"/evaluations/{evaluation_id}/results"
        ).json()
        self.assertEqual(
            [metric["metric_name"] for metric in results[0]["metric_results"]],
            ["answer_relevancy"],
        )
        self.assertEqual(self.behavior.call_counts["answer_relevancy"], 1)
        self.assertEqual(self.behavior.call_counts["correctness"], 0)
        self.assertEqual(self.behavior.call_counts["completeness"], 0)
        self.assertEqual(self.behavior.call_counts["faithfulness"], 0)

        summary = self.client.get(
            f"/evaluations/{evaluation_id}/summary"
        ).json()
        self.assertEqual(
            [metric["metric_name"] for metric in summary["metrics"]],
            ["answer_relevancy"],
        )
        run = self.client.get(f"/evaluation-runs/{run_id}").json()
        self.assertEqual(run["metric_names"], ["answer_relevancy"])

    def test_metric_failure_is_saved_and_remaining_metrics_continue(self) -> None:
        self.behavior = MetricBehavior(
            {
                "answer_relevancy": [
                    RuntimeError("secret provider detail"),
                    0.7,
                ],
                "correctness": [0.9, 0.8],
            }
        )
        self.evaluation_engine = EvaluationEngine(
            session_factory=self.session_factory,
            judge_model="openai/gpt-4o-mini",
            metric_factory=self.behavior.factory,
        )
        evaluations_router.evaluation_engine = self.evaluation_engine
        run_id, _ = self._create_run(
            [
                ("First?", "Expected first.", "First response.", "succeeded"),
                ("Second?", "Expected second.", "Second response.", "succeeded"),
            ]
        )

        started = self._start_evaluation(run_id)
        evaluation_id = started.json()["id"]
        progress = self.client.get(f"/evaluations/{evaluation_id}").json()
        results = self.client.get(
            f"/evaluations/{evaluation_id}/results"
        ).json()

        self.assertEqual(progress["status"], "completed_with_failures")
        self.assertEqual(progress["processed_responses"], 2)
        self.assertEqual(progress["failed_responses"], 1)
        first_metrics = {
            metric["metric_name"]: metric for metric in results[0]["metric_results"]
        }
        self.assertEqual(first_metrics["answer_relevancy"]["status"], "failed")
        self.assertEqual(
            first_metrics["answer_relevancy"]["error_code"],
            "metric_evaluation_failed",
        )
        self.assertNotIn(
            "secret provider detail",
            first_metrics["answer_relevancy"]["error_message"],
        )
        self.assertEqual(first_metrics["correctness"]["score"], 0.9)
        self.assertEqual(self.behavior.call_counts["answer_relevancy"], 2)
        self.assertEqual(self.behavior.call_counts["correctness"], 2)

    def test_context_metrics_require_context_and_receive_retrieval_passages(self) -> None:
        missing_context_run_id, _ = self._create_run(
            [("Question?", "Reference.", "Generated.", "succeeded")]
        )
        with self.session_factory() as db:
            missing_context_run = db.get(EvaluationRun, missing_context_run_id)
            assert missing_context_run is not None
            missing_context_run.task_type_snapshot = "rag"
            db.commit()

        missing_started = self._start_evaluation(missing_context_run_id)
        missing_results = self.client.get(
            f"/evaluations/{missing_started.json()['id']}/results"
        ).json()
        missing_metrics = {
            metric["metric_name"]: metric
            for metric in missing_results[0]["metric_results"]
        }
        self.assertEqual(
            missing_metrics["faithfulness"]["status"],
            "missing_data",
        )
        self.assertNotIn("contextual_precision", missing_metrics)
        self.assertNotIn("contextual_relevancy", missing_metrics)

        with self.session_factory() as db:
            result = db.get(
                ExecutionResult,
                missing_results[0]["execution_result_id"],
            )
            assert result is not None
            result.context_snapshot = ["The source supports the answer."]
            db.commit()

        started = self._start_evaluation(missing_context_run_id)
        results = self.client.get(
            f"/evaluations/{started.json()['id']}/results"
        ).json()
        metrics = {
            metric["metric_name"]: metric
            for metric in results[0]["metric_results"]
        }
        for metric_name in (
            "faithfulness",
            "hallucination_detection",
            "contextual_recall",
        ):
            self.assertEqual(metrics[metric_name]["status"], "completed")
        self.assertNotIn("contextual_precision", metrics)
        self.assertNotIn("contextual_relevancy", metrics)

        measured_cases = [
            test_case
            for metric_name, test_case in self.behavior.measured
            if metric_name == "faithfulness"
        ]
        self.assertEqual(len(measured_cases), 1)
        self.assertEqual(
            measured_cases[0].retrieval_context,
            ["The source supports the answer."],
        )
        self.assertEqual(
            measured_cases[0].context,
            ["The source supports the answer."],
        )

    def test_metric_validation_error_is_saved_without_input_values(self) -> None:
        class MetricPayload(BaseModel):
            score: float

        with self.assertRaises(ValidationError) as captured:
            MetricPayload.model_validate({"score": "private-response-value"})

        self.behavior = MetricBehavior(
            {
                "answer_relevancy": [captured.exception],
                "correctness": [0.9],
            }
        )
        self.evaluation_engine = EvaluationEngine(
            session_factory=self.session_factory,
            judge_model="openai/gpt-4o-mini",
            metric_factory=self.behavior.factory,
        )
        evaluations_router.evaluation_engine = self.evaluation_engine
        run_id, _ = self._create_run(
            [("Question?", "Expected.", "Actual response.", "succeeded")]
        )

        started = self._start_evaluation(run_id)
        evaluation_id = started.json()["id"]
        progress = self.client.get(f"/evaluations/{evaluation_id}").json()
        results = self.client.get(
            f"/evaluations/{evaluation_id}/results"
        ).json()
        metrics = {
            metric["metric_name"]: metric
            for metric in results[0]["metric_results"]
        }

        self.assertEqual(progress["status"], "completed_with_failures")
        self.assertEqual(
            metrics["answer_relevancy"]["error_code"],
            "metric_validation_failed",
        )
        self.assertIn("unexpected format", metrics["answer_relevancy"]["error_message"])
        self.assertNotIn("private-response-value", str(metrics))
        self.assertEqual(metrics["correctness"]["status"], "completed")

    def test_malformed_judge_json_is_persisted_and_other_metric_continues(
        self,
    ) -> None:
        self.evaluation_engine = EvaluationEngine(
            session_factory=self.session_factory,
            llm_service=LLMService(),
            judge_model="openai/google/gemma-4-26b-a4b-it:free",
            metric_factory=build_metrics,
        )
        evaluations_router.evaluation_engine = self.evaluation_engine
        run_id, _ = self._create_run(
            [("Question?", "Expected.", "Actual response.", "succeeded")]
        )

        with patch(
            "app.services.llm.completion",
            side_effect=[
                {"choices": [{"message": {"content": "not-json"}}]},
                {
                    "choices": [
                        {"message": {"content": '{"steps":["Check accuracy."]}'}}
                    ]
                },
                {
                    "choices": [
                        {
                            "message": {
                                "content": (
                                    '{"score":9,"reason":"The answer is accurate."}'
                                )
                            }
                        }
                    ]
                },
                {
                    "choices": [
                        {"message": {"content": '{"steps":["Check completeness."]}'}}
                    ]
                },
                {
                    "choices": [
                        {
                            "message": {
                                "content": (
                                    '{"score":8,"reason":"The answer is complete."}'
                                )
                            }
                        }
                    ]
                },
            ],
        ) as completion:
            started = self._start_evaluation(run_id)

        self.assertEqual(started.status_code, 202)
        self.assertEqual(completion.call_count, 5)
        evaluation_id = started.json()["id"]
        progress = self.client.get(f"/evaluations/{evaluation_id}").json()
        results = self.client.get(
            f"/evaluations/{evaluation_id}/results"
        ).json()
        metrics = {
            metric["metric_name"]: metric
            for metric in results[0]["metric_results"]
        }

        self.assertEqual(progress["status"], "completed_with_failures")
        self.assertEqual(
            metrics["answer_relevancy"]["error_code"],
            "invalid_judge_response",
        )
        self.assertIn("unexpected format", metrics["answer_relevancy"]["error_message"])
        self.assertEqual(metrics["correctness"]["status"], "completed")

    def test_judge_rate_limit_is_persisted_and_other_metric_continues(self) -> None:
        self.evaluation_engine = EvaluationEngine(
            session_factory=self.session_factory,
            llm_service=LLMService(),
            judge_model="openai/google/gemma-4-26b-a4b-it:free",
            metric_factory=build_metrics,
        )
        evaluations_router.evaluation_engine = self.evaluation_engine
        run_id, _ = self._create_run(
            [("Question?", "Expected.", "Actual response.", "succeeded")]
        )
        rate_limit = RateLimitError(
            "Temporary provider quota reached.",
            model="openai/google/gemma-4-26b-a4b-it:free",
            llm_provider="openai",
        )

        with patch("app.services.llm.sleep"):
            with patch(
                "app.services.llm.completion",
                side_effect=[
                    rate_limit,
                    rate_limit,
                    rate_limit,
                    rate_limit,
                    {
                        "choices": [
                            {"message": {"content": '{"steps":["Check accuracy."]}'}}
                        ]
                    },
                    {
                        "choices": [
                            {
                                "message": {
                                    "content": (
                                        '{"score":9,"reason":"The answer is accurate."}'
                                    )
                                }
                            }
                        ]
                    },
                    {
                        "choices": [
                            {"message": {"content": '{"steps":["Check completeness."]}'}}
                        ]
                    },
                    {
                        "choices": [
                            {
                                "message": {
                                    "content": (
                                        '{"score":8,"reason":"The answer is complete."}'
                                    )
                                }
                            }
                        ]
                    },
                ],
            ) as completion:
                started = self._start_evaluation(run_id)

        self.assertEqual(started.status_code, 202)
        self.assertEqual(completion.call_count, 8)
        evaluation_id = started.json()["id"]
        progress = self.client.get(f"/evaluations/{evaluation_id}").json()
        results = self.client.get(
            f"/evaluations/{evaluation_id}/results"
        ).json()
        metrics = {
            metric["metric_name"]: metric
            for metric in results[0]["metric_results"]
        }

        self.assertEqual(progress["status"], "completed_with_failures")
        self.assertEqual(
            metrics["answer_relevancy"]["error_code"],
            "provider_rate_limited",
        )
        self.assertIn(
            "Wait before retrying",
            metrics["answer_relevancy"]["error_message"],
        )
        self.assertEqual(metrics["correctness"]["status"], "completed")

    def test_timeout_failure_marks_job_failed_without_losing_safe_error(self) -> None:
        self.behavior = MetricBehavior(
            {
                "answer_relevancy": [
                    LLMIntegrationError(
                        "provider_timeout",
                        "The model provider request timed out.",
                        504,
                    )
                ],
                "correctness": [],
            }
        )
        self.evaluation_engine = EvaluationEngine(
            session_factory=self.session_factory,
            judge_model="openai/gpt-4o-mini",
            metric_factory=self.behavior.factory,
        )
        evaluations_router.evaluation_engine = self.evaluation_engine
        run_id, _ = self._create_run(
            [("Question?", None, "Generated response.", "succeeded")]
        )

        started = self._start_evaluation(run_id)
        evaluation_id = started.json()["id"]
        progress = self.client.get(f"/evaluations/{evaluation_id}").json()
        response = self.client.get(
            f"/evaluations/{evaluation_id}/results"
        ).json()[0]
        metrics = {metric["metric_name"]: metric for metric in response["metric_results"]}

        self.assertEqual(progress["status"], "failed")
        self.assertEqual(progress["failed_responses"], 1)
        self.assertEqual(metrics["answer_relevancy"]["error_code"], "provider_timeout")
        self.assertEqual(metrics["correctness"]["status"], "missing_data")

    def test_invalid_run_states_missing_results_and_missing_judge_are_rejected(self) -> None:
        pending_run_id, _ = self._create_run(
            [("Question?", None, "Output.", "succeeded")],
            status="running",
        )
        empty_run_id, _ = self._create_run(
            [("Question?", None, None, "failed")],
            status="failed",
        )

        self.assertEqual(self._start_evaluation(99999).status_code, 404)
        self.assertEqual(self._start_evaluation(pending_run_id).status_code, 409)
        self.assertEqual(self._start_evaluation(empty_run_id).status_code, 422)

        evaluations_router.evaluation_engine = EvaluationEngine(
            session_factory=self.session_factory,
            judge_model="",
            metric_factory=self.behavior.factory,
        )
        completed_run_id, _ = self._create_run(
            [("Question?", None, "Output.", "succeeded")]
        )
        response = self._start_evaluation(completed_run_id)
        self.assertEqual(response.status_code, 503)

    def test_judge_adapter_uses_litellm_service_and_validates_schema(self) -> None:
        service = MockJudgeService()
        judge = LiteLLMJudge(
            "openai/gpt-4o-mini",
            llm_service=service,
        )

        self.assertEqual(judge.generate("plain prompt"), "plain response")
        parsed = judge.generate("structured prompt", JudgeResponse)
        self.assertEqual(parsed, JudgeResponse(value="parsed"))
        self.assertEqual(
            asyncio.run(judge.a_generate("async prompt")),
            "plain response",
        )
        self.assertEqual(len(service.requests), 3)
        model_config, request = service.requests[0]
        self.assertEqual(model_config.model_identifier, "openai/gpt-4o-mini")
        self.assertEqual(request.messages[0].content, "plain prompt")
        self.assertEqual(model_config.parameters, {})

    def test_deepeval_metrics_measure_with_a_fixture_judge(self) -> None:
        test_case = LLMTestCase(
            input="What is 2 + 2?",
            actual_output="4",
            expected_output="4",
            context=["Basic arithmetic says two plus two is four."],
            retrieval_context=["Basic arithmetic says two plus two is four."],
        )

        metrics = build_metrics(FixtureJudge())

        self.assertEqual(
            [name for name, _ in metrics],
            list(EVALUATION_METRIC_NAMES),
        )
        for _, metric in metrics:
            metric.measure(test_case)
            self.assertIsInstance(metric.score, float)
            self.assertGreaterEqual(metric.score, 0)
            self.assertLessEqual(metric.score, 1)
            self.assertTrue(metric.reason)


if __name__ == "__main__":
    import unittest

    unittest.main()
