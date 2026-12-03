from decimal import Decimal
from typing import TypedDict
from unittest import TestCase

from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.database import Base, get_db
from app.main import app
from app.models import (
    Dataset,
    EvaluationJob,
    EvaluationRun,
    ExecutionResult,
    MetricResult,
    ModelExecution,
    Project,
    ResponseEvaluation,
    TestCase as DatasetTestCase,
)
from app.services.recommendation_engine import (
    RecommendationEngine,
    _midrank_regrets,
    _wilson_interval,
)
from app.services.run_metrics_aggregator import RunMetricsAggregator


class ModelSpec(TypedDict, total=False):
    name: str
    score: float
    success_count: int
    latency_ms: float
    input_price: Decimal | None
    currency: str
    predicted_labels: list[str]
    pricing_source: str
    pricing_snapshot: dict[str, object]


class RecommendationApiTests(TestCase):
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

    def _create_evaluation(
        self,
        model_specs: list[ModelSpec],
        *,
        count: int = 5,
        task_type: str | None = "generation",
        positive_label: str | None = None,
        run_status: str = "completed",
        evaluation_status: str = "completed",
        metric_names: list[str] | None = None,
    ) -> tuple[int, list[int]]:
        with self.session_factory() as db:
            project = Project(name="Recommendation project", description=None)
            db.add(project)
            db.flush()
            dataset = Dataset(
                project_id=project.id,
                name="Recommendation dataset",
                original_filename="recommendation.csv",
                test_case_count=count,
                task_type=task_type,
                positive_label=positive_label,
            )
            db.add(dataset)
            db.flush()
            test_cases = [
                DatasetTestCase(
                    dataset_id=dataset.id,
                    input=f"Prompt {index}",
                    expected_output=f"Expected {index}",
                    expected_label=("yes" if index % 2 == 0 else "no")
                    if task_type == "classification"
                    else None,
                )
                for index in range(count)
            ]
            db.add_all(test_cases)
            db.flush()

            run = EvaluationRun(
                project_id=project.id,
                dataset_id=dataset.id,
                task_type_snapshot=task_type,
                positive_label_snapshot=positive_label,
                status=run_status,
                total_test_cases=count,
                total_models=len(model_specs),
                total_executions=count * len(model_specs),
                metric_names=metric_names,
            )
            db.add(run)
            db.flush()
            evaluation = EvaluationJob(
                evaluation_run_id=run.id,
                status=evaluation_status,
                total_responses=count * len(model_specs),
                processed_responses=count * len(model_specs),
            )
            db.add(evaluation)
            db.flush()

            model_ids: list[int] = []
            for model_index, spec in enumerate(model_specs):
                model = ModelExecution(
                    evaluation_run_id=run.id,
                    model_config_id_snapshot=model_index + 1,
                    model_name_snapshot=spec.get("name", f"Model {model_index}"),
                    provider_snapshot="test-provider",
                    model_identifier_snapshot=f"test/model-{model_index}",
                    input_token_price_snapshot=spec.get(
                        "input_price",
                        Decimal("1000"),
                    ),
                    output_token_price_snapshot=Decimal("0"),
                    pricing_source_snapshot=spec.get(
                        "pricing_source",
                        "legacy_configured_pricing",
                    ),
                    pricing_snapshot=spec.get("pricing_snapshot"),
                    currency_snapshot=spec.get("currency", "USD"),
                    parameters_snapshot={},
                    status="completed",
                    total_test_cases=count,
                )
                db.add(model)
                db.flush()
                model_ids.append(model.id)

                success_count = spec.get("success_count", count)
                for index, test_case in enumerate(test_cases):
                    succeeded = index < success_count
                    result = ExecutionResult(
                        model_execution_id=model.id,
                        test_case_id=test_case.id,
                        input_snapshot=test_case.input,
                        expected_output_snapshot=test_case.expected_output,
                        expected_label_snapshot=test_case.expected_label,
                        actual_output=(
                            (
                                spec.get("predicted_labels", ["yes"] * count)[index]
                                if task_type == "classification"
                                else f"Response {index}"
                            )
                            if succeeded
                            else None
                        ),
                        input_tokens=1,
                        output_tokens=1 if succeeded else 0,
                        total_tokens=2 if succeeded else 1,
                        duration_ms=spec.get("latency_ms", 100.0),
                        status="succeeded" if succeeded else "failed",
                        error_code=None if succeeded else "provider_error",
                        error_message=None if succeeded else "Mocked provider failure.",
                    )
                    db.add(result)
                    db.flush()

                    if succeeded and task_type != "classification":
                        response = ResponseEvaluation(
                            evaluation_job_id=evaluation.id,
                            execution_result_id=result.id,
                            status="completed",
                        )
                        db.add(response)
                        db.flush()
                        score = spec.get("score", 0.8)
                        db.add_all(
                            [
                                MetricResult(
                                    response_evaluation_id=response.id,
                                    metric_name="correctness",
                                    score=score,
                                    status="completed",
                                ),
                                MetricResult(
                                    response_evaluation_id=response.id,
                                    metric_name="answer_relevancy",
                                    score=score,
                                    status="completed",
                                ),
                            ]
                        )
            db.commit()
            evaluation_id = evaluation.id
            run_id = run.id

        RunMetricsAggregator(self.session_factory).aggregate_run(run_id)
        return evaluation_id, model_ids

    def test_api_exposes_pareto_categories_and_persisted_evidence(self) -> None:
        evaluation_id, model_ids = self._create_evaluation(
            [
                {
                    "name": "Quality model",
                    "score": 0.95,
                    "latency_ms": 200,
                    "input_price": Decimal("2000"),
                },
                {
                    "name": "Speed model",
                    "score": 0.85,
                    "success_count": 40,
                    "latency_ms": 100,
                    "input_price": Decimal("1000"),
                },
            ],
            count=50,
        )

        response = self.client.get(
            f"/evaluations/{evaluation_id}/recommendations"
        )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        categories = payload["categories"]
        self.assertEqual(payload["evaluation_id"], evaluation_id)
        self.assertEqual(
            categories["best_overall"]["decision_status"],
            "trade_off",
        )
        self.assertEqual(
            categories["best_overall"]["candidate_model_execution_ids"],
            model_ids,
        )
        self.assertEqual(
            categories["best_quality"]["candidate_model_execution_ids"],
            [model_ids[0]],
        )
        self.assertEqual(
            categories["fastest"]["candidate_model_execution_ids"],
            [model_ids[1]],
        )
        self.assertEqual(
            categories["most_reliable"]["candidate_model_execution_ids"],
            [model_ids[0]],
        )
        self.assertEqual(
            categories["most_cost_efficient"]["decision_status"],
            "trade_off",
        )
        self.assertEqual(
            categories["best_balanced"]["decision_status"],
            "tie",
        )

        models = {model["model_execution_id"]: model for model in payload["models"]}
        self.assertEqual(models[model_ids[1]]["reliability"]["failed_requests"], 10)
        self.assertAlmostEqual(
            models[model_ids[1]]["reliability"]["success_rate"],
            0.8,
        )
        self.assertAlmostEqual(
            models[model_ids[1]]["reliability"]["failure_rate"],
            0.2,
        )
        self.assertEqual(
            models[model_ids[0]]["performance"]["token_usage_status"],
            "available",
        )
        self.assertEqual(
            models[model_ids[0]]["cost"]["cost_status"],
            "available",
        )
        rag_metrics = {
            metric["metric_name"]: metric
            for metric in models[model_ids[0]]["quality_metrics"]
        }
        self.assertEqual(
            rag_metrics["faithfulness"]["not_applicable_count"],
            50,
        )
        self.assertIsNone(rag_metrics["faithfulness"]["average_score"])

    def test_recommendations_only_use_selected_quality_metrics(self) -> None:
        evaluation_id, _ = self._create_evaluation(
            [
                {"name": "Quality model", "score": 0.95},
                {"name": "Other model", "score": 0.75},
            ],
            metric_names=["answer_relevancy"],
        )

        payload = self.client.get(
            f"/evaluations/{evaluation_id}/recommendations"
        ).json()
        for model in payload["models"]:
            metric_names = {
                metric["metric_name"] for metric in model["quality_metrics"]
            }
            self.assertIn("answer_relevancy", metric_names)
            self.assertNotIn("correctness", metric_names)
            self.assertNotIn("faithfulness", metric_names)
        quality = payload["categories"]["best_quality"]
        self.assertEqual(quality["status"], "recommended")
        self.assertEqual(quality["evidence_completeness"], "complete")
        self.assertFalse(
            {
                "correctness",
                "completeness",
                "faithfulness",
                "hallucination_detection",
                "contextual_recall",
            }
            & {item["dimension"] for item in quality["excluded_dimensions"]}
        )
        self.assertEqual(
            quality["candidate_model_execution_ids"],
            [payload["models"][0]["model_execution_id"]],
        )

    def test_incomplete_selected_metric_keeps_recommendation_partial(self) -> None:
        evaluation_id, model_ids = self._create_evaluation(
            [
                {"name": "Model A", "score": 0.8},
                {"name": "Model B", "score": 0.8},
            ],
            count=5,
            metric_names=["answer_relevancy"],
        )

        with self.session_factory() as db:
            for model_id in model_ids:
                failed_metric = db.scalar(
                    select(MetricResult)
                    .join(
                        ResponseEvaluation,
                        MetricResult.response_evaluation_id
                        == ResponseEvaluation.id,
                    )
                    .join(
                        ExecutionResult,
                        ResponseEvaluation.execution_result_id
                        == ExecutionResult.id,
                    )
                    .where(
                        ResponseEvaluation.evaluation_job_id == evaluation_id,
                        ExecutionResult.model_execution_id == model_id,
                        MetricResult.metric_name == "answer_relevancy",
                    )
                    .order_by(MetricResult.id)
                    .limit(1)
                )
                self.assertIsNotNone(failed_metric)
                failed_metric.status = "failed"
                failed_metric.score = None
            db.commit()

        payload = self.client.get(
            f"/evaluations/{evaluation_id}/recommendations"
        ).json()
        quality = payload["categories"]["best_quality"]
        self.assertEqual(quality["status"], "partial")
        self.assertEqual(quality["evidence_completeness"], "partial")
        self.assertEqual(quality["decision_status"], "tie")
        self.assertFalse(
            {
                "correctness",
                "completeness",
                "faithfulness",
                "hallucination_detection",
                "contextual_recall",
            }
            & {item["dimension"] for item in quality["excluded_dimensions"]}
        )
        for model in payload["models"]:
            relevancy = next(
                metric
                for metric in model["quality_metrics"]
                if metric["metric_name"] == "answer_relevancy"
            )
            self.assertEqual(relevancy["coverage"], 0.8)
            self.assertEqual(relevancy["failed_count"], 1)

    def test_exact_ties_are_reported_without_forcing_a_winner(self) -> None:
        evaluation_id, model_ids = self._create_evaluation(
            [
                {"name": "Model A", "score": 0.8, "latency_ms": 100},
                {"name": "Model B", "score": 0.8, "latency_ms": 100},
            ],
            count=5,
        )

        payload = self.client.get(
            f"/evaluations/{evaluation_id}/recommendations"
        ).json()

        for category_name in (
            "best_overall",
            "best_quality",
            "fastest",
            "most_reliable",
            "most_cost_efficient",
            "best_balanced",
        ):
            category = payload["categories"][category_name]
            self.assertEqual(category["decision_status"], "tie", category_name)
            self.assertEqual(
                category["candidate_model_execution_ids"],
                model_ids,
                category_name,
            )

    def test_classification_metrics_are_based_on_persisted_label_aggregates(
        self,
    ) -> None:
        evaluation_id, model_ids = self._create_evaluation(
            [
                {
                    "name": "Accurate classifier",
                    "predicted_labels": ["yes", "no", "yes", "no", "yes"],
                },
                {
                    "name": "Weak classifier",
                    "predicted_labels": ["no", "yes", "no", "yes", "no"],
                },
            ],
            count=5,
            task_type="classification",
            positive_label="yes",
        )

        payload = self.client.get(
            f"/evaluations/{evaluation_id}/recommendations"
        ).json()
        models = {model["model_execution_id"]: model for model in payload["models"]}

        self.assertEqual(models[model_ids[0]]["classification"]["status"], "available")
        self.assertEqual(models[model_ids[0]]["classification"]["accuracy"], 1.0)
        self.assertEqual(models[model_ids[1]]["classification"]["accuracy"], 0.0)
        self.assertEqual(
            payload["categories"]["best_quality"]["candidate_model_execution_ids"],
            [model_ids[0]],
        )

    def test_missing_cost_and_cross_currency_costs_are_not_zero_or_converted(
        self,
    ) -> None:
        missing_cost_id, missing_cost_models = self._create_evaluation(
            [
                {"name": "Unpriced A", "input_price": None},
                {"name": "Unpriced B", "input_price": None},
            ],
            count=5,
        )
        missing_payload = self.client.get(
            f"/evaluations/{missing_cost_id}/recommendations"
        ).json()
        missing_models = {
            model["model_execution_id"]: model
            for model in missing_payload["models"]
        }
        self.assertEqual(
            missing_models[missing_cost_models[0]]["cost"]["cost_status"],
            "missing_data",
        )
        self.assertIsNone(
            missing_models[missing_cost_models[0]]["cost"][
                "average_cost_per_successful_request"
            ]
        )
        self.assertEqual(
            missing_payload["categories"]["most_cost_efficient"][
                "decision_status"
            ],
            "insufficient_data",
        )

        currency_id, _ = self._create_evaluation(
            [
                {"name": "USD model", "currency": "USD"},
                {"name": "EUR model", "currency": "EUR"},
            ],
            count=5,
        )
        currency_payload = self.client.get(
            f"/evaluations/{currency_id}/recommendations"
        ).json()
        cost_recommendation = currency_payload["categories"]["most_cost_efficient"]
        self.assertEqual(cost_recommendation["decision_status"], "not_available")
        self.assertEqual(
            {group["currency"] for group in cost_recommendation["currency_groups"]},
            {"USD", "EUR"},
        )

    def test_free_models_tie_and_unknown_pricing_is_excluded(self) -> None:
        free_snapshot: dict[str, object] = {
            "status": "free",
            "source": "openrouter_free_variant",
            "currency": "USD",
            "input_cost_per_token": "0",
            "output_cost_per_token": "0",
        }
        free_id, free_models = self._create_evaluation(
            [
                {
                    "name": "Free A",
                    "score": 0.8,
                    "input_price": Decimal("0"),
                    "pricing_source": "openrouter_free_variant",
                    "pricing_snapshot": free_snapshot,
                },
                {
                    "name": "Free B",
                    "score": 0.8,
                    "input_price": Decimal("0"),
                    "pricing_source": "openrouter_free_variant",
                    "pricing_snapshot": free_snapshot,
                },
            ],
            count=5,
        )
        free_payload = self.client.get(
            f"/evaluations/{free_id}/recommendations"
        ).json()
        free_evidence = {
            model["model_execution_id"]: model["cost"]
            for model in free_payload["models"]
        }
        self.assertEqual(
            free_evidence[free_models[0]]["cost_status"],
            "free",
        )
        self.assertEqual(
            free_evidence[free_models[0]][
                "average_cost_per_successful_request"
            ],
            0.0,
        )
        self.assertEqual(
            free_payload["categories"]["most_cost_efficient"][
                "decision_status"
            ],
            "tie",
        )
        self.assertEqual(
            free_payload["categories"]["most_cost_efficient"][
                "candidate_model_execution_ids"
            ],
            free_models,
        )

        paid_id, paid_models = self._create_evaluation(
            [
                {
                    "name": "Free",
                    "score": 0.8,
                    "input_price": Decimal("0"),
                    "pricing_source": "openrouter_free_variant",
                    "pricing_snapshot": free_snapshot,
                },
                {
                    "name": "Paid",
                    "score": 0.8,
                    "input_price": Decimal("1000"),
                    "pricing_source": "litellm_catalog",
                    "pricing_snapshot": {
                        "status": "available",
                        "source": "litellm_catalog",
                        "currency": "USD",
                        "input_cost_per_token": "0.001",
                        "output_cost_per_token": "0",
                    },
                },
            ],
            count=5,
        )
        paid_payload = self.client.get(
            f"/evaluations/{paid_id}/recommendations"
        ).json()
        paid_costs = {
            model["model_execution_id"]: model["cost"]
            for model in paid_payload["models"]
        }
        self.assertEqual(paid_costs[paid_models[0]]["cost_status"], "free")
        self.assertEqual(paid_costs[paid_models[0]]["total_cost"], 0)
        self.assertEqual(paid_costs[paid_models[1]]["cost_status"], "available")
        self.assertGreater(
            paid_costs[paid_models[1]]["total_cost"],
            paid_costs[paid_models[0]]["total_cost"],
        )
        paid_recommendation = paid_payload["categories"]["most_cost_efficient"]
        self.assertEqual(
            paid_recommendation["candidate_model_execution_ids"],
            [paid_models[0]],
            paid_recommendation,
        )

        mixed_id, mixed_models = self._create_evaluation(
            [
                {
                    "name": "Free",
                    "score": 0.8,
                    "input_price": Decimal("0"),
                    "pricing_source": "openrouter_free_variant",
                    "pricing_snapshot": free_snapshot,
                },
                {
                    "name": "Unknown price",
                    "score": 0.8,
                    "input_price": None,
                    "pricing_source": "unavailable",
                    "pricing_snapshot": {
                        "status": "missing_data",
                        "source": "unavailable",
                        "input_cost_per_token": None,
                        "output_cost_per_token": None,
                    },
                },
            ],
            count=5,
            metric_names=["answer_relevancy"],
        )
        mixed_payload = self.client.get(
            f"/evaluations/{mixed_id}/recommendations"
        ).json()
        mixed_costs = {
            model["model_execution_id"]: model["cost"]
            for model in mixed_payload["models"]
        }
        self.assertEqual(mixed_costs[mixed_models[0]]["cost_status"], "free")
        self.assertEqual(
            mixed_costs[mixed_models[1]]["cost_status"],
            "missing_data",
        )
        self.assertEqual(
            mixed_payload["categories"]["most_cost_efficient"][
                "decision_status"
            ],
            "insufficient_data",
        )
        self.assertEqual(
            mixed_payload["categories"]["best_quality"][
                "evidence_completeness"
            ],
            "complete",
        )
        self.assertTrue(
            any(
                "cost evidence is missing_data" in warning
                for warning in mixed_payload["warnings"]
            )
        )
        for category_name in ("best_overall", "best_balanced"):
            self.assertTrue(
                any(
                    item["dimension"] == "average_cost_per_successful_request"
                    and "cost" in item["reason"].casefold()
                    for item in mixed_payload["categories"][category_name][
                        "excluded_dimensions"
                    ]
                )
            )

    def test_rag_without_context_and_legacy_task_types_are_not_scored(self) -> None:
        rag_id, rag_model_ids = self._create_evaluation(
            [{"name": "RAG model"}],
            count=5,
            task_type="rag",
        )
        rag_payload = self.client.get(
            f"/evaluations/{rag_id}/recommendations"
        ).json()
        rag_metrics = {
            metric["metric_name"]: metric
            for metric in rag_payload["models"][0]["quality_metrics"]
        }
        self.assertEqual(
            rag_model_ids,
            [rag_payload["models"][0]["model_execution_id"]],
        )
        self.assertEqual(
            rag_metrics["faithfulness"]["missing_data_count"],
            5,
        )
        self.assertEqual(
            rag_metrics["contextual_precision"]["missing_data_count"],
            5,
        )
        self.assertIsNone(rag_metrics["faithfulness"]["average_score"])

        legacy_id, _ = self._create_evaluation(
            [{"name": "Legacy model"}],
            count=5,
            task_type=None,
        )
        legacy_payload = self.client.get(
            f"/evaluations/{legacy_id}/recommendations"
        ).json()
        legacy_metrics = {
            metric["metric_name"]: metric
            for metric in legacy_payload["models"][0]["quality_metrics"]
        }
        self.assertEqual(
            legacy_metrics["faithfulness"]["not_applicable_count"],
            5,
        )

    def test_small_samples_are_ranked_and_incomplete_runs_remain_transparent(self) -> None:
        small_id, model_ids = self._create_evaluation(
            [
                {"name": "Small A", "score": 0.9},
                {"name": "Small B", "score": 0.8},
            ],
            count=4,
        )
        small_payload = self.client.get(
            f"/evaluations/{small_id}/recommendations"
        ).json()
        self.assertEqual(
            small_payload["categories"]["fastest"]["decision_status"],
            "tie",
        )
        self.assertEqual(
            small_payload["categories"]["fastest"]["candidate_model_execution_ids"],
            model_ids,
        )
        self.assertEqual(
            small_payload["categories"]["best_quality"]["decision_status"],
            "recommended",
        )
        self.assertEqual(
            small_payload["categories"]["best_quality"]["candidate_model_execution_ids"],
            [model_ids[0]],
        )

        incomplete_id, _ = self._create_evaluation(
            [
                {"name": "Incomplete A", "score": 0.9},
                {"name": "Incomplete B", "score": 0.8},
            ],
            count=5,
            run_status="completed_with_failures",
            evaluation_status="completed_with_failures",
        )
        incomplete_payload = self.client.get(
            f"/evaluations/{incomplete_id}/recommendations"
        ).json()
        self.assertEqual(
            incomplete_payload["evidence_completeness"],
            "partial",
        )
        self.assertTrue(incomplete_payload["warnings"])

    def test_single_quality_and_latency_observations_can_be_ranked(self) -> None:
        evaluation_id, model_ids = self._create_evaluation(
            [
                {"name": "Higher quality", "score": 0.9, "latency_ms": 200},
                {"name": "Faster", "score": 0.7, "latency_ms": 100},
            ],
            count=1,
        )

        payload = self.client.get(
            f"/evaluations/{evaluation_id}/recommendations"
        ).json()

        self.assertEqual(
            payload["categories"]["best_quality"]["decision_status"],
            "recommended",
        )
        self.assertEqual(
            payload["categories"]["best_quality"]["candidate_model_execution_ids"],
            [model_ids[0]],
        )
        self.assertEqual(
            payload["categories"]["fastest"]["decision_status"],
            "recommended",
        )
        self.assertEqual(
            payload["categories"]["fastest"]["candidate_model_execution_ids"],
            [model_ids[1]],
        )

    def test_single_classification_observation_can_be_ranked(self) -> None:
        evaluation_id, model_ids = self._create_evaluation(
            [
                {"name": "Correct classifier", "predicted_labels": ["yes"]},
                {"name": "Incorrect classifier", "predicted_labels": ["no"]},
            ],
            count=1,
            task_type="classification",
            positive_label="yes",
        )

        payload = self.client.get(
            f"/evaluations/{evaluation_id}/recommendations"
        ).json()

        self.assertEqual(
            payload["categories"]["best_quality"]["decision_status"],
            "recommended",
        )
        self.assertEqual(
            payload["categories"]["best_quality"]["candidate_model_execution_ids"],
            [model_ids[0]],
        )

    def test_reliability_uses_observed_leader_despite_overlapping_wilson_intervals(
        self,
    ) -> None:
        evaluation_id, model_ids = self._create_evaluation(
            [
                {"name": "Observed success", "success_count": 1},
                {"name": "Observed failure", "success_count": 0},
            ],
            count=1,
        )

        payload = self.client.get(
            f"/evaluations/{evaluation_id}/recommendations"
        ).json()

        self.assertEqual(
            payload["categories"]["most_reliable"]["decision_status"],
            "recommended",
        )
        self.assertEqual(
            payload["categories"]["most_reliable"]["candidate_model_execution_ids"],
            [model_ids[0]],
        )
        reliability = {
            item["model_execution_id"]: item["reliability"]
            for item in payload["models"]
        }
        self.assertLess(
            reliability[model_ids[0]]["wilson_95_lower"],
            reliability[model_ids[1]]["wilson_95_upper"],
        )
        self.assertTrue(
            any("small sample" in warning for warning in payload["warnings"])
        )

    def test_pending_requests_are_reported_and_excluded_from_evidence(self) -> None:
        evaluation_id, model_ids = self._create_evaluation(
            [{"name": "Pending model"}],
            count=5,
        )
        with self.session_factory() as db:
            evaluation = db.get(EvaluationJob, evaluation_id)
            if evaluation is None:
                self.fail("Evaluation fixture was not persisted.")
            run_id = evaluation.evaluation_run_id
            result = db.scalar(
                select(ExecutionResult)
                .where(ExecutionResult.model_execution_id == model_ids[0])
                .order_by(ExecutionResult.id.desc())
            )
            if result is None:
                self.fail("Execution result fixture was not persisted.")
            response_evaluation = db.scalar(
                select(ResponseEvaluation).where(
                    ResponseEvaluation.execution_result_id == result.id
                )
            )
            if response_evaluation is None:
                self.fail("Response evaluation fixture was not persisted.")
            db.delete(response_evaluation)
            result.status = "pending"
            db.commit()
        RunMetricsAggregator(self.session_factory).aggregate_run(
            run_id
        )

        payload = self.client.get(
            f"/evaluations/{evaluation_id}/recommendations"
        ).json()
        model = payload["models"][0]
        self.assertEqual(model["reliability"]["pending_requests"], 1)
        self.assertEqual(model["reliability"]["sample_count"], 4)
        self.assertTrue(model["reliability"]["eligible"])
        correctness = next(
            metric
            for metric in model["quality_metrics"]
            if metric["metric_name"] == "correctness"
        )
        self.assertEqual(correctness["pending_count"], 1)
        self.assertFalse(correctness["eligible"])
        self.assertEqual(correctness["coverage"], 0.8)
        self.assertEqual(
            correctness["reason"],
            "Some applicable metric results are still pending.",
        )

    def test_metric_evidence_is_scoped_to_the_requested_evaluation_job(self) -> None:
        evaluation_id, _ = self._create_evaluation(
            [{"name": "Model A"}, {"name": "Model B"}],
            count=5,
        )
        with self.session_factory() as db:
            first = db.get(EvaluationJob, evaluation_id)
            if first is None:
                self.fail("Evaluation fixture was not persisted.")
            second = EvaluationJob(
                evaluation_run_id=first.evaluation_run_id,
                status="completed",
                total_responses=0,
                processed_responses=0,
            )
            db.add(second)
            db.commit()
            second_id = second.id

        payload = self.client.get(
            f"/evaluations/{second_id}/recommendations"
        ).json()
        for model in payload["models"]:
            correctness = next(
                metric
                for metric in model["quality_metrics"]
                if metric["metric_name"] == "correctness"
            )
            self.assertEqual(correctness["scored_count"], 0)
            self.assertEqual(correctness["missing_data_count"], 5)

    def test_nonterminal_evaluations_are_rejected(self) -> None:
        evaluation_id, _ = self._create_evaluation(
            [{"name": "Model A"}],
            evaluation_status="running",
        )

        self.assertEqual(
            self.client.get(
                f"/evaluations/{evaluation_id}/recommendations"
            ).status_code,
            409,
        )
        self.assertEqual(
            self.client.get("/evaluations/99999/recommendations").status_code,
            404,
        )


class RecommendationMethodTests(TestCase):
    def test_wilson_interval_and_midrank_regret(self) -> None:
        lower, upper = _wilson_interval(10, 10)
        if lower is None or upper is None:
            self.fail("Wilson interval was not calculated.")
        self.assertLess(lower, 1)
        self.assertEqual(upper, 1)

        regrets = _midrank_regrets(
            {1: 0.9, 2: 0.8, 3: 0.8, 4: 0.1},
            "higher",
        )
        self.assertEqual(regrets[1], 0)
        self.assertEqual(regrets[2], regrets[3])
        self.assertEqual(regrets[4], 1)

    def test_service_rejects_nonterminal_job(self) -> None:
        evaluation = EvaluationJob(id=1, evaluation_run_id=1, status="running")
        with self.assertRaises(ValueError):
            RecommendationEngine().recommend(None, evaluation)  # type: ignore[arg-type]
