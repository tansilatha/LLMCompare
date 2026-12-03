from decimal import Decimal
from unittest import TestCase
from typing import TypedDict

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
from app.services.run_metrics_aggregator import RunMetricsAggregator


class EvaluationFixture(TypedDict):
    evaluation_id: int
    run_id: int
    model_execution_ids: list[int]
    test_case_ids: list[int]
    result_ids: dict[tuple[int, int], int]


class ModelComparisonApiTests(TestCase):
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
        evaluation_status: str = "completed_with_failures",
        include_results: bool = True,
    ) -> EvaluationFixture:
        with self.session_factory() as db:
            project = Project(name="Comparison project", description=None)
            db.add(project)
            db.flush()
            dataset = Dataset(
                project_id=project.id,
                name="Comparison dataset",
                original_filename="comparison.csv",
                test_case_count=3,
            )
            db.add(dataset)
            db.flush()

            test_cases = [
                DatasetTestCase(
                    dataset_id=dataset.id,
                    input=f"Question {index}",
                    expected_output=(
                        None if index == 3 else f"Expected {index}"
                    ),
                )
                for index in range(1, 4)
            ]
            db.add_all(test_cases)
            db.flush()
            test_case_ids = [case.id for case in test_cases]

            run = EvaluationRun(
                project_id=project.id,
                dataset_id=dataset.id,
                status="completed_with_failures",
                total_test_cases=3,
                total_models=3,
                total_executions=9,
                completed_executions=9,
                failed_executions=4,
            )
            db.add(run)
            db.flush()

            model_specs = [
                ("Model A", "openai/model-a", "completed", 0),
                (
                    "Model B",
                    "anthropic/model-b",
                    "completed_with_failures",
                    1,
                ),
                ("Model C", "google/model-c", "failed", 3),
            ]
            model_executions = []
            for index, (name, identifier, model_status, failures) in enumerate(
                model_specs,
                start=1,
            ):
                model_execution = ModelExecution(
                    evaluation_run_id=run.id,
                    model_config_id_snapshot=index,
                    model_name_snapshot=name,
                    provider_snapshot=identifier.split("/")[0],
                    model_identifier_snapshot=identifier,
                    parameters_snapshot={},
                    status=model_status,
                    total_test_cases=3,
                    completed_executions=3,
                    failed_executions=failures,
                )
                db.add(model_execution)
                model_executions.append(model_execution)
            db.flush()

            result_ids: dict[tuple[int, int], int] = {}
            model_case_specs = [
                [
                    ("succeeded", "A response 1"),
                    ("succeeded", "A response 2"),
                    ("succeeded", "A response 3"),
                ],
                [
                    ("succeeded", "B response 1"),
                    ("succeeded", "B response 2"),
                    ("failed", None),
                ],
                [
                    ("failed", None),
                    ("failed", None),
                    ("failed", None),
                ],
            ]
            for model_index, model_execution in enumerate(model_executions):
                for case_index, (result_status, output) in enumerate(
                    model_case_specs[model_index]
                ):
                    result = ExecutionResult(
                        model_execution_id=model_execution.id,
                        test_case_id=test_case_ids[case_index],
                        input_snapshot=f"Question {case_index + 1}",
                        expected_output_snapshot=(
                            None
                            if case_index == 2
                            else f"Expected {case_index + 1}"
                        ),
                        actual_output=output,
                        status=result_status,
                        error_code=(
                            "provider_timeout" if result_status == "failed" else None
                        ),
                        error_message=(
                            "The model provider request timed out."
                            if result_status == "failed"
                            else None
                        ),
                    )
                    db.add(result)
                    db.flush()
                    result_ids[(model_index, case_index)] = result.id

            successful_result_ids = []
            for (model_index, case_index), result_id in result_ids.items():
                if model_case_specs[model_index][case_index][0] == "succeeded":
                    successful_result_ids.append(result_id)
            evaluation = EvaluationJob(
                evaluation_run_id=run.id,
                status=evaluation_status,
                total_responses=(
                    len(successful_result_ids) if include_results else 0
                ),
                processed_responses=(
                    len(successful_result_ids) if include_results else 0
                ),
                failed_responses=1 if include_results else 0,
            )
            db.add(evaluation)
            db.flush()

            if include_results:
                for result_id in successful_result_ids:
                    model_index, case_index = next(
                        key for key, value in result_ids.items() if value == result_id
                    )
                    response_status = (
                        "completed_with_failures"
                        if model_index == 0 and case_index == 1
                        else "completed"
                    )
                    response_evaluation = ResponseEvaluation(
                        evaluation_job_id=evaluation.id,
                        execution_result_id=result_id,
                        status=response_status,
                    )
                    db.add(response_evaluation)
                    db.flush()

                    metric_specs = []
                    if not (model_index == 0 and case_index == 1):
                        answer_scores = {
                            (0, 0): 0.9,
                            (0, 2): 0.9,
                            (1, 0): 0.85,
                            (1, 1): 0.8,
                        }
                        metric_specs.append(
                            MetricResult(
                                response_evaluation_id=response_evaluation.id,
                                metric_name="answer_relevancy",
                                score=answer_scores[(model_index, case_index)],
                                status="completed",
                                reason="Mock relevancy reason.",
                            )
                        )

                    if model_index == 0 and case_index == 1:
                        metric_specs.append(
                            MetricResult(
                                response_evaluation_id=response_evaluation.id,
                                metric_name="correctness",
                                score=None,
                                status="failed",
                                error_code="metric_evaluation_failed",
                                error_message="The evaluation metric could not be completed.",
                            )
                        )
                    elif model_index == 0 and case_index == 2:
                        metric_specs.append(
                            MetricResult(
                                response_evaluation_id=response_evaluation.id,
                                metric_name="correctness",
                                score=None,
                                status="skipped",
                                reason="Expected output is not available.",
                            )
                        )
                    else:
                        correctness_scores = {
                            (0, 0): 0.8,
                            (1, 0): 0.95,
                            (1, 1): 0.9,
                        }
                        metric_specs.append(
                            MetricResult(
                                response_evaluation_id=response_evaluation.id,
                                metric_name="correctness",
                                score=correctness_scores[(model_index, case_index)],
                                status="completed",
                                reason="Mock correctness reason.",
                            )
                        )
                    db.add_all(metric_specs)

            db.commit()
            return {
                "evaluation_id": evaluation.id,
                "run_id": run.id,
                "model_execution_ids": [
                    model.id for model in model_executions
                ],
                "test_case_ids": test_case_ids,
                "result_ids": result_ids,
            }

    def test_model_aggregates_exclude_non_scores_and_find_metric_winners(self) -> None:
        created = self._create_evaluation()
        evaluation_id = created["evaluation_id"]
        response = self.client.get(
            f"/evaluations/{evaluation_id}/comparison"
        )

        self.assertEqual(response.status_code, 200)
        comparison = response.json()
        model_a, model_b, model_c = comparison["models"]
        self.assertEqual(comparison["comparison_status"], "partial")
        self.assertEqual(comparison["evaluation_status"], "completed_with_failures")
        self.assertEqual(comparison["overall_winner"], None)
        self.assertEqual(
            set(comparison["best_by_metric"]),
            {"answer_relevancy", "correctness"},
        )
        self.assertEqual(model_a["successful_generations"], 3)
        self.assertEqual(model_a["responses_in_job"], 3)
        self.assertEqual(model_a["responses_with_scores"], 2)
        self.assertEqual(
            model_a["metrics"]["answer_relevancy"]["average_score"],
            0.9,
        )
        self.assertEqual(
            model_a["metrics"]["answer_relevancy"][
                "pending_or_missing_results"
            ],
            1,
        )
        self.assertEqual(
            model_a["metrics"]["correctness"]["skipped_results"],
            1,
        )
        self.assertEqual(
            model_a["metrics"]["correctness"]["failed_results"],
            1,
        )
        self.assertAlmostEqual(
            model_b["metrics"]["correctness"]["average_score"],
            0.925,
        )
        self.assertIsNone(
            model_c["metrics"]["answer_relevancy"]["average_score"]
        )
        self.assertEqual(model_c["responses_in_job"], 0)
        self.assertEqual(
            comparison["best_by_metric"]["answer_relevancy"][
                "model_execution_ids"
            ],
            [created["model_execution_ids"][0]],
        )
        self.assertEqual(
            comparison["best_by_metric"]["correctness"][
                "model_execution_ids"
            ],
            [created["model_execution_ids"][1]],
        )
        self.assertEqual(comparison["totals"]["planned_model_responses"], 9)
        self.assertEqual(comparison["totals"]["successful_generations"], 5)
        self.assertEqual(comparison["totals"]["failed_generations"], 4)
        self.assertEqual(comparison["totals"]["scored_metric_results"], 7)
        self.assertEqual(comparison["totals"]["skipped_metric_results"], 1)
        self.assertEqual(comparison["totals"]["failed_metric_results"], 1)
        self.assertEqual(
            comparison["totals"]["pending_or_missing_metric_results"],
            21,
        )

    def test_selected_metrics_only_contribute_to_comparison_coverage(self) -> None:
        created = self._create_evaluation()
        with self.session_factory() as db:
            run = db.get(EvaluationRun, created["run_id"])
            self.assertIsNotNone(run)
            run.metric_names = ["answer_relevancy"]
            db.commit()

        comparison = self.client.get(
            f"/evaluations/{created['evaluation_id']}/comparison"
        ).json()

        self.assertEqual(
            set(comparison["best_by_metric"]),
            {"answer_relevancy"},
        )
        self.assertTrue(
            all(
                set(model["metrics"]) == {"answer_relevancy"}
                for model in comparison["models"]
            )
        )
        self.assertEqual(comparison["totals"]["scored_metric_results"], 4)
        self.assertEqual(comparison["totals"]["failed_metric_results"], 0)
        self.assertEqual(
            comparison["totals"]["pending_or_missing_metric_results"],
            1,
        )
        unselected_filter = self.client.get(
            f"/evaluations/{created['evaluation_id']}/comparison/test-cases",
            params={"metric_name": "correctness"},
        )
        self.assertEqual(unselected_filter.status_code, 422)

    def test_comparison_exposes_persisted_aggregate_and_cost_statuses(self) -> None:
        created = self._create_evaluation()
        RunMetricsAggregator(self.session_factory).aggregate_run(
            created["run_id"]
        )

        comparison = self.client.get(
            f"/evaluations/{created['evaluation_id']}/comparison"
        ).json()
        first_model = comparison["models"][0]
        self.assertEqual(
            first_model["aggregates"]["classification_status"],
            "not_applicable",
        )
        self.assertEqual(
            first_model["aggregates"]["execution_status"],
            "available",
        )
        self.assertEqual(
            first_model["aggregates"]["token_usage_status"],
            "missing_data",
        )
        self.assertEqual(
            first_model["aggregates"]["cost_status"],
            "missing_data",
        )
        self.assertEqual(
            comparison["evaluation_costs"],
            [
                {
                    "currency": "USD",
                    "status": "missing_data",
                    "total_cost": None,
                    "model_count": 3,
                }
            ],
        )

        case_results = self.client.get(
            f"/evaluations/{created['evaluation_id']}/comparison/test-cases",
            params={"test_case_id": created["test_case_ids"][0]},
        ).json()
        request_cost = case_results["items"][0]["models"][0]
        self.assertIsNone(request_cost["request_cost"])
        self.assertEqual(request_cost["cost_status"], "missing_data")

    def test_comparison_exposes_free_costs_and_pricing_source(self) -> None:
        created = self._create_evaluation()
        with self.session_factory() as db:
            model_execution = db.get(
                ModelExecution,
                created["model_execution_ids"][0],
            )
            assert model_execution is not None
            model_execution.pricing_source_snapshot = (
                "openrouter_free_variant"
            )
            model_execution.pricing_snapshot = {
                "status": "free",
                "source": "openrouter_free_variant",
                "currency": "USD",
                "input_cost_per_token": "0",
                "output_cost_per_token": "0",
            }
            results = list(model_execution.results)
            for result in results:
                if result.status == "succeeded":
                    result.input_tokens = 20
                    result.output_tokens = 10
            db.commit()

        RunMetricsAggregator(self.session_factory).aggregate_run(
            created["run_id"]
        )
        comparison = self.client.get(
            f"/evaluations/{created['evaluation_id']}/comparison"
        ).json()
        first_model = comparison["models"][0]
        self.assertEqual(first_model["aggregates"]["cost_status"], "free")
        self.assertEqual(
            Decimal(str(first_model["aggregates"]["total_cost"])),
            Decimal(0),
        )

        case_results = self.client.get(
            f"/evaluations/{created['evaluation_id']}/comparison/test-cases",
            params={"test_case_id": created["test_case_ids"][0]},
        ).json()
        request_cost = case_results["items"][0]["models"][0]
        self.assertEqual(
            Decimal(str(request_cost["request_cost"])),
            Decimal(0),
        )
        self.assertEqual(request_cost["cost_status"], "free")
        self.assertEqual(request_cost["cost_source"], "openrouter_free_variant")

    def test_per_test_case_comparison_includes_generation_and_metric_failures(
        self,
    ) -> None:
        created = self._create_evaluation()
        evaluation_id = created["evaluation_id"]
        case_id = created["test_case_ids"][1]

        response = self.client.get(
            f"/evaluations/{evaluation_id}/comparison/test-cases",
            params={"test_case_id": case_id},
        )

        self.assertEqual(response.status_code, 200)
        page = response.json()
        self.assertEqual(page["total_test_cases"], 1)
        case = page["items"][0]
        self.assertEqual(case["test_case_id"], case_id)
        model_a, model_b, model_c = case["models"]
        self.assertEqual(model_a["actual_output"], "A response 2")
        self.assertEqual(
            {
                metric["metric_name"]: metric["status"]
                for metric in model_a["metrics"]
            },
            {
                "answer_relevancy": "not_evaluated",
                "completeness": "not_evaluated",
                "faithfulness": "not_evaluated",
                "hallucination_detection": "not_evaluated",
                "contextual_recall": "not_evaluated",
                "correctness": "failed",
            },
        )
        self.assertEqual(model_b["actual_output"], "B response 2")
        self.assertEqual(model_c["execution_status"], "failed")
        self.assertIsNone(model_c["actual_output"])
        self.assertEqual(
            set(case["best_by_metric"]),
            {"answer_relevancy", "correctness"},
        )
        self.assertEqual(
            case["best_by_metric"]["answer_relevancy"]["model_execution_ids"],
            [created["model_execution_ids"][1]],
        )

    def test_per_test_case_comparison_paginates_and_validates_filters(self) -> None:
        created = self._create_evaluation()
        evaluation_id = created["evaluation_id"]

        page = self.client.get(
            f"/evaluations/{evaluation_id}/comparison/test-cases",
            params={
                "limit": 1,
                "offset": 1,
                "metric_name": "answer_relevancy",
            },
        )
        self.assertEqual(page.status_code, 200)
        self.assertEqual(page.json()["total_test_cases"], 3)
        self.assertEqual(len(page.json()["items"]), 1)
        self.assertEqual(
            len(page.json()["items"][0]["models"][0]["metrics"]),
            1,
        )

        self.assertEqual(
            self.client.get(
                f"/evaluations/{evaluation_id}/comparison/test-cases",
                params={"test_case_id": 99999},
            ).status_code,
            404,
        )
        self.assertEqual(
            self.client.get(
                f"/evaluations/{evaluation_id}/comparison/test-cases",
                params={"metric_name": "unsupported_metric"},
            ).status_code,
            422,
        )
        for removed_metric in ("contextual_precision", "contextual_relevancy"):
            self.assertEqual(
                self.client.get(
                    f"/evaluations/{evaluation_id}/comparison/test-cases",
                    params={"metric_name": removed_metric},
                ).status_code,
                422,
            )

    def test_tied_metric_winners_include_all_models(self) -> None:
        created = self._create_evaluation()
        model_b_id = created["model_execution_ids"][1]

        with self.session_factory() as db:
            model_b_results = list(
                db.scalars(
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
                        ResponseEvaluation.evaluation_job_id
                        == created["evaluation_id"],
                        ExecutionResult.model_execution_id == model_b_id,
                        MetricResult.status == "completed",
                    )
                ).all()
            )
            for result in model_b_results:
                result.score = (
                    0.9 if result.metric_name == "answer_relevancy" else 0.8
                )
            db.commit()

        comparison = self.client.get(
            f"/evaluations/{created['evaluation_id']}/comparison"
        ).json()
        self.assertEqual(
            comparison["best_by_metric"]["answer_relevancy"][
                "model_execution_ids"
            ],
            created["model_execution_ids"][:2],
        )
        self.assertEqual(
            comparison["best_by_metric"]["correctness"][
                "model_execution_ids"
            ],
            created["model_execution_ids"][:2],
        )

    def test_invalid_running_and_empty_evaluations(self) -> None:
        self.assertEqual(
            self.client.get("/evaluations/99999/comparison").status_code,
            404,
        )
        running = self._create_evaluation(evaluation_status="running")
        self.assertEqual(
            self.client.get(
                f"/evaluations/{running['evaluation_id']}/comparison"
            ).status_code,
            409,
        )

        empty = self._create_evaluation(
            evaluation_status="failed",
            include_results=False,
        )
        response = self.client.get(
            f"/evaluations/{empty['evaluation_id']}/comparison"
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["comparison_status"], "no_scores")
        self.assertEqual(len(response.json()["models"]), 3)
        self.assertEqual(
            response.json()["best_by_metric"]["correctness"][
                "model_execution_ids"
            ],
            [],
        )
