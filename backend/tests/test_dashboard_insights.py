from datetime import datetime, timedelta, timezone
from unittest import TestCase

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.database import Base, get_db
from app.main import app
from app.services.evaluation_engine import EVALUATION_METRIC_NAMES
from app.models import (
    Dataset,
    EvaluationJob,
    EvaluationOrchestration,
    EvaluationRun,
    ExecutionResult,
    MetricResult,
    ModelConfig,
    ModelExecution,
    Project,
    ResponseEvaluation,
    TestCase as DatasetTestCase,
)


class DashboardInsightsApiTests(TestCase):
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

    def test_dashboard_summarizes_persisted_records_and_metric_outcomes(self) -> None:
        self._create_history()

        response = self.client.get("/dashboard/insights")

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        overview = payload["overview"]
        self.assertEqual(overview["total_projects"], 1)
        self.assertEqual(overview["total_datasets"], 1)
        self.assertEqual(overview["total_configured_models"], 2)
        self.assertEqual(overview["total_evaluation_runs"], 5)
        self.assertEqual(overview["completed_evaluations"], 1)
        self.assertEqual(overview["partially_completed_evaluations"], 1)
        self.assertEqual(overview["running_evaluations"], 1)
        self.assertEqual(overview["pending_evaluations"], 1)
        self.assertEqual(overview["failed_evaluations"], 1)

        metrics = {
            metric["metric_name"]: metric for metric in payload["metrics"]
        }
        relevancy = metrics["answer_relevancy"]
        self.assertAlmostEqual(relevancy["average_score"], 0.85)
        self.assertEqual(relevancy["scored_results"], 2)
        self.assertEqual(relevancy["failed_results"], 1)
        correctness = metrics["correctness"]
        self.assertIsNone(correctness["average_score"])
        self.assertEqual(correctness["missing_score_results"], 1)
        self.assertEqual(correctness["skipped_results"], 3)
        self.assertEqual(correctness["pending_results"], 1)

        recent = next(
            item
            for item in payload["recent_evaluations"]
            if item["orchestration_id"] == 1
        )
        self.assertEqual(recent["project_name"], "Research")
        self.assertEqual(recent["dataset_name"], "Support questions")
        self.assertEqual(recent["model_names"], ["Model Alpha", "Model Beta"])
        self.assertEqual(recent["evaluation_id"], 1)
        self.assertEqual(recent["orchestration_id"], 1)

        latest = payload["latest_comparison"]
        self.assertEqual(latest["comparison"]["comparison_status"], "partial")
        self.assertEqual(
            latest["comparison"]["best_by_metric"]["answer_relevancy"][
                "model_execution_ids"
            ],
            [2],
        )
        self.assertIsNone(latest["comparison"]["overall_winner"])

        activity_dates = {item["date"] for item in payload["evaluation_activity"]}
        self.assertGreaterEqual(len(activity_dates), 2)
        trend_points = payload["metric_trends"]
        self.assertGreaterEqual(len(trend_points), 2)
        self.assertTrue(
            all(point["average_score"] > 0 for point in trend_points)
        )
        activity_types = {
            item["activity_type"] for item in payload["recent_activity"]
        }
        self.assertIn("project_created", activity_types)
        self.assertIn("dataset_uploaded", activity_types)
        self.assertTrue(
            any(kind.startswith("evaluation_") for kind in activity_types)
        )

    def test_dashboard_returns_explicit_empty_metrics_without_fake_trends(self) -> None:
        response = self.client.get("/dashboard/insights")

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["overview"]["total_evaluation_runs"], 0)
        self.assertEqual(payload["recent_evaluations"], [])
        self.assertEqual(payload["recent_activity"], [])
        self.assertEqual(payload["evaluation_activity"], [])
        self.assertEqual(payload["metric_trends"], [])
        self.assertIsNone(payload["latest_comparison"])
        self.assertEqual(
            [metric["average_score"] for metric in payload["metrics"]],
            [None] * len(EVALUATION_METRIC_NAMES),
        )

    def _create_history(self) -> None:
        now = datetime.now(timezone.utc)
        with self.session_factory() as db:
            project = Project(
                name="Research",
                description="Evaluation dashboard fixture",
                created_at=now - timedelta(hours=2),
            )
            db.add(project)
            db.flush()
            dataset = Dataset(
                project_id=project.id,
                name="Support questions",
                original_filename="support.csv",
                test_case_count=2,
                uploaded_at=now - timedelta(days=1),
            )
            db.add(dataset)
            db.flush()
            test_cases = [
                DatasetTestCase(
                    dataset_id=dataset.id,
                    input=f"Question {index}",
                    expected_output=f"Answer {index}",
                )
                for index in (1, 2)
            ]
            db.add_all(test_cases)
            db.flush()

            model_configs = [
                ModelConfig(
                    project_id=project.id,
                    name=name,
                    provider="fixture",
                    model_identifier=f"fixture/{name.lower().replace(' ', '-')}",
                    parameters={},
                    created_at=now - timedelta(days=6 - index),
                )
                for index, name in enumerate(("Model Alpha", "Model Beta"))
            ]
            db.add_all(model_configs)
            db.flush()

            run = EvaluationRun(
                project_id=project.id,
                dataset_id=dataset.id,
                status="completed",
                total_test_cases=2,
                total_models=2,
                total_executions=4,
                completed_executions=4,
                failed_executions=0,
                created_at=now - timedelta(days=2),
                started_at=now - timedelta(days=2),
                completed_at=now - timedelta(days=1),
            )
            db.add(run)
            db.flush()

            other_statuses = (
                ("running", now - timedelta(days=1)),
                ("pending", now - timedelta(days=1)),
                ("failed", now - timedelta(days=2)),
                ("completed_with_failures", now - timedelta(days=3)),
            )
            db.add_all(
                EvaluationRun(
                    project_id=project.id,
                    dataset_id=dataset.id,
                    status=run_status,
                    total_test_cases=1,
                    total_models=1,
                    total_executions=1,
                    completed_executions=0,
                    failed_executions=0,
                    created_at=created_at,
                    completed_at=(
                        created_at if run_status == "failed" else None
                    ),
                )
                for run_status, created_at in other_statuses
            )

            model_executions = [
                ModelExecution(
                    evaluation_run_id=run.id,
                    model_config_id=model_config.id,
                    model_config_id_snapshot=model_config.id,
                    model_name_snapshot=model_config.name,
                    provider_snapshot=model_config.provider,
                    model_identifier_snapshot=model_config.model_identifier,
                    parameters_snapshot={},
                    status="completed",
                    total_test_cases=2,
                    completed_executions=2,
                    failed_executions=0,
                    created_at=now - timedelta(days=2),
                    completed_at=now - timedelta(days=1),
                )
                for model_config in model_configs
            ]
            db.add_all(model_executions)
            db.flush()

            generated_results = [
                ExecutionResult(
                    model_execution_id=model_executions[0].id,
                    test_case_id=test_cases[0].id,
                    input_snapshot="Question 1",
                    expected_output_snapshot="Answer 1",
                    actual_output="Response A",
                    status="succeeded",
                    created_at=now - timedelta(days=2),
                    completed_at=now - timedelta(days=2),
                ),
                ExecutionResult(
                    model_execution_id=model_executions[1].id,
                    test_case_id=test_cases[0].id,
                    input_snapshot="Question 1",
                    expected_output_snapshot="Answer 1",
                    actual_output="Response B",
                    status="succeeded",
                    created_at=now - timedelta(days=1),
                    completed_at=now - timedelta(days=1),
                ),
                ExecutionResult(
                    model_execution_id=model_executions[0].id,
                    test_case_id=test_cases[1].id,
                    input_snapshot="Question 2",
                    expected_output_snapshot="Answer 2",
                    actual_output="Response A2",
                    status="succeeded",
                    created_at=now - timedelta(days=1),
                    completed_at=now - timedelta(days=1),
                ),
                ExecutionResult(
                    model_execution_id=model_executions[1].id,
                    test_case_id=test_cases[1].id,
                    input_snapshot="Question 2",
                    expected_output_snapshot="Answer 2",
                    actual_output="Response B2",
                    status="succeeded",
                    created_at=now - timedelta(days=1),
                    completed_at=now - timedelta(days=1),
                ),
            ]
            db.add_all(generated_results)
            db.flush()

            job = EvaluationJob(
                evaluation_run_id=run.id,
                status="completed_with_failures",
                total_responses=4,
                processed_responses=4,
                failed_responses=1,
                created_at=now - timedelta(days=1),
                completed_at=now - timedelta(days=1),
            )
            db.add(job)
            db.flush()

            response_evaluations = [
                ResponseEvaluation(
                    evaluation_job_id=job.id,
                    execution_result_id=generated_results[index].id,
                    status="failed" if index == 2 else "completed",
                    created_at=now - timedelta(days=1),
                    completed_at=now - timedelta(days=1),
                )
                for index in range(4)
            ]
            db.add_all(response_evaluations)
            db.flush()
            db.add_all(
                [
                    MetricResult(
                        response_evaluation_id=response_evaluations[0].id,
                        metric_name="answer_relevancy",
                        score=0.8,
                        status="completed",
                        created_at=now - timedelta(days=2),
                        completed_at=now - timedelta(days=2),
                    ),
                    MetricResult(
                        response_evaluation_id=response_evaluations[0].id,
                        metric_name="correctness",
                        score=None,
                        status="completed",
                        created_at=now - timedelta(days=1),
                        completed_at=now - timedelta(days=1),
                    ),
                    MetricResult(
                        response_evaluation_id=response_evaluations[1].id,
                        metric_name="answer_relevancy",
                        score=0.9,
                        status="completed",
                        created_at=now - timedelta(days=1),
                        completed_at=now - timedelta(days=1),
                    ),
                    MetricResult(
                        response_evaluation_id=response_evaluations[1].id,
                        metric_name="correctness",
                        score=None,
                        status="skipped",
                        created_at=now - timedelta(days=1),
                        completed_at=now - timedelta(days=1),
                    ),
                    MetricResult(
                        response_evaluation_id=response_evaluations[2].id,
                        metric_name="answer_relevancy",
                        score=None,
                        status="failed",
                        created_at=now - timedelta(days=1),
                        completed_at=now - timedelta(days=1),
                    ),
                    MetricResult(
                        response_evaluation_id=response_evaluations[2].id,
                        metric_name="correctness",
                        score=None,
                        status="skipped",
                        created_at=now - timedelta(days=1),
                        completed_at=now - timedelta(days=1),
                    ),
                    MetricResult(
                        response_evaluation_id=response_evaluations[3].id,
                        metric_name="answer_relevancy",
                        score=None,
                        status="skipped",
                        created_at=now - timedelta(days=1),
                        completed_at=now - timedelta(days=1),
                    ),
                    MetricResult(
                        response_evaluation_id=response_evaluations[3].id,
                        metric_name="correctness",
                        score=None,
                        status="skipped",
                        created_at=now - timedelta(days=1),
                        completed_at=now - timedelta(days=1),
                    ),
                ]
            )
            pending_job = EvaluationJob(
                evaluation_run_id=run.id,
                status="pending",
                total_responses=1,
                processed_responses=0,
                failed_responses=0,
                created_at=now,
            )
            db.add(pending_job)
            db.flush()
            pending_response = ResponseEvaluation(
                evaluation_job_id=pending_job.id,
                execution_result_id=generated_results[3].id,
                status="pending",
                created_at=now,
            )
            pending_response.metric_results.extend(
                [
                    MetricResult(
                        metric_name="answer_relevancy",
                        score=None,
                        status="pending",
                        created_at=now,
                    ),
                    MetricResult(
                        metric_name="correctness",
                        score=None,
                        status="pending",
                        created_at=now,
                    ),
                ]
            )
            db.add(pending_response)
            db.add(
                EvaluationOrchestration(
                    evaluation_run_id=run.id,
                    evaluation_job_id=job.id,
                    status="partially_completed",
                    current_stage="completed",
                    created_at=now - timedelta(days=2),
                    completed_at=now - timedelta(days=1),
                )
            )
            db.commit()
