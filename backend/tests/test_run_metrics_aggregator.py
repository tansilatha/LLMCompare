from decimal import Decimal
from unittest import TestCase

from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.database import Base
from app.models import (
    Dataset,
    EvaluationRun,
    ExecutionResult,
    ModelExecution,
    ModelMetricAggregate,
    Project,
    TestCase as DatasetTestCase,
)
from app.services.run_metrics_aggregator import RunMetricsAggregator


class RunMetricsAggregatorTests(TestCase):
    def setUp(self) -> None:
        self.engine = create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        Base.metadata.create_all(bind=self.engine)
        self.session_factory = sessionmaker(bind=self.engine, autoflush=False)
        self.aggregator = RunMetricsAggregator(self.session_factory)

    def tearDown(self) -> None:
        self.engine.dispose()

    def _create_run(
        self,
        task_type: str | None,
        positive_label: str | None,
        result_specs: list[dict[str, object]],
        prices: tuple[Decimal | None, Decimal | None] = (
            Decimal("0.15"),
            Decimal("0.6"),
        ),
    ) -> tuple[int, int]:
        with self.session_factory() as db:
            project = Project(name="Metric aggregate project", description=None)
            db.add(project)
            db.flush()
            dataset = Dataset(
                project_id=project.id,
                name="Metric aggregate dataset",
                original_filename="cases.csv",
                test_case_count=len(result_specs),
                task_type=task_type,
                positive_label=positive_label,
            )
            db.add(dataset)
            db.flush()
            run = EvaluationRun(
                project_id=project.id,
                dataset_id=dataset.id,
                task_type_snapshot=task_type,
                positive_label_snapshot=positive_label,
                status="completed",
                total_test_cases=len(result_specs),
                total_models=1,
                total_executions=len(result_specs),
                completed_executions=len(result_specs),
            )
            db.add(run)
            db.flush()
            execution = ModelExecution(
                evaluation_run_id=run.id,
                model_config_id_snapshot=1,
                model_name_snapshot="Test model",
                provider_snapshot="openai",
                model_identifier_snapshot="openai/test",
                input_token_price_snapshot=prices[0],
                output_token_price_snapshot=prices[1],
                currency_snapshot="USD",
                parameters_snapshot={},
                status="completed",
                total_test_cases=len(result_specs),
                completed_executions=len(result_specs),
                failed_executions=sum(
                    spec["status"] == "failed" for spec in result_specs
                ),
            )
            db.add(execution)
            db.flush()
            for index, spec in enumerate(result_specs):
                test_case = DatasetTestCase(
                    dataset_id=dataset.id,
                    input=f"Input {index + 1}",
                    expected_output=None,
                    expected_label=spec.get("expected_label"),
                )
                db.add(test_case)
                db.flush()
                db.add(
                    ExecutionResult(
                        model_execution_id=execution.id,
                        test_case_id=test_case.id,
                        input_snapshot=test_case.input,
                        expected_output_snapshot=None,
                        expected_label_snapshot=spec.get("expected_label"),
                        actual_output=spec.get("actual_output"),
                        input_tokens=spec.get("input_tokens"),
                        output_tokens=spec.get("output_tokens"),
                        total_tokens=spec.get("total_tokens"),
                        duration_ms=spec.get("duration_ms"),
                        status=spec["status"],
                    )
                )
            db.commit()
            return run.id, execution.id

    def test_persists_classification_latency_and_partial_cost_status(self) -> None:
        run_id, execution_id = self._create_run(
            "classification",
            "yes",
            [
                {
                    "status": "succeeded",
                    "expected_label": "yes",
                    "actual_output": " YES ",
                    "input_tokens": 100,
                    "output_tokens": 50,
                    "total_tokens": 150,
                    "duration_ms": 100,
                },
                {
                    "status": "succeeded",
                    "expected_label": "no",
                    "actual_output": "uncertain",
                    "input_tokens": 20,
                    "output_tokens": 30,
                    "total_tokens": 50,
                    "duration_ms": 300,
                },
                {
                    "status": "failed",
                    "expected_label": "no",
                    "actual_output": None,
                    "duration_ms": 25,
                },
            ],
        )

        self.aggregator.aggregate_run(run_id)

        with self.session_factory() as db:
            aggregate = db.scalar(
                select(ModelMetricAggregate).where(
                    ModelMetricAggregate.model_execution_id == execution_id
                )
            )
            assert aggregate is not None
            self.assertEqual(aggregate.classification_status, "available")
            self.assertEqual(aggregate.classification_accuracy, 0.5)
            self.assertEqual(aggregate.classification_labels, ["no", "yes"])
            self.assertEqual(
                aggregate.classification_confusion_columns,
                ["no", "yes", None],
            )
            self.assertEqual(
                aggregate.classification_confusion_matrix,
                [[0, 0, 1], [0, 1, 0]],
            )
            self.assertEqual(aggregate.classification_invalid_predictions, 1)
            self.assertEqual(aggregate.execution_status, "available")
            self.assertEqual(aggregate.successful_requests, 2)
            self.assertEqual(aggregate.failed_requests, 1)
            self.assertAlmostEqual(aggregate.success_rate or 0, 2 / 3)
            self.assertEqual(aggregate.total_latency_ms, 425)
            self.assertEqual(aggregate.average_latency_ms, 200)
            self.assertEqual(aggregate.token_usage_status, "missing_data")
            self.assertIsNone(aggregate.total_tokens)
            self.assertEqual(aggregate.cost_status, "missing_data")
            self.assertIsNone(aggregate.total_cost)
            self.assertEqual(aggregate.average_successful_cost_status, "available")
            self.assertAlmostEqual(
                float(aggregate.average_cost_per_successful_request or 0),
                0.000033,
            )

    def test_persists_complete_token_and_cost_totals_idempotently(self) -> None:
        run_id, execution_id = self._create_run(
            "qa",
            None,
            [
                {
                    "status": "succeeded",
                    "actual_output": "First.",
                    "input_tokens": 100,
                    "output_tokens": 50,
                    "total_tokens": 150,
                    "duration_ms": 100,
                },
                {
                    "status": "succeeded",
                    "actual_output": "Second.",
                    "input_tokens": 20,
                    "output_tokens": 30,
                    "total_tokens": 50,
                    "duration_ms": 300,
                },
            ],
        )

        self.aggregator.aggregate_run(run_id)
        self.aggregator.aggregate_run(run_id)

        with self.session_factory() as db:
            aggregate = db.scalar(
                select(ModelMetricAggregate).where(
                    ModelMetricAggregate.model_execution_id == execution_id
                )
            )
            assert aggregate is not None
            self.assertEqual(aggregate.classification_status, "not_applicable")
            self.assertEqual(aggregate.token_usage_status, "available")
            self.assertEqual(aggregate.prompt_tokens, 120)
            self.assertEqual(aggregate.completion_tokens, 80)
            self.assertEqual(aggregate.total_tokens, 200)
            self.assertEqual(aggregate.cost_status, "available")
            self.assertAlmostEqual(float(aggregate.total_cost or 0), 0.000066)
            self.assertEqual(aggregate.average_successful_cost_status, "available")
            self.assertAlmostEqual(
                float(aggregate.average_cost_per_successful_request or 0),
                0.000033,
            )
            self.assertEqual(
                db.scalar(select(ModelMetricAggregate.id).where(
                    ModelMetricAggregate.model_execution_id == execution_id
                )),
                aggregate.id,
            )
            results = list(
                db.scalars(
                    select(ExecutionResult).where(
                        ExecutionResult.model_execution_id == execution_id
                    )
                ).all()
            )
            self.assertTrue(all(result.cost_status == "available" for result in results))
            self.assertAlmostEqual(float(results[0].request_cost or 0), 0.000045)
            self.assertEqual(results[0].cost_currency, "USD")


if __name__ == "__main__":
    import unittest

    unittest.main()
