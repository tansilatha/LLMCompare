from datetime import datetime, timezone
from unittest import TestCase

from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker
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
    ModelExecution,
    Project,
    ResponseEvaluation,
    TestCase as DatasetTestCase,
)
from app.routers.orchestrations import get_orchestration_service
from app.services.evaluation_engine import (
    EVALUATION_METRIC_NAMES,
    EvaluationEngine,
)
from app.services.evaluation_orchestrator import EvaluationOrchestrator


class MockModelRunner:
    def __init__(
        self,
        session_factory,
        failed_model_config_ids: set[int] | None = None,
    ) -> None:
        self._session_factory = session_factory
        self._failed_model_config_ids = failed_model_config_ids or set()
        self.observed_stages: list[tuple[str, str]] = []

    def execute_run(self, run_id: int) -> None:
        with self._session_factory() as db:
            run = db.get(EvaluationRun, run_id)
            if run is None:
                raise LookupError("Run not found.")
            orchestration = db.scalar(
                select(EvaluationOrchestration).where(
                    EvaluationOrchestration.evaluation_run_id == run_id
                )
            )
            if orchestration is not None:
                self.observed_stages.append(
                    (orchestration.status, orchestration.current_stage)
                )

            run.status = "running"
            started_at = datetime.now(timezone.utc)
            run.started_at = started_at
            completed = 0
            failed = 0
            for model_execution in run.model_executions:
                model_execution.status = "running"
                model_succeeded = 0
                model_failed = 0
                for result in model_execution.results:
                    should_fail = (
                        model_execution.model_config_id_snapshot
                        in self._failed_model_config_ids
                    )
                    result.started_at = started_at
                    result.completed_at = started_at
                    if should_fail:
                        result.status = "failed"
                        result.error_code = "mock_provider_failure"
                        result.error_message = "Mock model request failed."
                        model_failed += 1
                        failed += 1
                    else:
                        result.status = "succeeded"
                        result.actual_output = (
                            f"Generated answer for {result.input_snapshot}"
                        )
                        model_succeeded += 1
                    completed += 1

                model_execution.completed_executions = (
                    model_succeeded + model_failed
                )
                model_execution.failed_executions = model_failed
                model_execution.status = (
                    "completed"
                    if model_failed == 0
                    else (
                        "completed_with_failures"
                        if model_succeeded
                        else "failed"
                    )
                )
                model_execution.started_at = started_at
                model_execution.completed_at = started_at

            run.completed_executions = completed
            run.failed_executions = failed
            run.status = (
                "completed"
                if failed == 0
                else (
                    "completed_with_failures"
                    if completed > failed
                    else "failed"
                )
            )
            run.completed_at = started_at
            db.commit()


class MockEvaluationEngine:
    def __init__(
        self,
        session_factory,
        fail_first_response: bool = False,
        fail_all_metrics: bool = False,
        judge_configured: bool = True,
    ) -> None:
        self._session_factory = session_factory
        self._job_factory = EvaluationEngine(
            session_factory=session_factory,
            judge_model="mock/judge",
        )
        self._fail_first_response = fail_first_response
        self._fail_all_metrics = fail_all_metrics
        self._judge_configured = judge_configured
        self.observed_stages: list[tuple[str, str]] = []

    @property
    def judge_configured(self) -> bool:
        return self._judge_configured

    def create_job(
        self,
        db: Session,
        run_id: int,
    ) -> EvaluationJob | None:
        return self._job_factory.create_job(db, run_id)

    def execute_job(self, job_id: int) -> None:
        with self._session_factory() as db:
            job = db.get(EvaluationJob, job_id)
            if job is None:
                raise LookupError("Evaluation job not found.")
            run = db.get(EvaluationRun, job.evaluation_run_id)
            if run is None:
                raise LookupError("Evaluation run not found.")
            selected_metric_names = set(
                run.metric_names or EVALUATION_METRIC_NAMES
            )
            orchestration = db.scalar(
                select(EvaluationOrchestration).where(
                    EvaluationOrchestration.evaluation_job_id == job_id
                )
            )
            if orchestration is not None:
                self.observed_stages.append(
                    (orchestration.status, orchestration.current_stage)
                )

            job.status = "running"
            job.started_at = datetime.now(timezone.utc)
            responses = list(
                db.scalars(
                    select(ResponseEvaluation)
                    .where(ResponseEvaluation.evaluation_job_id == job_id)
                    .order_by(ResponseEvaluation.id)
                ).all()
            )
            metric_failures = 0
            scores = 0
            for index, response in enumerate(responses):
                response.status = "running"
                should_fail = (
                    self._fail_all_metrics
                    or (self._fail_first_response and index == 0)
                )
                response_failures = 0
                response_scores = 0
                if "answer_relevancy" in selected_metric_names:
                    db.add(
                        MetricResult(
                            response_evaluation_id=response.id,
                            metric_name="answer_relevancy",
                            status="failed" if should_fail else "completed",
                            score=None if should_fail else 0.8,
                            error_code=(
                                "mock_evaluation_failure"
                                if should_fail
                                else None
                            ),
                            error_message=(
                                "Mock metric evaluation failed."
                                if should_fail
                                else None
                            ),
                            completed_at=datetime.now(timezone.utc),
                        )
                    )
                    if should_fail:
                        response_failures += 1
                    else:
                        response_scores += 1

                if "correctness" in selected_metric_names:
                    result = db.get(
                        ExecutionResult,
                        response.execution_result_id,
                    )
                    if result is None:
                        raise LookupError("Execution result not found.")
                    if result.expected_output_snapshot is None:
                        db.add(
                            MetricResult(
                                response_evaluation_id=response.id,
                                metric_name="correctness",
                                status="skipped",
                                reason="Expected output is unavailable.",
                                completed_at=datetime.now(timezone.utc),
                            )
                        )
                    else:
                        db.add(
                            MetricResult(
                                response_evaluation_id=response.id,
                                metric_name="correctness",
                                status="failed" if should_fail else "completed",
                                score=None if should_fail else 0.7,
                                error_code=(
                                    "mock_evaluation_failure"
                                    if should_fail
                                    else None
                                ),
                                error_message=(
                                    "Mock metric evaluation failed."
                                    if should_fail
                                    else None
                                ),
                                completed_at=datetime.now(timezone.utc),
                            )
                        )
                        if should_fail:
                            response_failures += 1
                        else:
                            response_scores += 1

                metric_failures += response_failures
                scores += response_scores
                response.status = (
                    "completed_with_failures"
                    if response_failures
                    else "completed"
                )
                response.completed_at = datetime.now(timezone.utc)

            job.processed_responses = len(responses)
            job.failed_responses = metric_failures
            job.status = (
                "completed"
                if metric_failures == 0
                else "completed_with_failures"
                if scores > 0
                else "failed"
            )
            job.completed_at = datetime.now(timezone.utc)
            db.commit()


class EvaluationOrchestrationApiTests(TestCase):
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

        self.model_runner = MockModelRunner(self.session_factory)
        self.evaluation_engine = MockEvaluationEngine(self.session_factory)
        self.orchestrator = EvaluationOrchestrator(
            session_factory=self.session_factory,
            model_runner=self.model_runner,
            evaluation_engine=self.evaluation_engine,
        )
        app.dependency_overrides[get_db] = override_get_db
        app.dependency_overrides[get_orchestration_service] = (
            lambda: self.orchestrator
        )
        self.client = TestClient(app)
        self.project_id, self.dataset_id, self.model_config_ids = (
            self._create_project_fixture()
        )

    def tearDown(self) -> None:
        app.dependency_overrides.pop(get_db, None)
        app.dependency_overrides.pop(get_orchestration_service, None)
        self.engine.dispose()

    def _create_project_fixture(
        self,
        include_cases: bool = True,
    ) -> tuple[int, int, list[int]]:
        with self.session_factory() as db:
            project = Project(name="Orchestration project")
            db.add(project)
            db.flush()
            dataset = Dataset(
                project_id=project.id,
                name="Orchestration dataset",
                original_filename="orchestration.csv",
                test_case_count=2 if include_cases else 0,
            )
            db.add(dataset)
            db.flush()
            if include_cases:
                db.add_all(
                    [
                        DatasetTestCase(
                            dataset_id=dataset.id,
                            input=f"Question {index}",
                            expected_output=(
                                None if index == 2 else f"Expected {index}"
                            ),
                        )
                        for index in range(1, 3)
                    ]
                )
            model_configs = [
                ModelConfig(
                    project_id=project.id,
                    name=f"Model {index}",
                    provider="mock",
                    model_identifier=f"mock/model-{index}",
                    parameters={},
                )
                for index in range(1, 3)
            ]
            db.add_all(model_configs)
            db.commit()
            return project.id, dataset.id, [config.id for config in model_configs]

    def _start_workflow(self) -> dict:
        response = self.client.post(
            f"/projects/{self.project_id}/evaluation-orchestrations",
            json={
                "dataset_id": self.dataset_id,
                "model_config_ids": self.model_config_ids,
                "metric_names": ["answer_relevancy"],
            },
        )
        self.assertEqual(response.status_code, 202, response.text)
        return response.json()

    def test_end_to_end_workflow_and_results(self) -> None:
        accepted = self._start_workflow()
        self.assertEqual(accepted["status"], "pending")
        self.assertEqual(accepted["current_stage"], "pending")
        self.assertEqual(
            self.model_runner.observed_stages,
            [("running", "execution")],
        )
        self.assertEqual(
            self.evaluation_engine.observed_stages,
            [("evaluation_running", "evaluation")],
        )

        response = self.client.get(
            f"/evaluation-orchestrations/{accepted['id']}"
        )
        self.assertEqual(response.status_code, 200)
        workflow = response.json()
        self.assertEqual(workflow["status"], "completed")
        self.assertEqual(workflow["current_stage"], "completed")
        self.assertEqual(workflow["progress"]["total_models"], 2)
        self.assertEqual(workflow["progress"]["completed_models"], 2)
        self.assertEqual(workflow["progress"]["failed_models"], 0)
        self.assertEqual(workflow["progress"]["completed_execution_cases"], 4)
        self.assertEqual(workflow["progress"]["execution_progress_percent"], 100)
        self.assertEqual(
            workflow["progress"]["completed_evaluation_responses"],
            4,
        )
        self.assertEqual(workflow["progress"]["evaluation_progress_percent"], 100)
        self.assertEqual(workflow["progress"]["overall_progress_percent"], 100)

        results = self.client.get(
            f"/evaluation-orchestrations/{accepted['id']}/results"
        )
        self.assertEqual(results.status_code, 200, results.text)
        result_body = results.json()
        self.assertEqual(result_body["evaluation_run"]["total_models"], 2)
        self.assertEqual(result_body["evaluation_job"]["status"], "completed")
        self.assertEqual(
            result_body["comparison"]["comparison_status"],
            "ready",
        )
        self.assertEqual(
            len(result_body["comparison"]["models"]),
            2,
        )

    def test_execution_and_evaluation_failures_are_reported_as_partial(self) -> None:
        self.model_runner = MockModelRunner(
            self.session_factory,
            failed_model_config_ids={self.model_config_ids[1]},
        )
        self.evaluation_engine = MockEvaluationEngine(
            self.session_factory,
            fail_first_response=True,
        )
        self.orchestrator = EvaluationOrchestrator(
            session_factory=self.session_factory,
            model_runner=self.model_runner,
            evaluation_engine=self.evaluation_engine,
        )

        accepted = self._start_workflow()
        workflow = self.client.get(
            f"/evaluation-orchestrations/{accepted['id']}"
        ).json()
        self.assertEqual(workflow["status"], "partially_completed")
        self.assertEqual(workflow["progress"]["completed_models"], 1)
        self.assertEqual(workflow["progress"]["failed_models"], 1)
        self.assertEqual(workflow["progress"]["failed_execution_cases"], 2)
        self.assertEqual(
            workflow["progress"]["failed_evaluation_responses"],
            1,
        )
        self.assertGreater(workflow["progress"]["failed_metrics"], 0)

        result = self.client.get(
            f"/evaluation-orchestrations/{accepted['id']}/results"
        )
        self.assertEqual(result.status_code, 200)
        self.assertEqual(
            result.json()["evaluation_job"]["status"],
            "completed_with_failures",
        )
        self.assertEqual(
            result.json()["comparison"]["comparison_status"],
            "partial",
        )

    def test_no_successful_generations_fails_without_evaluation(self) -> None:
        self.model_runner = MockModelRunner(
            self.session_factory,
            failed_model_config_ids=set(self.model_config_ids),
        )
        self.orchestrator = EvaluationOrchestrator(
            session_factory=self.session_factory,
            model_runner=self.model_runner,
            evaluation_engine=self.evaluation_engine,
        )

        accepted = self._start_workflow()
        workflow = self.client.get(
            f"/evaluation-orchestrations/{accepted['id']}"
        ).json()
        self.assertEqual(workflow["status"], "failed")
        self.assertEqual(workflow["current_stage"], "failed")
        self.assertEqual(workflow["error_code"], "no_successful_responses")
        self.assertIsNone(workflow["evaluation_job_id"])

        result = self.client.get(
            f"/evaluation-orchestrations/{accepted['id']}/results"
        )
        self.assertEqual(result.status_code, 200)
        self.assertIsNone(result.json()["evaluation_job"])
        self.assertIsNone(result.json()["comparison"])

    def test_selected_metric_failures_still_preserve_generation(self) -> None:
        self.evaluation_engine = MockEvaluationEngine(
            self.session_factory,
            fail_all_metrics=True,
        )
        self.orchestrator = EvaluationOrchestrator(
            session_factory=self.session_factory,
            model_runner=self.model_runner,
            evaluation_engine=self.evaluation_engine,
        )
        accepted = self._start_workflow()
        workflow = self.client.get(
            f"/evaluation-orchestrations/{accepted['id']}"
        ).json()
        self.assertEqual(workflow["status"], "partially_completed")
        self.assertEqual(workflow["progress"]["failed_metrics"], 4)
        self.assertEqual(workflow["progress"]["completed_execution_cases"], 4)
        results = self.client.get(
            f"/evaluation-orchestrations/{accepted['id']}/results"
        ).json()
        self.assertEqual(results["evaluation_job"]["status"], "failed")
        self.assertEqual(
            results["comparison"]["comparison_status"],
            "no_scores",
        )

    def test_invalid_requests_and_unfinished_results(self) -> None:
        self.assertEqual(
            self.client.post(
                "/projects/999999/evaluation-orchestrations",
                json={
                    "dataset_id": self.dataset_id,
                    "model_config_ids": self.model_config_ids,
                },
            ).status_code,
            404,
        )
        self.assertEqual(
            self.client.post(
                f"/projects/{self.project_id}/evaluation-orchestrations",
                json={
                    "dataset_id": 999999,
                    "model_config_ids": self.model_config_ids,
                },
            ).status_code,
            404,
        )
        self.assertEqual(
            self.client.post(
                f"/projects/{self.project_id}/evaluation-orchestrations",
                json={
                    "dataset_id": self.dataset_id,
                    "model_config_ids": [999999],
                },
            ).status_code,
            422,
        )
        for metric_names, message in (
            ([], "Select at least one evaluation metric"),
            (["unsupported"], "Unsupported metric name"),
            (["answer_relevancy", "answer_relevancy"], "Duplicate metric names"),
        ):
            with self.subTest(metric_names=metric_names):
                invalid_selection = self.client.post(
                    f"/projects/{self.project_id}/evaluation-orchestrations",
                    json={
                        "dataset_id": self.dataset_id,
                        "model_config_ids": self.model_config_ids,
                        "metric_names": metric_names,
                    },
                )
                self.assertEqual(invalid_selection.status_code, 422)
                self.assertIn(message, invalid_selection.text)

        missing_fields = self.client.post(
            f"/projects/{self.project_id}/evaluation-orchestrations",
            json={
                "dataset_id": self.dataset_id,
                "model_config_ids": self.model_config_ids,
                "metric_names": ["correctness"],
            },
        )
        self.assertEqual(missing_fields.status_code, 422)
        self.assertIn("Correctness cannot be evaluated", missing_fields.text)
        self.assertIn("expected_output", missing_fields.text)
        for metric_names, required_fields in (
            (["faithfulness"], ["context"]),
            (
                ["contextual_recall"],
                ["context", "expected_output"],
            ),
            (["hallucination_detection"], ["context"]),
        ):
            with self.subTest(metric_names=metric_names):
                invalid_dataset = self.client.post(
                    f"/projects/{self.project_id}/evaluation-orchestrations",
                    json={
                        "dataset_id": self.dataset_id,
                        "model_config_ids": self.model_config_ids,
                        "metric_names": metric_names,
                    },
                )
                self.assertEqual(invalid_dataset.status_code, 422)
                for field_name in required_fields:
                    self.assertIn(field_name, invalid_dataset.text)
        self.assertEqual(
            self.client.post(
                f"/projects/{self.project_id}/evaluation-orchestrations",
                json={
                    "dataset_id": self.dataset_id,
                    "model_config_ids": [self.model_config_ids[0]] * 2,
                },
            ).status_code,
            422,
        )
        _, _, foreign_model_config_ids = self._create_project_fixture()
        self.assertEqual(
            self.client.post(
                f"/projects/{self.project_id}/evaluation-orchestrations",
                json={
                    "dataset_id": self.dataset_id,
                    "model_config_ids": [foreign_model_config_ids[0]],
                },
            ).status_code,
            422,
        )
        empty_project_id, empty_dataset_id, empty_model_config_ids = (
            self._create_project_fixture(include_cases=False)
        )
        self.assertEqual(
            self.client.post(
                f"/projects/{empty_project_id}/evaluation-orchestrations",
                json={
                    "dataset_id": empty_dataset_id,
                    "model_config_ids": empty_model_config_ids,
                },
            ).status_code,
            422,
        )

        pending = self._create_pending_workflow()
        self.assertEqual(
            self.client.get(
                f"/evaluation-orchestrations/{pending}"
            ).json()["progress"]["overall_progress_percent"],
            0,
        )
        self.assertEqual(
            self.client.get(
                f"/evaluation-orchestrations/{pending}/results"
            ).status_code,
            409,
        )

        self.evaluation_engine = MockEvaluationEngine(
            self.session_factory,
            judge_configured=False,
        )
        self.orchestrator = EvaluationOrchestrator(
            session_factory=self.session_factory,
            model_runner=self.model_runner,
            evaluation_engine=self.evaluation_engine,
        )
        self.assertEqual(
            self.client.post(
                f"/projects/{self.project_id}/evaluation-orchestrations",
                json={
                    "dataset_id": self.dataset_id,
                    "model_config_ids": self.model_config_ids,
                },
            ).status_code,
            503,
        )

    def test_persisted_records_drive_in_progress_metrics(self) -> None:
        orchestration_id = self._create_in_progress_workflow()
        response = self.client.get(
            f"/evaluation-orchestrations/{orchestration_id}"
        )
        self.assertEqual(response.status_code, 200)
        progress = response.json()["progress"]
        self.assertEqual(progress["completed_models"], 1)
        self.assertEqual(progress["failed_models"], 0)
        self.assertEqual(progress["total_execution_cases"], 4)
        self.assertEqual(progress["completed_execution_cases"], 3)
        self.assertEqual(progress["failed_execution_cases"], 1)
        self.assertEqual(progress["execution_progress_percent"], 75)
        self.assertEqual(progress["total_evaluation_responses"], 2)
        self.assertEqual(progress["completed_evaluation_responses"], 1)
        self.assertEqual(progress["evaluation_progress_percent"], 50)
        self.assertEqual(progress["overall_progress_percent"], 62.5)

    def test_unexpected_stage_error_is_persisted(self) -> None:
        class RaisingRunner:
            def execute_run(self, run_id: int) -> None:
                raise RuntimeError(
                    f"Run {run_id}: internal provider details must not leak."
                )

        self.orchestrator = EvaluationOrchestrator(
            session_factory=self.session_factory,
            model_runner=RaisingRunner(),
            evaluation_engine=self.evaluation_engine,
        )
        accepted = self._start_workflow()
        workflow = self.client.get(
            f"/evaluation-orchestrations/{accepted['id']}"
        ).json()
        self.assertEqual(workflow["status"], "failed")
        self.assertEqual(workflow["error_code"], "orchestration_failed")
        self.assertNotIn("provider details", workflow["error_message"])

    def _create_pending_workflow(self) -> int:
        with self.session_factory() as db:
            project = db.get(Project, self.project_id)
            dataset = db.get(Dataset, self.dataset_id)
            if project is None or dataset is None:
                raise AssertionError("The test project or dataset is missing.")
            test_cases = list(
                db.scalars(
                    select(DatasetTestCase)
                    .where(DatasetTestCase.dataset_id == self.dataset_id)
                    .order_by(DatasetTestCase.id)
                ).all()
            )
            model_config = db.get(ModelConfig, self.model_config_ids[0])
            if model_config is None:
                raise AssertionError("The test model configuration is missing.")
            execution = ModelExecution(
                model_config_id=model_config.id,
                model_config_id_snapshot=model_config.id,
                model_name_snapshot=model_config.name,
                provider_snapshot=model_config.provider,
                model_identifier_snapshot=model_config.model_identifier,
                parameters_snapshot={},
                total_test_cases=len(test_cases),
                results=[
                    ExecutionResult(
                        test_case_id=case.id,
                        input_snapshot=case.input,
                        expected_output_snapshot=case.expected_output,
                    )
                    for case in test_cases
                ],
            )
            run = EvaluationRun(
                project_id=project.id,
                dataset_id=dataset.id,
                total_test_cases=2,
                total_models=1,
                total_executions=2,
                model_executions=[execution],
            )
            db.add(run)
            db.flush()
            orchestration = EvaluationOrchestration(
                evaluation_run_id=run.id,
            )
            db.add(orchestration)
            db.commit()
            return orchestration.id

    def _create_in_progress_workflow(self) -> int:
        with self.session_factory() as db:
            test_cases = list(
                db.scalars(
                    select(DatasetTestCase)
                    .where(DatasetTestCase.dataset_id == self.dataset_id)
                    .order_by(DatasetTestCase.id)
                ).all()
            )
            model_configs = list(
                db.scalars(
                    select(ModelConfig)
                    .where(ModelConfig.id.in_(self.model_config_ids))
                    .order_by(ModelConfig.id)
                ).all()
            )
            model_executions = []
            for index, config in enumerate(model_configs):
                results = []
                for case_index, case in enumerate(test_cases):
                    result_status = (
                        "succeeded"
                        if index == 0
                        else "failed"
                        if case_index == 0
                        else "pending"
                    )
                    results.append(
                        ExecutionResult(
                            test_case_id=case.id,
                            input_snapshot=case.input,
                            expected_output_snapshot=case.expected_output,
                            actual_output=(
                                "Generated answer"
                                if result_status == "succeeded"
                                else None
                            ),
                            status=result_status,
                        )
                    )
                model_executions.append(
                    ModelExecution(
                        model_config_id=config.id,
                        model_config_id_snapshot=config.id,
                        model_name_snapshot=config.name,
                        provider_snapshot=config.provider,
                        model_identifier_snapshot=config.model_identifier,
                        parameters_snapshot={},
                        status="completed" if index == 0 else "running",
                        total_test_cases=2,
                        completed_executions=(
                            2 if index == 0 else 1
                        ),
                        failed_executions=0 if index == 0 else 1,
                        results=results,
                    )
                )
            run = EvaluationRun(
                project_id=self.project_id,
                dataset_id=self.dataset_id,
                status="running",
                total_test_cases=2,
                total_models=2,
                total_executions=4,
                completed_executions=3,
                failed_executions=1,
                model_executions=model_executions,
            )
            db.add(run)
            db.flush()
            orchestration = EvaluationOrchestration(
                evaluation_run_id=run.id,
                status="evaluation_running",
                current_stage="evaluation",
            )
            db.add(orchestration)
            db.flush()
            evaluation_engine = EvaluationEngine(
                session_factory=self.session_factory,
                judge_model="mock/judge",
            )
            job = evaluation_engine.create_job(db, run.id)
            if job is None:
                raise AssertionError("The test run should have successful results.")
            orchestration.evaluation_job_id = job.id
            responses = list(
                db.scalars(
                    select(ResponseEvaluation)
                    .where(ResponseEvaluation.evaluation_job_id == job.id)
                    .order_by(ResponseEvaluation.id)
                ).all()
            )
            responses[0].status = "completed"
            responses[1].status = "pending"
            db.add(
                MetricResult(
                    response_evaluation_id=responses[0].id,
                    metric_name="answer_relevancy",
                    status="completed",
                    score=0.8,
                )
            )
            db.add(
                MetricResult(
                    response_evaluation_id=responses[1].id,
                    metric_name="answer_relevancy",
                    status="pending",
                )
            )
            job.status = "running"
            job.processed_responses = 1
            db.commit()
            return orchestration.id
