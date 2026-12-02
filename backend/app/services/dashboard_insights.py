from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal

from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from app.models import (
    Dataset,
    EvaluationJob,
    EvaluationOrchestration,
    EvaluationRun,
    MetricResult,
    ModelConfig,
    ModelExecution,
    Project,
    ResponseEvaluation,
)
from app.schemas.dashboard import (
    DashboardActivity,
    DashboardActivityTrend,
    DashboardInsightsResponse,
    DashboardLatestComparison,
    DashboardMetricOverview,
    DashboardMetricTrend,
    DashboardOverview,
    DashboardRecentEvaluation,
)
from app.services.evaluation_engine import EVALUATION_METRIC_NAMES
from app.services.model_comparison import ModelComparisonService

TERMINAL_EVALUATION_STATUSES = {
    "completed",
    "completed_with_failures",
    "failed",
}
TREND_WINDOW_DAYS = 30
RECENT_EVALUATION_LIMIT = 8
ACTIVITY_SOURCE_LIMIT = 25
RECENT_ACTIVITY_LIMIT = 8


class DashboardInsightsService:
    def __init__(
        self,
        comparison_service: ModelComparisonService | None = None,
    ) -> None:
        self._comparison_service = (
            comparison_service or ModelComparisonService()
        )

    def get_insights(self, db: Session) -> DashboardInsightsResponse:
        overview = self._get_overview(db)
        metrics = self._get_metric_overview(db)
        since = datetime.now(timezone.utc).date() - timedelta(
            days=TREND_WINDOW_DAYS - 1
        )
        evaluation_activity = self._get_evaluation_activity(db, since)
        metric_trends = self._get_metric_trends(db, since)
        recent_evaluations = self._get_recent_evaluations(db)
        latest_comparison = self._get_latest_comparison(db)
        recent_activity = self._get_recent_activity(db)
        return DashboardInsightsResponse(
            generated_at=datetime.now(timezone.utc),
            trend_window_days=TREND_WINDOW_DAYS,
            overview=overview,
            metrics=metrics,
            evaluation_activity=evaluation_activity,
            metric_trends=metric_trends,
            recent_evaluations=recent_evaluations,
            latest_comparison=latest_comparison,
            recent_activity=recent_activity,
        )

    @staticmethod
    def _get_overview(db: Session) -> DashboardOverview:
        run_counts = {
            run_status: count
            for run_status, count in db.execute(
                select(EvaluationRun.status, func.count(EvaluationRun.id))
                .group_by(EvaluationRun.status)
            ).all()
        }
        return DashboardOverview(
            total_projects=db.scalar(select(func.count()).select_from(Project))
            or 0,
            total_datasets=db.scalar(select(func.count()).select_from(Dataset))
            or 0,
            total_configured_models=db.scalar(
                select(func.count()).select_from(ModelConfig)
            )
            or 0,
            total_evaluation_runs=sum(run_counts.values()),
            completed_evaluations=run_counts.get("completed", 0),
            partially_completed_evaluations=run_counts.get(
                "completed_with_failures", 0
            ),
            running_evaluations=run_counts.get("running", 0),
            pending_evaluations=run_counts.get("pending", 0),
            failed_evaluations=run_counts.get("failed", 0),
        )

    @staticmethod
    def _get_metric_overview(
        db: Session,
    ) -> list[DashboardMetricOverview]:
        grouped_results = db.execute(
            select(
                MetricResult.metric_name,
                MetricResult.status,
                MetricResult.score,
                func.count(MetricResult.id),
            )
            .group_by(
                MetricResult.metric_name,
                MetricResult.status,
                MetricResult.score,
            )
        ).all()
        totals: dict[str, dict[str, int | Decimal]] = {
            name: {
                "score_sum": Decimal(0),
                "scored": 0,
                "skipped": 0,
                "failed": 0,
                "pending": 0,
                "missing": 0,
            }
            for name in EVALUATION_METRIC_NAMES
        }
        for metric_name, result_status, score, count in grouped_results:
            if metric_name not in totals:
                continue
            metric_totals = totals[metric_name]
            if result_status == "completed":
                if score is None:
                    metric_totals["missing"] += count
                else:
                    metric_totals["score_sum"] += Decimal(str(score)) * count
                    metric_totals["scored"] += count
            elif result_status == "skipped":
                metric_totals["skipped"] += count
            elif result_status == "failed":
                metric_totals["failed"] += count
            elif result_status == "pending":
                metric_totals["pending"] += count

        result = []
        for metric_name in EVALUATION_METRIC_NAMES:
            values = totals[metric_name]
            scored = int(values["scored"])
            average = (
                float(Decimal(values["score_sum"]) / Decimal(scored))
                if scored
                else None
            )
            result.append(
                DashboardMetricOverview(
                    metric_name=metric_name,
                    average_score=average,
                    scored_results=scored,
                    skipped_results=int(values["skipped"]),
                    failed_results=int(values["failed"]),
                    pending_results=int(values["pending"]),
                    missing_score_results=int(values["missing"]),
                )
            )
        return result

    @staticmethod
    def _get_evaluation_activity(
        db: Session,
        since: date,
    ) -> list[DashboardActivityTrend]:
        rows = db.execute(
            select(
                func.date(EvaluationRun.created_at),
                EvaluationRun.status,
                func.count(EvaluationRun.id),
            )
            .where(func.date(EvaluationRun.created_at) >= since.isoformat())
            .group_by(func.date(EvaluationRun.created_at), EvaluationRun.status)
            .order_by(func.date(EvaluationRun.created_at))
        ).all()
        by_date: dict[str, dict[str, int]] = defaultdict(
            lambda: defaultdict(int)
        )
        for run_date, run_status, count in rows:
            by_date[run_date][run_status] += count
        return [
            DashboardActivityTrend(
                date=date.fromisoformat(run_date),
                total_runs=sum(status_counts.values()),
                completed_runs=status_counts.get("completed", 0),
                partially_completed_runs=status_counts.get(
                    "completed_with_failures", 0
                ),
                running_runs=status_counts.get("running", 0),
                pending_runs=status_counts.get("pending", 0),
                failed_runs=status_counts.get("failed", 0),
            )
            for run_date, status_counts in sorted(by_date.items())
        ]

    @staticmethod
    def _get_metric_trends(
        db: Session,
        since: date,
    ) -> list[DashboardMetricTrend]:
        rows = db.execute(
            select(
                func.date(MetricResult.completed_at),
                MetricResult.metric_name,
                func.avg(MetricResult.score),
                func.count(MetricResult.id),
            )
            .where(
                MetricResult.status == "completed",
                MetricResult.score.is_not(None),
                MetricResult.completed_at.is_not(None),
                func.date(MetricResult.completed_at) >= since.isoformat(),
            )
            .group_by(
                func.date(MetricResult.completed_at),
                MetricResult.metric_name,
            )
            .order_by(func.date(MetricResult.completed_at))
        ).all()
        return [
            DashboardMetricTrend(
                date=date.fromisoformat(metric_date),
                metric_name=metric_name,
                average_score=float(average),
                scored_results=count,
            )
            for metric_date, metric_name, average, count in rows
            if metric_name in EVALUATION_METRIC_NAMES and average is not None
        ]

    @staticmethod
    def _get_recent_evaluations(
        db: Session,
    ) -> list[DashboardRecentEvaluation]:
        run_rows = db.execute(
            select(EvaluationRun, Project.name, Dataset.name)
            .join(Project, EvaluationRun.project_id == Project.id)
            .join(Dataset, EvaluationRun.dataset_id == Dataset.id)
            .options(selectinload(EvaluationRun.model_executions))
            .order_by(EvaluationRun.created_at.desc(), EvaluationRun.id.desc())
            .limit(RECENT_EVALUATION_LIMIT)
        ).all()
        if not run_rows:
            return []

        run_ids = [run.id for run, _, _ in run_rows]
        jobs = db.scalars(
            select(EvaluationJob)
            .where(EvaluationJob.evaluation_run_id.in_(run_ids))
            .order_by(EvaluationJob.id.desc())
        ).all()
        latest_job_by_run: dict[int, EvaluationJob] = {}
        for job in jobs:
            latest_job_by_run.setdefault(job.evaluation_run_id, job)

        orchestrations = db.scalars(
            select(EvaluationOrchestration)
            .where(EvaluationOrchestration.evaluation_run_id.in_(run_ids))
        ).all()
        orchestration_by_run = {
            orchestration.evaluation_run_id: orchestration
            for orchestration in orchestrations
        }

        jobs_by_id = {job.id: job for job in jobs}
        recent_evaluations = []
        for run, project_name, dataset_name in run_rows:
            orchestration = orchestration_by_run.get(run.id)
            job = (
                jobs_by_id.get(orchestration.evaluation_job_id)
                if orchestration is not None
                and orchestration.evaluation_job_id is not None
                else None
            )
            job = job or latest_job_by_run.get(run.id)
            recent_evaluations.append(
                DashboardRecentEvaluation(
                    run_id=run.id,
                    project_id=run.project_id,
                    project_name=project_name,
                    dataset_id=run.dataset_id,
                    dataset_name=dataset_name,
                    model_names=[
                        execution.model_name_snapshot
                        for execution in run.model_executions
                    ],
                    run_status=run.status,
                    evaluation_id=job.id if job is not None else None,
                    evaluation_status=job.status if job is not None else None,
                    orchestration_id=(
                        orchestration.id
                        if orchestration is not None
                        else None
                    ),
                    created_at=run.created_at,
                    completed_at=run.completed_at,
                )
            )
        return recent_evaluations

    def _get_latest_comparison(
        self,
        db: Session,
    ) -> DashboardLatestComparison | None:
        row = db.execute(
            select(
                EvaluationJob,
                Project.name,
                Dataset.name,
                EvaluationRun.total_test_cases,
            )
            .join(
                EvaluationRun,
                EvaluationJob.evaluation_run_id == EvaluationRun.id,
            )
            .join(Project, EvaluationRun.project_id == Project.id)
            .join(Dataset, EvaluationRun.dataset_id == Dataset.id)
            .where(EvaluationJob.status.in_(TERMINAL_EVALUATION_STATUSES))
            .order_by(EvaluationJob.created_at.desc(), EvaluationJob.id.desc())
            .limit(1)
        ).first()
        if row is None:
            return None

        evaluation, project_name, dataset_name, total_test_cases = row
        comparison = self._comparison_service.compare_models(db, evaluation)
        return DashboardLatestComparison(
            evaluation_id=evaluation.id,
            project_name=project_name,
            dataset_name=dataset_name,
            completed_at=evaluation.completed_at or evaluation.created_at,
            total_test_cases=total_test_cases,
            comparison=comparison,
        )

    def _get_recent_activity(self, db: Session) -> list[DashboardActivity]:
        activities: list[DashboardActivity] = []

        project_rows = db.execute(
            select(Project.id, Project.name, Project.created_at)
            .order_by(Project.created_at.desc(), Project.id.desc())
            .limit(ACTIVITY_SOURCE_LIMIT)
        ).all()
        activities.extend(
            DashboardActivity(
                activity_type="project_created",
                title="Project created",
                description=name,
                timestamp=created_at,
                project_id=project_id,
            )
            for project_id, name, created_at in project_rows
        )

        dataset_rows = db.execute(
            select(
                Dataset.id,
                Dataset.project_id,
                Dataset.name,
                Dataset.test_case_count,
                Dataset.uploaded_at,
                Project.name,
            )
            .join(Project, Dataset.project_id == Project.id)
            .order_by(Dataset.uploaded_at.desc(), Dataset.id.desc())
            .limit(ACTIVITY_SOURCE_LIMIT)
        ).all()
        activities.extend(
            DashboardActivity(
                activity_type="dataset_uploaded",
                title="Dataset uploaded",
                description=(
                    f"{project_name} · {name} · {test_case_count} test cases"
                ),
                timestamp=uploaded_at,
                project_id=project_id,
            )
            for (
                _dataset_id,
                project_id,
                name,
                test_case_count,
                uploaded_at,
                project_name,
            ) in dataset_rows
        )

        model_rows = db.execute(
            select(
                ModelConfig.project_id,
                ModelConfig.name,
                ModelConfig.created_at,
                Project.name,
            )
            .join(Project, ModelConfig.project_id == Project.id)
            .order_by(ModelConfig.created_at.desc(), ModelConfig.id.desc())
            .limit(ACTIVITY_SOURCE_LIMIT)
        ).all()
        activities.extend(
            DashboardActivity(
                activity_type="model_configured",
                title="Model configured",
                description=f"{project_name} · {model_name}",
                timestamp=created_at,
                project_id=project_id,
            )
            for project_id, model_name, created_at, project_name in model_rows
        )

        run_rows = db.execute(
            select(
                EvaluationRun,
                Project.name,
                Dataset.name,
                func.count(ModelExecution.id),
            )
            .join(Project, EvaluationRun.project_id == Project.id)
            .join(Dataset, EvaluationRun.dataset_id == Dataset.id)
            .outerjoin(
                ModelExecution,
                ModelExecution.evaluation_run_id == EvaluationRun.id,
            )
            .group_by(EvaluationRun.id, Project.name, Dataset.name)
            .order_by(EvaluationRun.created_at.desc(), EvaluationRun.id.desc())
            .limit(ACTIVITY_SOURCE_LIMIT)
        ).all()
        run_ids = [run.id for run, _, _, _ in run_rows]
        orchestrations = (
            db.scalars(
                select(EvaluationOrchestration).where(
                    EvaluationOrchestration.evaluation_run_id.in_(run_ids)
                )
            ).all()
            if run_ids
            else []
        )
        orchestration_by_run = {
            orchestration.evaluation_run_id: orchestration.id
            for orchestration in orchestrations
        }
        for run, project_name, dataset_name, model_count in run_rows:
            activity_type, title, timestamp = self._run_activity(run)
            activities.append(
                DashboardActivity(
                    activity_type=activity_type,
                    title=title,
                    description=(
                        f"{project_name} · {dataset_name} · "
                        f"{model_count} model{'s' if model_count != 1 else ''}"
                    ),
                    timestamp=timestamp,
                    project_id=run.project_id,
                    run_id=run.id,
                    orchestration_id=orchestration_by_run.get(run.id),
                )
            )

        activities.sort(key=lambda activity: activity.timestamp, reverse=True)
        return activities[:RECENT_ACTIVITY_LIMIT]

    @staticmethod
    def _run_activity(
        run: EvaluationRun,
    ) -> tuple[str, str, datetime]:
        if run.status == "pending":
            return "evaluation_queued", "Evaluation queued", run.created_at
        if run.status == "running":
            return (
                "evaluation_started",
                "Evaluation started",
                run.started_at or run.created_at,
            )
        if run.status == "completed":
            return (
                "evaluation_completed",
                "Evaluation completed",
                run.completed_at or run.created_at,
            )
        if run.status == "completed_with_failures":
            return (
                "evaluation_partially_completed",
                "Evaluation partially completed",
                run.completed_at or run.created_at,
            )
        return (
            "evaluation_failed",
            "Evaluation failed",
            run.completed_at or run.created_at,
        )
