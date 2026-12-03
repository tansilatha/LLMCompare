from collections import Counter, defaultdict
from decimal import Decimal

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.evaluation_metrics import metric_names_for_run
from app.models import (
    EvaluationJob,
    EvaluationRun,
    ExecutionResult,
    MetricResult,
    ModelExecution,
    ModelMetricAggregate,
    ResponseEvaluation,
)
from app.schemas.model_comparison import (
    ComparisonTotals,
    MetricComparisonStats,
    MetricScoreStatus,
    MetricWinner,
    ModelComparison,
    ModelComparisonResponse,
    ResponseEvaluationCounts,
    TestCaseComparison,
    TestCaseMetricResult,
    TestCaseModelResult,
    TestCaseComparisonPage,
    TerminalEvaluationStatus,
)
from app.schemas.model_metric_aggregate import (
    EvaluationCostTotal,
    ModelMetricAggregateResponse,
)
from app.services.evaluation_engine import (
    WINNER_METRIC_NAMES,
)


def _terminal_evaluation_status(status: str) -> TerminalEvaluationStatus:
    if status == "completed":
        return "completed"
    if status == "completed_with_failures":
        return "completed_with_failures"
    if status == "failed":
        return "failed"
    raise ValueError(f"Evaluation status is not terminal: {status}")


def _metric_score_status(status: str) -> MetricScoreStatus:
    if status == "completed":
        return "completed"
    if status == "skipped":
        return "skipped"
    if status == "not_applicable":
        return "not_applicable"
    if status == "missing_data":
        return "missing_data"
    if status == "failed":
        return "failed"
    if status == "pending":
        return "pending"
    if status == "not_evaluated":
        return "not_evaluated"
    raise ValueError(f"Unsupported metric result status: {status}")


class ModelComparisonService:
    def compare_models(
        self,
        db: Session,
        evaluation: EvaluationJob,
    ) -> ModelComparisonResponse:
        run = db.get(EvaluationRun, evaluation.evaluation_run_id)
        metric_names = metric_names_for_run(
            run.metric_names if run is not None else None
        )
        winner_metric_names = tuple(
            name for name in WINNER_METRIC_NAMES if name in metric_names
        )
        model_executions = list(
            db.scalars(
                select(ModelExecution)
                .where(
                    ModelExecution.evaluation_run_id
                    == evaluation.evaluation_run_id
                )
                .order_by(ModelExecution.id)
            ).all()
        )
        aggregates_by_model = {
            aggregate.model_execution_id: aggregate
            for aggregate in db.scalars(
                select(ModelMetricAggregate).where(
                    ModelMetricAggregate.model_execution_id.in_(
                        [execution.id for execution in model_executions]
                    )
                )
            ).all()
        } if model_executions else {}
        generation_counts: dict[int, Counter[str]] = defaultdict(Counter)
        generation_rows = db.execute(
            select(ExecutionResult.model_execution_id, ExecutionResult.status)
            .join(
                ModelExecution,
                ExecutionResult.model_execution_id == ModelExecution.id,
            )
            .where(
                ModelExecution.evaluation_run_id == evaluation.evaluation_run_id
            )
        ).all()
        for model_execution_id, result_status in generation_rows:
            generation_counts[model_execution_id][result_status] += 1

        response_ids_by_model: dict[int, set[int]] = defaultdict(set)
        response_status_counts: dict[int, Counter[str]] = defaultdict(Counter)
        response_rows = db.execute(
            select(
                ResponseEvaluation.id,
                ResponseEvaluation.status,
                ExecutionResult.model_execution_id,
            )
            .join(
                ExecutionResult,
                ResponseEvaluation.execution_result_id == ExecutionResult.id,
            )
            .join(
                ModelExecution,
                ExecutionResult.model_execution_id == ModelExecution.id,
            )
            .where(
                ResponseEvaluation.evaluation_job_id == evaluation.id,
                ModelExecution.evaluation_run_id == evaluation.evaluation_run_id,
            )
        ).all()
        response_model_by_id: dict[int, int] = {}
        for response_id, response_status, model_execution_id in response_rows:
            response_ids_by_model[model_execution_id].add(response_id)
            response_status_counts[model_execution_id][response_status] += 1
            response_model_by_id[response_id] = model_execution_id

        metric_rows = db.execute(
            select(
                MetricResult.response_evaluation_id,
                MetricResult.metric_name,
                MetricResult.status,
                MetricResult.score,
            )
            .join(
                ResponseEvaluation,
                MetricResult.response_evaluation_id == ResponseEvaluation.id,
            )
            .where(
                ResponseEvaluation.evaluation_job_id == evaluation.id,
                MetricResult.metric_name.in_(metric_names),
            )
        ).all()
        metric_records: dict[
            tuple[int, str], list[tuple[str, float | None, int]]
        ] = defaultdict(list)
        responses_with_scores: dict[int, set[int]] = defaultdict(set)
        for response_id, metric_name, metric_status, score in metric_rows:
            model_execution_id = response_model_by_id.get(response_id)
            if model_execution_id is None:
                continue
            metric_status = _metric_score_status(metric_status)
            metric_records[(model_execution_id, metric_name)].append(
                (metric_status, score, response_id)
            )
            if metric_status == "completed" and score is not None:
                responses_with_scores[model_execution_id].add(response_id)

        model_comparisons: list[ModelComparison] = []
        metric_means: dict[str, dict[int, Decimal]] = {
            metric_name: {} for metric_name in winner_metric_names
        }
        totals = {
            "planned_model_responses": 0,
            "successful_generations": 0,
            "failed_generations": 0,
            "pending_generations": 0,
            "responses_in_job": 0,
            "responses_with_scores": 0,
            "scored_metric_results": 0,
            "skipped_metric_results": 0,
            "not_applicable_metric_results": 0,
            "missing_data_metric_results": 0,
            "failed_metric_results": 0,
            "pending_or_missing_metric_results": 0,
        }

        for model_execution in model_executions:
            model_execution_id = model_execution.id
            generations = generation_counts[model_execution_id]
            successful = generations["succeeded"]
            failed = generations["failed"]
            pending_generations = max(
                model_execution.total_test_cases - successful - failed,
                0,
            )
            response_ids = response_ids_by_model[model_execution_id]
            response_statuses = response_status_counts[model_execution_id]
            response_counts = ResponseEvaluationCounts(
                total=len(response_ids),
                completed=response_statuses["completed"],
                partial=response_statuses["completed_with_failures"],
                failed=response_statuses["failed"],
                pending=(
                    response_statuses["pending"]
                    + response_statuses["running"]
                ),
            )

            model_metrics: dict[str, MetricComparisonStats] = {}
            for metric_name in metric_names:
                records = metric_records[(model_execution_id, metric_name)]
                scores = [
                    Decimal(str(score))
                    for metric_status, score, _ in records
                    if metric_status == "completed" and score is not None
                ]
                scored = len(scores)
                skipped = sum(
                    metric_status == "skipped"
                    for metric_status, _, _ in records
                )
                not_applicable = sum(
                    metric_status == "not_applicable"
                    for metric_status, _, _ in records
                )
                missing_data = sum(
                    metric_status == "missing_data"
                    for metric_status, _, _ in records
                )
                metric_failures = sum(
                    metric_status == "failed"
                    for metric_status, _, _ in records
                )
                pending_or_missing = max(
                    len(response_ids)
                    - scored
                    - skipped
                    - not_applicable
                    - missing_data
                    - metric_failures,
                    0,
                )
                average = (
                    sum(scores, Decimal(0)) / Decimal(scored)
                    if scored
                    else None
                )
                model_metrics[metric_name] = MetricComparisonStats(
                    average_score=float(average) if average is not None else None,
                    scored_responses=scored,
                    skipped_results=skipped,
                    not_applicable_results=not_applicable,
                    missing_data_results=missing_data,
                    failed_results=metric_failures,
                    pending_or_missing_results=pending_or_missing,
                )
                if average is not None and metric_name in metric_means:
                    metric_means[metric_name][model_execution_id] = average

                totals["scored_metric_results"] += scored
                totals["skipped_metric_results"] += skipped
                totals["not_applicable_metric_results"] += not_applicable
                totals["missing_data_metric_results"] += missing_data
                totals["failed_metric_results"] += metric_failures
                totals["pending_or_missing_metric_results"] += pending_or_missing

            model_aggregate = aggregates_by_model.get(model_execution_id)
            model_comparisons.append(
                ModelComparison(
                    model_execution_id=model_execution_id,
                    model_config_id_snapshot=(
                        model_execution.model_config_id_snapshot
                    ),
                    model_name=model_execution.model_name_snapshot,
                    model_identifier=model_execution.model_identifier_snapshot,
                    planned_test_cases=model_execution.total_test_cases,
                    successful_generations=successful,
                    failed_generations=failed,
                    pending_generations=pending_generations,
                    responses_in_job=len(response_ids),
                    responses_with_scores=len(
                        responses_with_scores[model_execution_id]
                    ),
                    response_evaluations=response_counts,
                    metrics=model_metrics,
                    aggregates=(
                        ModelMetricAggregateResponse.model_validate(model_aggregate)
                        if model_aggregate is not None
                        else None
                    ),
                )
            )

            totals["planned_model_responses"] += (
                model_execution.total_test_cases
            )
            totals["successful_generations"] += successful
            totals["failed_generations"] += failed
            totals["pending_generations"] += pending_generations
            totals["responses_in_job"] += len(response_ids)
            totals["responses_with_scores"] += len(
                responses_with_scores[model_execution_id]
            )

        best_by_metric = {
            metric_name: self._winner(metric_means[metric_name])
            for metric_name in winner_metric_names
        }
        currency_model_aggregates: dict[
            str, list[ModelMetricAggregate | None]
        ] = defaultdict(list)
        for model_execution in model_executions:
            currency_model_aggregates[
                model_execution.currency_snapshot
            ].append(aggregates_by_model.get(model_execution.id))
        evaluation_costs = []
        for currency, model_aggregates in sorted(
            currency_model_aggregates.items()
        ):
            costs = [
                aggregate.total_cost
                for aggregate in model_aggregates
                if aggregate is not None
                and aggregate.cost_status in {"available", "free"}
                and aggregate.total_cost is not None
            ]
            complete = len(costs) == len(model_aggregates)
            all_free = complete and all(
                aggregate is not None and aggregate.cost_status == "free"
                for aggregate in model_aggregates
            )
            all_not_applicable = bool(model_aggregates) and all(
                aggregate is not None
                and aggregate.cost_status == "not_applicable"
                for aggregate in model_aggregates
            )
            evaluation_costs.append(
                EvaluationCostTotal(
                    currency=currency,
                    status=(
                        "free"
                        if all_free
                        else "not_applicable"
                        if all_not_applicable
                        else "available"
                        if complete
                        else "missing_data"
                    ),
                    total_cost=(
                        sum(costs, Decimal(0))
                        if complete
                        else None
                    ),
                    model_count=len(model_aggregates),
                )
            )
        if totals["scored_metric_results"] == 0:
            comparison_status = "no_scores"
        elif any(
            totals[count_name] > 0
            for count_name in (
                "failed_generations",
                "pending_generations",
                "failed_metric_results",
                "pending_or_missing_metric_results",
            )
        ):
            comparison_status = "partial"
        else:
            comparison_status = "ready"

        return ModelComparisonResponse(
            evaluation_id=evaluation.id,
            evaluation_run_id=evaluation.evaluation_run_id,
            evaluation_status=_terminal_evaluation_status(evaluation.status),
            comparison_status=comparison_status,
            totals=ComparisonTotals(**totals),
            models=model_comparisons,
            evaluation_costs=evaluation_costs,
            best_by_metric=best_by_metric,
            overall_winner=None,
        )

    def compare_test_cases(
        self,
        db: Session,
        evaluation: EvaluationJob,
        limit: int,
        offset: int,
        test_case_id: int | None = None,
        metric_name: str | None = None,
    ) -> TestCaseComparisonPage:
        run = db.get(EvaluationRun, evaluation.evaluation_run_id)
        available_metric_names = metric_names_for_run(
            run.metric_names if run is not None else None
        )
        if metric_name is not None and metric_name not in available_metric_names:
            raise ValueError(
                f"Metric '{metric_name}' was not selected for this evaluation."
            )
        case_statement = (
            select(ExecutionResult.test_case_id)
            .join(
                ModelExecution,
                ExecutionResult.model_execution_id == ModelExecution.id,
            )
            .where(
                ModelExecution.evaluation_run_id == evaluation.evaluation_run_id
            )
            .distinct()
            .order_by(ExecutionResult.test_case_id)
        )
        if test_case_id is not None:
            case_statement = case_statement.where(
                ExecutionResult.test_case_id == test_case_id
            )

        total_test_cases = db.scalar(
            select(func.count()).select_from(case_statement.subquery())
        ) or 0
        case_ids = list(
            db.scalars(case_statement.limit(limit).offset(offset)).all()
        )
        model_executions = list(
            db.scalars(
                select(ModelExecution)
                .where(
                    ModelExecution.evaluation_run_id
                    == evaluation.evaluation_run_id
                )
                .order_by(ModelExecution.id)
            ).all()
        )

        execution_rows = []
        if case_ids:
            execution_rows = db.execute(
                select(ExecutionResult, ModelExecution)
                .join(
                    ModelExecution,
                    ExecutionResult.model_execution_id == ModelExecution.id,
                )
                .where(
                    ModelExecution.evaluation_run_id
                    == evaluation.evaluation_run_id,
                    ExecutionResult.test_case_id.in_(case_ids),
                )
                .order_by(
                    ExecutionResult.test_case_id,
                    ModelExecution.id,
                )
            ).all()

        result_by_case_and_model = {
            (result.test_case_id, model_execution.id): result
            for result, model_execution in execution_rows
        }
        execution_result_ids = [
            result.id for result, _ in execution_rows
        ]
        response_status_by_result: dict[int, str] = {}
        metric_by_result_and_name: dict[
            tuple[int, str], MetricResult
        ] = {}
        if execution_result_ids:
            response_rows = db.execute(
                select(
                    ResponseEvaluation.execution_result_id,
                    ResponseEvaluation.status,
                ).where(
                    ResponseEvaluation.evaluation_job_id == evaluation.id,
                    ResponseEvaluation.execution_result_id.in_(
                        execution_result_ids
                    ),
                )
            ).all()
            response_status_by_result = {
                result_id: response_status
                for result_id, response_status in response_rows
            }

            metric_names = (
                (metric_name,)
                if metric_name is not None
                else available_metric_names
            )
            metric_rows = db.execute(
                select(
                    MetricResult,
                    ResponseEvaluation.execution_result_id,
                )
                .join(
                    ResponseEvaluation,
                    MetricResult.response_evaluation_id
                    == ResponseEvaluation.id,
                )
                .where(
                    ResponseEvaluation.evaluation_job_id == evaluation.id,
                    ResponseEvaluation.execution_result_id.in_(
                        execution_result_ids
                    ),
                    MetricResult.metric_name.in_(metric_names),
                )
            ).all()
            for metric_result, result_id in metric_rows:
                metric_by_result_and_name[
                    (result_id, metric_result.metric_name)
                ] = metric_result

        selected_metric_names = (
            (metric_name,)
            if metric_name is not None
            else available_metric_names
        )
        items = []
        for case_id in case_ids:
            case_results = [
                result_by_case_and_model.get((case_id, model.id))
                for model in model_executions
            ]
            anchor = next((result for result in case_results if result), None)
            model_results = []
            scores_by_metric: dict[str, dict[int, Decimal]] = {
                name: {}
                for name in selected_metric_names
                if name in WINNER_METRIC_NAMES
            }
            for model_execution, result in zip(model_executions, case_results):
                result_metrics = []
                for name in selected_metric_names:
                    metric_result = (
                        metric_by_result_and_name.get((result.id, name))
                        if result is not None
                        else None
                    )
                    metric_status = (
                        _metric_score_status(metric_result.status)
                        if metric_result is not None
                        else "not_evaluated"
                    )
                    score = (
                        metric_result.score
                        if metric_result is not None
                        and metric_result.status == "completed"
                        else None
                    )
                    result_metrics.append(
                        TestCaseMetricResult(
                            metric_name=name,
                            status=metric_status,
                            score=score,
                            reason=(
                                metric_result.reason
                                if metric_result is not None
                                else None
                            ),
                            error_code=(
                                metric_result.error_code
                                if metric_result is not None
                                else None
                            ),
                            error_message=(
                                metric_result.error_message
                                if metric_result is not None
                                else None
                            ),
                        )
                    )
                    if (
                        name in WINNER_METRIC_NAMES
                        and metric_result is not None
                        and metric_result.status == "completed"
                        and score is not None
                    ):
                        scores_by_metric[name][model_execution.id] = Decimal(
                            str(score)
                        )

                model_results.append(
                    TestCaseModelResult(
                        model_execution_id=model_execution.id,
                        model_config_id_snapshot=(
                            model_execution.model_config_id_snapshot
                        ),
                        model_name=model_execution.model_name_snapshot,
                        model_identifier=(
                            model_execution.model_identifier_snapshot
                        ),
                        execution_result_id=(
                            result.id if result is not None else None
                        ),
                        execution_status=(
                            result.status if result is not None else "missing"
                        ),
                        actual_output=(
                            result.actual_output if result is not None else None
                        ),
                        error_code=(
                            result.error_code if result is not None else None
                        ),
                        error_message=(
                            result.error_message if result is not None else None
                        ),
                        input_cost=(
                            result.input_cost if result is not None else None
                        ),
                        output_cost=(
                            result.output_cost if result is not None else None
                        ),
                        provider_reported_cost=(
                            result.provider_reported_cost
                            if result is not None
                            else None
                        ),
                        request_cost=(
                            result.request_cost if result is not None else None
                        ),
                        cost_currency=(
                            result.cost_currency if result is not None else None
                        ),
                        cost_status=(
                            result.cost_status
                            if result is not None
                            else "missing_data"
                        ),
                        cost_source=(
                            result.cost_source if result is not None else None
                        ),
                        cost_reason=(
                            result.cost_reason if result is not None else None
                        ),
                        response_evaluation_status=(
                            response_status_by_result.get(result.id)
                            if result is not None
                            else None
                        ),
                        metrics=result_metrics,
                    )
                )

            items.append(
                TestCaseComparison(
                    test_case_id=case_id,
                    input=anchor.input_snapshot if anchor is not None else None,
                    expected_output=(
                        anchor.expected_output_snapshot
                        if anchor is not None
                        else None
                    ),
                    models=model_results,
                    best_by_metric={
                        name: self._winner(scores)
                        for name, scores in scores_by_metric.items()
                    },
                )
            )

        return TestCaseComparisonPage(
            evaluation_id=evaluation.id,
            evaluation_run_id=evaluation.evaluation_run_id,
            metric_name=metric_name,
            total_test_cases=total_test_cases,
            limit=limit,
            offset=offset,
            items=items,
        )

    @staticmethod
    def _winner(scores: dict[int, Decimal]) -> MetricWinner:
        if not scores:
            return MetricWinner(model_execution_ids=[], score=None)
        best_score = max(scores.values())
        return MetricWinner(
            model_execution_ids=[
                model_execution_id
                for model_execution_id, score in scores.items()
                if score == best_score
            ],
            score=float(best_score),
        )
