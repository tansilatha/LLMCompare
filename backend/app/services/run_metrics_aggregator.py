from collections.abc import Callable
from decimal import Decimal

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.database import SessionLocal
from app.models import (
    EvaluationRun,
    ExecutionResult,
    ModelExecution,
    ModelMetricAggregate,
)
from app.services.classification_metrics import calculate_classification_metrics

MICRO = Decimal("1000000")
TERMINAL_RESULT_STATUSES = {"succeeded", "failed"}


class RunMetricsAggregator:
    def __init__(
        self,
        session_factory: Callable[[], Session] = SessionLocal,
    ) -> None:
        self._session_factory = session_factory

    def aggregate_run(self, run_id: int) -> None:
        with self._session_factory() as db:
            run = db.get(EvaluationRun, run_id)
            if run is None:
                raise LookupError(f"Evaluation run {run_id} was not found.")

            model_executions = list(
                db.scalars(
                    select(ModelExecution)
                    .options(selectinload(ModelExecution.results))
                    .where(ModelExecution.evaluation_run_id == run_id)
                    .order_by(ModelExecution.id)
                ).all()
            )
            for model_execution in model_executions:
                results = list(model_execution.results)
                aggregate = db.scalar(
                    select(ModelMetricAggregate).where(
                        ModelMetricAggregate.model_execution_id
                        == model_execution.id
                    )
                )
                if aggregate is None:
                    aggregate = ModelMetricAggregate(
                        evaluation_run_id=run_id,
                        model_execution_id=model_execution.id,
                        currency=model_execution.currency_snapshot,
                    )
                    db.add(aggregate)
                self._populate_classification(aggregate, run, results)
                self._populate_execution(aggregate, model_execution, results)
                self._populate_latency(aggregate, model_execution, results)
                self._populate_tokens(aggregate, model_execution, results)
                self._populate_cost(
                    aggregate,
                    model_execution,
                    results,
                )
            db.commit()

    @staticmethod
    def _populate_classification(
        aggregate: ModelMetricAggregate,
        run: EvaluationRun,
        results: list[ExecutionResult],
    ) -> None:
        successful_results = [
            result for result in results if result.status == "succeeded"
        ]
        calculated = calculate_classification_metrics(
            run.task_type_snapshot,
            run.positive_label_snapshot,
            [
                (result.expected_label_snapshot, result.actual_output)
                for result in successful_results
            ],
        )
        aggregate.classification_status = calculated.status
        aggregate.classification_reason = calculated.reason
        aggregate.classification_accuracy = calculated.accuracy
        aggregate.classification_precision = calculated.precision
        aggregate.classification_recall = calculated.recall
        aggregate.classification_f1 = calculated.f1
        aggregate.classification_labels = list(calculated.labels) or None
        aggregate.classification_confusion_columns = (
            [*calculated.labels, None] if calculated.labels else None
        )
        aggregate.classification_confusion_matrix = (
            [list(row) for row in calculated.confusion_matrix] or None
        )
        aggregate.classification_total_predictions = calculated.total_predictions
        aggregate.classification_valid_predictions = calculated.valid_predictions
        aggregate.classification_invalid_predictions = calculated.invalid_predictions

    @staticmethod
    def _populate_execution(
        aggregate: ModelMetricAggregate,
        model_execution: ModelExecution,
        results: list[ExecutionResult],
    ) -> None:
        successful = sum(result.status == "succeeded" for result in results)
        failed = sum(result.status == "failed" for result in results)
        planned = model_execution.total_test_cases
        pending = max(planned - successful - failed, 0)
        complete = planned > 0 and pending == 0 and len(results) == planned
        aggregate.execution_status = (
            "available" if complete else "missing_data"
        )
        aggregate.execution_reason = (
            None
            if complete
            else "Not all planned requests have terminal results."
        )
        aggregate.successful_requests = successful
        aggregate.failed_requests = failed
        aggregate.pending_requests = pending
        aggregate.success_rate = successful / planned if planned else None
        aggregate.failure_rate = failed / planned if planned else None

    @staticmethod
    def _populate_latency(
        aggregate: ModelMetricAggregate,
        model_execution: ModelExecution,
        results: list[ExecutionResult],
    ) -> None:
        planned = model_execution.total_test_cases
        all_durations_present = (
            planned > 0
            and len(results) == planned
            and all(
                result.status in TERMINAL_RESULT_STATUSES
                and result.duration_ms is not None
                for result in results
            )
        )
        succeeded = [
            result for result in results if result.status == "succeeded"
        ]
        successful_durations_present = bool(succeeded) and all(
            result.duration_ms is not None for result in succeeded
        )

        aggregate.total_latency_status = (
            "available" if all_durations_present else "missing_data"
        )
        aggregate.total_latency_ms = (
            sum(
                result.duration_ms
                for result in results
                if result.duration_ms is not None
            )
            if all_durations_present
            else None
        )
        aggregate.average_latency_status = (
            "available"
            if successful_durations_present
            else "missing_data"
            if succeeded
            else "not_applicable"
        )
        aggregate.latency_reason = (
            None
            if all_durations_present and successful_durations_present
            else "Latency requires durations for all completed requests."
            if not all_durations_present
            else "No successful requests are available for average latency."
        )
        aggregate.average_latency_ms = (
            sum(
                result.duration_ms
                for result in succeeded
                if result.duration_ms is not None
            )
            / len(succeeded)
            if successful_durations_present
            else None
        )

    @staticmethod
    def _populate_tokens(
        aggregate: ModelMetricAggregate,
        model_execution: ModelExecution,
        results: list[ExecutionResult],
    ) -> None:
        complete_usage = (
            model_execution.total_test_cases > 0
            and len(results) == model_execution.total_test_cases
            and all(
                result.status in TERMINAL_RESULT_STATUSES
                and result.input_tokens is not None
                and result.output_tokens is not None
                for result in results
            )
        )
        aggregate.token_usage_status = (
            "available" if complete_usage else "missing_data"
        )
        aggregate.token_usage_reason = (
            None
            if complete_usage
            else "Token totals require prompt and completion counts for every request."
        )
        if not complete_usage:
            aggregate.prompt_tokens = None
            aggregate.completion_tokens = None
            aggregate.total_tokens = None
            return

        aggregate.prompt_tokens = sum(
            result.input_tokens or 0 for result in results
        )
        aggregate.completion_tokens = sum(
            result.output_tokens or 0 for result in results
        )
        aggregate.total_tokens = sum(
            result.total_tokens
            if result.total_tokens is not None
            else (result.input_tokens or 0) + (result.output_tokens or 0)
            for result in results
        )

    @staticmethod
    def _populate_cost(
        aggregate: ModelMetricAggregate,
        model_execution: ModelExecution,
        results: list[ExecutionResult],
    ) -> None:
        aggregate.currency = model_execution.currency_snapshot
        request_costs: list[Decimal | None] = []
        for result in results:
            cost = None
            if (
                result.input_tokens is not None
                and result.output_tokens is not None
                and model_execution.input_token_price_snapshot is not None
                and model_execution.output_token_price_snapshot is not None
            ):
                cost = (
                    Decimal(result.input_tokens)
                    * model_execution.input_token_price_snapshot
                    + Decimal(result.output_tokens)
                    * model_execution.output_token_price_snapshot
                ) / MICRO
            result.request_cost = cost
            result.cost_currency = (
                model_execution.currency_snapshot
            )
            result.cost_status = (
                "available" if cost is not None else "missing_data"
            )
            result.cost_reason = (
                None
                if cost is not None
                else (
                    "Request cost requires token counts and both configured "
                    "token prices."
                )
            )
            request_costs.append(cost)

        complete_costs = (
            model_execution.total_test_cases > 0
            and len(results) == model_execution.total_test_cases
            and all(
                result.status in TERMINAL_RESULT_STATUSES and cost is not None
                for result, cost in zip(results, request_costs)
            )
        )
        aggregate.cost_status = (
            "available" if complete_costs else "missing_data"
        )
        aggregate.cost_reason = (
            None
            if complete_costs
            else (
                "Cost requires token counts and both configured token prices "
                "for every request."
            )
        )
        aggregate.total_cost = (
            sum(
                (cost for cost in request_costs if cost is not None),
                Decimal(0),
            )
            if complete_costs
            else None
        )

        successful_costs = [
            result.request_cost
            for result in results
            if result.status == "succeeded"
        ]
        if not successful_costs:
            aggregate.average_successful_cost_status = "not_applicable"
            aggregate.average_successful_cost_reason = (
                "No successful requests are available for average cost."
            )
            aggregate.average_cost_per_successful_request = None
        elif all(cost is not None for cost in successful_costs):
            aggregate.average_successful_cost_status = "available"
            aggregate.average_successful_cost_reason = None
            aggregate.average_cost_per_successful_request = sum(
                (
                    cost
                    for cost in successful_costs
                    if cost is not None
                ),
                Decimal(0),
            ) / len(successful_costs)
        else:
            aggregate.average_successful_cost_status = "missing_data"
            aggregate.average_successful_cost_reason = (
                "Successful request costs require token counts and both "
                "configured token prices."
            )
            aggregate.average_cost_per_successful_request = None
