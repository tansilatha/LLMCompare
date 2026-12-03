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
        aggregate.cached_input_tokens = (
            sum(result.cached_input_tokens or 0 for result in results)
            if all(result.cached_input_tokens is not None for result in results)
            else None
        )
        aggregate.cache_creation_input_tokens = (
            sum(
                result.cache_creation_input_tokens or 0
                for result in results
            )
            if all(
                result.cache_creation_input_tokens is not None
                for result in results
            )
            else None
        )
        aggregate.reasoning_tokens = (
            sum(result.reasoning_tokens or 0 for result in results)
            if all(result.reasoning_tokens is not None for result in results)
            else None
        )

    @staticmethod
    def _populate_cost(
        aggregate: ModelMetricAggregate,
        model_execution: ModelExecution,
        results: list[ExecutionResult],
    ) -> None:
        if (
            model_execution.pricing_snapshot is None
            and aggregate.cost_status
            in {"available", "free", "missing_data", "not_applicable"}
        ):
            return

        aggregate.currency = model_execution.currency_snapshot
        snapshot = model_execution.pricing_snapshot or {}
        input_rate = _snapshot_decimal(snapshot.get("input_cost_per_token"))
        output_rate = _snapshot_decimal(snapshot.get("output_cost_per_token"))
        cache_read_rate = _snapshot_decimal(
            snapshot.get("cache_read_input_cost_per_token")
        )
        cache_creation_rate = _snapshot_decimal(
            snapshot.get("cache_creation_input_cost_per_token")
        )
        reasoning_rate = _snapshot_decimal(
            snapshot.get("reasoning_output_cost_per_token")
        )
        pricing_status = snapshot.get("status")
        pricing_source = (
            model_execution.pricing_source_snapshot
            or snapshot.get("source")
            or "unavailable"
        )
        if model_execution.pricing_snapshot is None:
            input_rate = _price_per_token(
                model_execution.input_token_price_snapshot
            )
            output_rate = _price_per_token(
                model_execution.output_token_price_snapshot
            )
            pricing_status = (
                "available"
                if input_rate is not None and output_rate is not None
                else "missing_data"
            )
            pricing_source = "legacy_configured_pricing"

        for result in results:
            if (
                model_execution.pricing_snapshot is None
                and (
                    result.request_cost is not None
                    or result.cost_status != "missing_data"
                    or result.cost_reason is not None
                )
            ):
                continue

            result.input_cost = None
            result.output_cost = None
            result.cached_input_cost = None
            result.cache_creation_input_cost = None
            result.reasoning_cost = None
            if result.status == "pending":
                result.request_cost = None
                result.cost_currency = model_execution.currency_snapshot
                result.cost_source = None
                result.cost_status = "not_applicable"
                result.cost_reason = "No model request has been executed."
                continue

            if (
                result.provider_reported_cost is not None
                and model_execution.currency_snapshot == "USD"
            ):
                result.request_cost = result.provider_reported_cost
                result.cost_currency = "USD"
                result.cost_source = "provider_reported"
                result.cost_status = (
                    "free"
                    if pricing_status == "free"
                    and result.provider_reported_cost == 0
                    else "available"
                )
                result.cost_reason = (
                    "Provider-reported total cost is available; component "
                    "breakdown was not supplied."
                )
                continue

            cost, components, reason = _calculate_request_cost(
                result=result,
                input_rate=input_rate,
                output_rate=output_rate,
                cache_read_rate=cache_read_rate,
                cache_creation_rate=cache_creation_rate,
                reasoning_rate=reasoning_rate,
            )
            result.request_cost = cost
            result.cost_currency = model_execution.currency_snapshot
            result.cost_source = pricing_source if cost is not None else None
            result.cost_status = (
                "free"
                if cost is not None and pricing_status == "free"
                else "available"
                if cost is not None
                else "missing_data"
            )
            result.cost_reason = reason
            if components is not None:
                (
                    result.input_cost,
                    result.output_cost,
                    result.cached_input_cost,
                    result.cache_creation_input_cost,
                    result.reasoning_cost,
                ) = components

        complete_costs = (
            model_execution.total_test_cases > 0
            and len(results) == model_execution.total_test_cases
            and all(
                result.status in TERMINAL_RESULT_STATUSES
                and result.cost_status in {"available", "free"}
                and result.request_cost is not None
                for result in results
            )
        )
        all_not_applicable = (
            model_execution.total_test_cases == 0
            or (
                bool(results)
                and all(
                    result.cost_status == "not_applicable"
                    for result in results
                )
            )
        )
        aggregate.cost_status = (
            "not_applicable"
            if all_not_applicable
            else "free"
            if complete_costs
            and all(result.cost_status == "free" for result in results)
            else "available"
            if complete_costs
            else "missing_data"
        )
        aggregate.cost_reason = (
            None
            if complete_costs
            else "Cost does not apply because no model requests have executed."
            if all_not_applicable
            else (
                "Cost requires verified pricing and usable request usage for "
                "every completed request."
            )
        )
        aggregate.total_cost = (
            sum(
                (
                    result.request_cost
                    for result in results
                    if result.request_cost is not None
                ),
                Decimal(0),
            )
            if complete_costs
            else None
        )
        aggregate.input_cost_status, aggregate.input_cost = _aggregate_component(
            results, "input_cost", complete_costs
        )
        aggregate.output_cost_status, aggregate.output_cost = _aggregate_component(
            results, "output_cost", complete_costs
        )
        _, aggregate.cached_input_cost = _aggregate_optional_component(
            results, "cached_input_cost", complete_costs
        )
        _, aggregate.cache_creation_input_cost = _aggregate_optional_component(
            results, "cache_creation_input_cost", complete_costs
        )
        _, aggregate.reasoning_cost = _aggregate_optional_component(
            results, "reasoning_cost", complete_costs
        )

        successful_costs = [
            result
            for result in results
            if result.status == "succeeded"
        ]
        if not successful_costs:
            aggregate.average_successful_cost_status = "not_applicable"
            aggregate.average_successful_cost_reason = (
                "No successful requests are available for average cost."
            )
            aggregate.average_cost_per_successful_request = None
        elif all(
            result.request_cost is not None
            and result.cost_status in {"available", "free"}
            for result in successful_costs
        ):
            aggregate.average_successful_cost_status = (
                "free"
                if all(result.cost_status == "free" for result in successful_costs)
                else "available"
            )
            aggregate.average_successful_cost_reason = None
            aggregate.average_cost_per_successful_request = sum(
                (
                    result.request_cost
                    for result in successful_costs
                    if result.request_cost is not None
                ),
                Decimal(0),
            ) / len(successful_costs)
        else:
            aggregate.average_successful_cost_status = "missing_data"
            aggregate.average_successful_cost_reason = (
                "Successful request costs require verified pricing and usable "
                "request usage."
            )
            aggregate.average_cost_per_successful_request = None


def _calculate_request_cost(
    result: ExecutionResult,
    input_rate: Decimal | None,
    output_rate: Decimal | None,
    cache_read_rate: Decimal | None,
    cache_creation_rate: Decimal | None,
    reasoning_rate: Decimal | None,
) -> tuple[
    Decimal | None,
    tuple[Decimal, Decimal, Decimal | None, Decimal | None, Decimal | None]
    | None,
    str | None,
]:
    if result.input_tokens is None or result.output_tokens is None:
        return None, None, "Token usage is unavailable for this request."
    if result.input_tokens < 0 or result.output_tokens < 0:
        return None, None, "Token usage cannot contain negative counts."
    if input_rate is None or output_rate is None:
        return None, None, "Verified input or output token pricing is unavailable."

    cache_read_tokens = result.cached_input_tokens
    cache_creation_tokens = result.cache_creation_input_tokens
    has_negative_category_count = (
        cache_read_tokens is not None and cache_read_tokens < 0
    ) or (
        cache_creation_tokens is not None and cache_creation_tokens < 0
    ) or (
        result.reasoning_tokens is not None and result.reasoning_tokens < 0
    )
    if has_negative_category_count:
        return None, None, "Token usage cannot contain negative counts."
    if cache_read_rate is not None and cache_read_tokens is None:
        return None, None, "Cached input token usage is unavailable."
    if cache_creation_rate is not None and cache_creation_tokens is None:
        return None, None, "Cache-creation token usage is unavailable."
    cache_read_tokens = cache_read_tokens or 0
    cache_creation_tokens = cache_creation_tokens or 0
    categorized_input_tokens = cache_read_tokens + cache_creation_tokens
    if categorized_input_tokens > result.input_tokens:
        return None, None, "Cached input usage exceeds the reported input tokens."

    input_cost = (
        Decimal(result.input_tokens - categorized_input_tokens) * input_rate
        + Decimal(cache_read_tokens)
        * (cache_read_rate if cache_read_rate is not None else input_rate)
        + Decimal(cache_creation_tokens)
        * (
            cache_creation_rate
            if cache_creation_rate is not None
            else input_rate
        )
    )
    cached_input_cost = (
        Decimal(cache_read_tokens) * cache_read_rate
        if cache_read_rate is not None
        else None
    )
    cache_creation_input_cost = (
        Decimal(cache_creation_tokens) * cache_creation_rate
        if cache_creation_rate is not None
        else None
    )

    reasoning_tokens = result.reasoning_tokens
    if reasoning_rate is not None and reasoning_tokens is None:
        return None, None, "Reasoning token usage is unavailable."
    reasoning_tokens = reasoning_tokens or 0
    if reasoning_tokens > result.output_tokens:
        return None, None, "Reasoning usage exceeds the reported output tokens."
    reasoning_cost = (
        Decimal(reasoning_tokens) * reasoning_rate
        if reasoning_rate is not None
        else None
    )
    output_cost = (
        Decimal(result.output_tokens - reasoning_tokens) * output_rate
        + Decimal(reasoning_tokens)
        * (reasoning_rate if reasoning_rate is not None else output_rate)
    )
    return (
        input_cost + output_cost,
        (
            input_cost,
            output_cost,
            cached_input_cost,
            cache_creation_input_cost,
            reasoning_cost,
        ),
        None,
    )


def _aggregate_component(
    results: list[ExecutionResult],
    attribute: str,
    complete_costs: bool,
) -> tuple[str, Decimal | None]:
    status, total = _aggregate_optional_component(
        results, attribute, complete_costs
    )
    if (
        status == "available"
        and total == 0
        and results
        and all(result.cost_status == "free" for result in results)
    ):
        return "free", total
    return ("available" if status == "available" else status), total


def _aggregate_optional_component(
    results: list[ExecutionResult],
    attribute: str,
    complete_costs: bool,
) -> tuple[str, Decimal | None]:
    values = [getattr(result, attribute) for result in results]
    if not complete_costs or not values or any(value is None for value in values):
        return "missing_data", None
    return "available", sum(values, Decimal(0))


def _snapshot_decimal(value: object) -> Decimal | None:
    if value is None:
        return None
    try:
        parsed = Decimal(str(value))
    except (ValueError, ArithmeticError):
        return None
    return parsed if parsed.is_finite() and parsed >= 0 else None


def _price_per_token(value: Decimal | None) -> Decimal | None:
    return value / MICRO if value is not None else None
