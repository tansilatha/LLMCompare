from collections.abc import Callable
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from math import isfinite, sqrt
from statistics import mean
from typing import TypeGuard

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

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
from app.schemas.recommendation import (
    ClassificationEvidence,
    CostEvidence,
    CurrencyRecommendationGroup,
    DimensionEvidence,
    EvidenceCompleteness,
    EvidenceLevel,
    ExcludedDimension,
    ExcludedModel,
    MetricAvailability,
    MetricEvidence,
    ModelRecommendationEvidence,
    PerformanceEvidence,
    RecommendationCategories,
    RecommendationCategory,
    RecommendationDecision,
    RecommendationResponse,
    RecommendationStatus,
    ReliabilityEvidence,
)
from app.services.evaluation_engine import METRIC_NAMES

METHOD_VERSION = "pareto-minimax-v1"
LOW_SAMPLE_EVIDENCE_THRESHOLD = 5
MIN_METRIC_COVERAGE = 0.8
WILSON_Z_95 = 1.959963984540054
TERMINAL_RUN_STATUSES = {"completed", "completed_with_failures", "failed"}
TERMINAL_JOB_STATUSES = {"completed", "completed_with_failures", "failed"}
TERMINAL_EXECUTION_STATUSES = {"succeeded", "failed"}
CLASSIFICATION_METRICS = (
    "classification_accuracy",
    "classification_precision_macro",
    "classification_recall_macro",
    "classification_f1_macro",
    "classification_precision_micro",
    "classification_recall_micro",
    "classification_f1_micro",
    "classification_precision_weighted",
    "classification_recall_weighted",
    "classification_f1_weighted",
    "classification_precision_binary",
    "classification_recall_binary",
    "classification_f1_binary",
)
PERFORMANCE_DIMENSIONS = (
    "average_latency_ms",
    "success_rate",
    "average_cost_per_successful_request",
)


@dataclass(frozen=True)
class _DimensionValue:
    value: float
    unit: str | None
    sample_count: int
    coverage: float | None


@dataclass
class _ModelFacts:
    evidence: ModelRecommendationEvidence
    selected_metric_names: tuple[str, ...]
    dimensions: dict[str, _DimensionValue] = field(default_factory=dict)
    unavailable_reasons: dict[str, str] = field(default_factory=dict)


class RecommendationNotFoundError(LookupError):
    pass


class RecommendationEngine:
    def recommend(
        self,
        db: Session,
        evaluation: EvaluationJob,
    ) -> RecommendationResponse:
        if evaluation.status not in TERMINAL_JOB_STATUSES:
            raise ValueError("Recommendations require a terminal evaluation job.")

        run = db.get(EvaluationRun, evaluation.evaluation_run_id)
        if run is None:
            raise RecommendationNotFoundError("The evaluation run was not found.")
        if run.status not in TERMINAL_RUN_STATUSES:
            raise ValueError("Recommendations require a terminal evaluation run.")

        model_executions = list(
            db.scalars(
                select(ModelExecution)
                .options(selectinload(ModelExecution.metric_aggregate))
                .where(ModelExecution.evaluation_run_id == run.id)
                .order_by(ModelExecution.id)
            ).all()
        )
        execution_results = list(
            db.scalars(
                select(ExecutionResult)
                .join(
                    ModelExecution,
                    ExecutionResult.model_execution_id == ModelExecution.id,
                )
                .where(ModelExecution.evaluation_run_id == run.id)
                .order_by(ExecutionResult.id)
            ).all()
        )
        results_by_model: dict[int, list[ExecutionResult]] = defaultdict(list)
        for result in execution_results:
            results_by_model[result.model_execution_id].append(result)

        metric_rows = db.execute(
            select(ResponseEvaluation.execution_result_id, MetricResult)
            .join(
                MetricResult,
                MetricResult.response_evaluation_id == ResponseEvaluation.id,
            )
            .where(ResponseEvaluation.evaluation_job_id == evaluation.id)
        ).all()
        metrics_by_result: dict[int, dict[str, MetricResult]] = defaultdict(dict)
        for result_id, metric in metric_rows:
            metrics_by_result[result_id][metric.metric_name] = metric

        facts: list[_ModelFacts] = []
        warnings: list[str] = []
        for model_execution in model_executions:
            model_results = results_by_model[model_execution.id]
            facts.append(
                self._build_model_facts(
                    run=run,
                    model_execution=model_execution,
                    results=model_results,
                    metrics_by_result=metrics_by_result,
                )
            )
        self._populate_strengths(facts)

        if run.status != "completed":
            warnings.append(
                f"Evaluation run status is {run.status}; recommendations use "
                "only persisted terminal evidence."
            )
        if evaluation.status != "completed":
            warnings.append(
                f"Evaluation status is {evaluation.status}; some metric evidence "
                "may be incomplete."
            )
        for model_facts in facts:
            evidence = model_facts.evidence
            if evidence.reliability.sample_count < LOW_SAMPLE_EVIDENCE_THRESHOLD:
                warnings.append(
                    f"{evidence.model_name} has only "
                    f"{evidence.reliability.sample_count} terminal requests; "
                    "latency and reliability evidence is based on a small sample."
                )
            if evidence.cost.cost_status not in {"available", "free"}:
                warnings.append(
                    f"{evidence.model_name} cost evidence is "
                    f"{evidence.cost.cost_status}: "
                    f"{evidence.cost.reason or 'cost data is incomplete'}"
                )

        categories = RecommendationCategories(
            best_overall=self._best_overall(facts, run, evaluation),
            best_quality=self._best_quality(facts, run, evaluation),
            fastest=self._single_dimension_category(
                facts,
                dimension="average_latency_ms",
                direction="lower",
                rationale_label="lowest eligible average latency",
                category_name="Fastest",
                run=run,
                evaluation=evaluation,
            ),
            most_reliable=self._most_reliable(facts, run, evaluation),
            most_cost_efficient=self._most_cost_efficient(
                facts,
                run,
                evaluation,
            ),
            best_balanced=self._best_balanced(facts, run, evaluation),
        )
        overall = categories.best_overall
        top_status = (
            "partial"
            if overall.evidence_completeness == "partial"
            and overall.decision_status in {"recommended", "tie", "trade_off"}
            else overall.decision_status
        )
        return RecommendationResponse(
            evaluation_id=evaluation.id,
            evaluation_run_id=run.id,
            methodology_version=METHOD_VERSION,
            status=top_status,
            decision_status=overall.decision_status,
            evidence_completeness=overall.evidence_completeness,
            categories=categories,
            models=[item.evidence for item in facts],
            warnings=list(dict.fromkeys(warnings)),
        )

    def _build_model_facts(
        self,
        run: EvaluationRun,
        model_execution: ModelExecution,
        results: list[ExecutionResult],
        metrics_by_result: dict[int, dict[str, MetricResult]],
    ) -> _ModelFacts:
        aggregate = model_execution.metric_aggregate
        planned = model_execution.total_test_cases
        missing_result_slots = max(planned - len(results), 0)
        metric_evidence: list[MetricEvidence] = []
        dimensions: dict[str, _DimensionValue] = {}
        unavailable_reasons: dict[str, str] = {}

        selected_metric_names = metric_names_for_run(
            run.metric_names,
            include_legacy=True,
        )
        for metric_name in selected_metric_names:
            evidence = self._quality_metric_evidence(
                metric_name,
                results,
                metrics_by_result,
                run.task_type_snapshot,
                missing_result_slots,
            )
            metric_evidence.append(evidence)
            self._add_metric_dimension(
                evidence,
                dimensions,
                unavailable_reasons,
                unit="score",
            )

        classification = self._classification_evidence(
            run,
            model_execution,
            aggregate,
        )
        metric_evidence.extend(
            self._classification_metric_evidence(
                classification,
                run,
                model_execution,
            )
        )
        for evidence in metric_evidence[len(selected_metric_names):]:
            self._add_metric_dimension(
                evidence,
                dimensions,
                unavailable_reasons,
                unit="score",
            )

        terminal_results = [
            result
            for result in results
            if result.status in TERMINAL_EXECUTION_STATUSES
        ]
        successful_results = [
            result for result in results if result.status == "succeeded"
        ]
        failed_results = [
            result for result in results if result.status == "failed"
        ]
        successful_requests = len(successful_results)
        failed_requests = len(failed_results)
        pending_requests = max(planned - len(terminal_results), 0)
        terminal_count = successful_requests + failed_requests
        success_rate = (
            successful_requests / terminal_count if terminal_count else None
        )
        failure_rate = (
            failed_requests / terminal_count if terminal_count else None
        )
        interval = (
            _wilson_interval(successful_requests, terminal_count)
            if terminal_count
            else (None, None)
        )
        reliability_eligible = terminal_count > 0
        reliability_reason = (
            None
            if reliability_eligible
            else "No terminal requests are available for a reliability comparison."
        )
        reliability = ReliabilityEvidence(
            successful_requests=successful_requests,
            failed_requests=failed_requests,
            pending_requests=pending_requests,
            sample_count=terminal_count,
            success_rate=success_rate,
            failure_rate=failure_rate,
            wilson_95_lower=interval[0],
            wilson_95_upper=interval[1],
            eligible=reliability_eligible,
            evidence_level=_sample_evidence_level(terminal_count),
            reason=reliability_reason,
        )
        if reliability_eligible and success_rate is not None:
            dimensions["success_rate"] = _DimensionValue(
                success_rate,
                "ratio",
                terminal_count,
                terminal_count / planned if planned else None,
            )
        else:
            unavailable_reasons["success_rate"] = reliability_reason or (
                "No terminal request evidence is available."
            )

        successful_latencies = [
            result.duration_ms
            for result in successful_results
            if _valid_nonnegative(result.duration_ms)
        ]
        latency_samples = len(successful_latencies)
        average_latency = (
            mean(successful_latencies) if successful_latencies else None
        )
        complete_success_latencies = (
            successful_requests > 0
            and latency_samples == successful_requests
        )
        latency_eligible = (
            latency_samples > 0
            and complete_success_latencies
        )
        total_latency_values = [
            result.duration_ms
            for result in terminal_results
            if _valid_nonnegative(result.duration_ms)
        ]
        total_latency = (
            sum(total_latency_values)
            if len(total_latency_values) == len(terminal_results)
            and terminal_results
            and len(results) == planned
            else None
        )
        latency_reason = (
            None
            if latency_eligible
            else (
                "Average latency requires a duration for every successful "
                "request and at least one valid observation."
            )
        )

        prompt_tokens, completion_tokens, total_tokens, token_status = (
            self._token_totals(aggregate, results, planned)
        )
        performance = PerformanceEvidence(
            average_latency_ms=average_latency,
            total_latency_ms=total_latency,
            latency_sample_count=latency_samples,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            latency_eligible=latency_eligible,
            token_usage_status=token_status,
            evidence_level=_sample_evidence_level(latency_samples),
            reason=latency_reason,
        )
        if latency_eligible and average_latency is not None:
            dimensions["average_latency_ms"] = _DimensionValue(
                average_latency,
                "ms",
                latency_samples,
                latency_samples / planned if planned else None,
            )
        else:
            unavailable_reasons["average_latency_ms"] = latency_reason or (
                "No valid latency observations are available."
            )

        cost = self._cost_evidence(
            model_execution,
            aggregate,
            results,
            planned,
        )
        if cost.eligible and cost.average_cost_per_successful_request is not None:
            dimensions["average_cost_per_successful_request"] = _DimensionValue(
                cost.average_cost_per_successful_request,
                cost.currency,
                cost.successful_requests_with_cost,
                cost.coverage,
            )
        else:
            unavailable_reasons["average_cost_per_successful_request"] = (
                cost.reason or "Complete cost evidence is unavailable."
            )

        if not reliability_eligible:
            unavailable_reasons["success_rate"] = reliability_reason or (
                "Reliability evidence is insufficient."
            )

        if missing_result_slots:
            unavailable_reasons["planned_requests"] = (
                f"{missing_result_slots} planned execution result(s) are not "
                "persisted."
            )

        evidence = ModelRecommendationEvidence(
            model_execution_id=model_execution.id,
            model_name=model_execution.model_name_snapshot,
            model_identifier=model_execution.model_identifier_snapshot,
            planned_requests=planned,
            quality_metrics=metric_evidence,
            classification=classification,
            reliability=reliability,
            performance=performance,
            cost=cost,
            strengths=[],
            weaknesses=[],
        )
        return _ModelFacts(
            evidence=evidence,
            selected_metric_names=selected_metric_names,
            dimensions=dimensions,
            unavailable_reasons=unavailable_reasons,
        )

    def _quality_metric_evidence(
        self,
        metric_name: str,
        results: list[ExecutionResult],
        metrics_by_result: dict[int, dict[str, MetricResult]],
        task_type: str | None,
        missing_result_slots: int,
    ) -> MetricEvidence:
        scores: list[float] = []
        counts: Counter[str] = Counter()
        for result in results:
            metric = metrics_by_result.get(result.id, {}).get(metric_name)
            if metric is None:
                inferred = _missing_record_applicability(
                    metric_name,
                    result,
                    task_type,
                )
                if inferred == "not_applicable":
                    counts["not_applicable"] += 1
                elif result.status in {"pending", "running"}:
                    counts["pending"] += 1
                else:
                    counts["missing_data"] += 1
                continue

            if metric.status == "not_applicable":
                counts["not_applicable"] += 1
            elif metric.status == "completed":
                if (
                    result.status == "succeeded"
                    and metric.score is not None
                    and isfinite(metric.score)
                    and 0 <= metric.score <= 1
                ):
                    scores.append(float(metric.score))
                    counts["completed"] += 1
                else:
                    counts["failed"] += 1
            elif metric.status == "failed":
                counts["failed"] += 1
            elif metric.status == "pending":
                counts["pending"] += 1
            elif metric.status == "skipped":
                counts["skipped"] += 1
            else:
                counts["missing_data"] += 1

        counts["pending"] += missing_result_slots
        denominator = (
            counts["completed"]
            + counts["missing_data"]
            + counts["failed"]
            + counts["pending"]
            + counts["skipped"]
        )
        coverage = len(scores) / denominator if denominator else None
        average = mean(scores) if scores else None
        eligible = (
            len(scores) > 0
            and coverage is not None
            and coverage >= MIN_METRIC_COVERAGE
        )
        reason = None
        if denominator == 0 and counts["not_applicable"]:
            reason = "Metric is not applicable to these responses."
        elif not scores:
            reason = "No valid scored applicable examples are available."
        elif coverage is not None and coverage < MIN_METRIC_COVERAGE:
            reason = (
                f"Metric coverage {coverage:.1%} is below the "
                f"{MIN_METRIC_COVERAGE:.0%} minimum."
            )
        if counts["pending"] and reason is None:
            reason = "Some applicable metric results are still pending."
            eligible = False

        return MetricEvidence(
            metric_name=metric_name,
            average_score=average,
            scored_count=len(scores),
            applicable_count=denominator,
            coverage=coverage,
            not_applicable_count=counts["not_applicable"],
            missing_data_count=counts["missing_data"],
            failed_count=counts["failed"],
            pending_count=counts["pending"],
            skipped_count=counts["skipped"],
            eligible=eligible,
            evidence_level=_sample_evidence_level(len(scores)),
            reason=reason,
        )

    def _classification_evidence(
        self,
        run: EvaluationRun,
        model_execution: ModelExecution,
        aggregate: ModelMetricAggregate | None,
    ) -> ClassificationEvidence:
        planned = model_execution.total_test_cases
        if run.task_type_snapshot != "classification":
            return ClassificationEvidence(
                status="not_applicable",
                reason="Dataset is not a classification task.",
                accuracy=None,
                precision=None,
                recall=None,
                f1=None,
                labels=None,
                confusion_columns=None,
                confusion_matrix=None,
                total_predictions=0,
                valid_predictions=0,
                invalid_predictions=0,
                applicable_count=0,
                coverage=None,
            )
        if aggregate is None:
            return ClassificationEvidence(
                status="missing_data",
                reason="No persisted classification aggregate is available.",
                accuracy=None,
                precision=None,
                recall=None,
                f1=None,
                labels=None,
                confusion_columns=None,
                confusion_matrix=None,
                total_predictions=0,
                valid_predictions=0,
                invalid_predictions=0,
                applicable_count=planned,
                coverage=0.0 if planned else None,
            )

        predictions = (
            aggregate.classification_total_predictions
            if aggregate.classification_status == "available"
            else 0
        )
        denominator = planned
        coverage = (
            predictions / denominator
            if denominator and 0 <= predictions <= denominator
            else None
        )
        precision = aggregate.classification_precision
        recall = aggregate.classification_recall
        f1 = aggregate.classification_f1
        score_values = [
            aggregate.classification_accuracy,
            *(precision or {}).values(),
            *(recall or {}).values(),
            *(f1 or {}).values(),
        ]
        counts_consistent = (
            aggregate.classification_total_predictions >= 0
            and aggregate.classification_valid_predictions >= 0
            and aggregate.classification_invalid_predictions >= 0
            and aggregate.classification_total_predictions <= planned
            and aggregate.classification_valid_predictions
            + aggregate.classification_invalid_predictions
            == aggregate.classification_total_predictions
        )
        scores_valid = all(
            value is None or _valid_score(value)
            for value in score_values
        )
        classification_status: MetricAvailability
        if aggregate.classification_status == "available":
            classification_status = "available"
        elif aggregate.classification_status == "not_applicable":
            classification_status = "not_applicable"
        else:
            classification_status = "missing_data"
        classification_reason = aggregate.classification_reason
        if aggregate.classification_status not in {
            "available",
            "not_applicable",
            "missing_data",
        }:
            classification_reason = (
                "Persisted classification aggregate has an unknown status."
            )
            precision = None
            recall = None
            f1 = None
            accuracy = None
        elif classification_status == "available" and (
            not counts_consistent or not scores_valid
        ):
            classification_status = "missing_data"
            classification_reason = (
                "Persisted classification aggregate contains invalid counts "
                "or scores."
            )
            precision = None
            recall = None
            f1 = None
            accuracy = None
        else:
            accuracy = aggregate.classification_accuracy
        return ClassificationEvidence(
            status=classification_status,
            reason=classification_reason,
            accuracy=accuracy,
            precision=precision,
            recall=recall,
            f1=f1,
            labels=aggregate.classification_labels,
            confusion_columns=aggregate.classification_confusion_columns,
            confusion_matrix=aggregate.classification_confusion_matrix,
            total_predictions=aggregate.classification_total_predictions,
            valid_predictions=aggregate.classification_valid_predictions,
            invalid_predictions=aggregate.classification_invalid_predictions,
            applicable_count=denominator,
            coverage=coverage,
        )

    def _classification_metric_evidence(
        self,
        classification: ClassificationEvidence,
        run: EvaluationRun,
        model_execution: ModelExecution,
    ) -> list[MetricEvidence]:
        if run.task_type_snapshot != "classification":
            return [
                MetricEvidence(
                    metric_name=name,
                    average_score=None,
                    scored_count=0,
                    applicable_count=0,
                    coverage=None,
                    not_applicable_count=model_execution.total_test_cases,
                    missing_data_count=0,
                    failed_count=0,
                    pending_count=0,
                    skipped_count=0,
                    eligible=False,
                    evidence_level="insufficient",
                    reason="Dataset is not a classification task.",
                )
                for name in CLASSIFICATION_METRICS
            ]

        values: dict[str, float | None] = {
            "classification_accuracy": classification.accuracy,
            "classification_precision_macro": (
                classification.precision.get("macro")
                if classification.precision
                else None
            ),
            "classification_recall_macro": (
                classification.recall.get("macro")
                if classification.recall
                else None
            ),
            "classification_f1_macro": (
                classification.f1.get("macro")
                if classification.f1
                else None
            ),
            "classification_precision_micro": (
                classification.precision.get("micro")
                if classification.precision
                else None
            ),
            "classification_recall_micro": (
                classification.recall.get("micro")
                if classification.recall
                else None
            ),
            "classification_f1_micro": (
                classification.f1.get("micro")
                if classification.f1
                else None
            ),
            "classification_precision_weighted": (
                classification.precision.get("weighted")
                if classification.precision
                else None
            ),
            "classification_recall_weighted": (
                classification.recall.get("weighted")
                if classification.recall
                else None
            ),
            "classification_f1_weighted": (
                classification.f1.get("weighted")
                if classification.f1
                else None
            ),
            "classification_precision_binary": (
                classification.precision.get("binary")
                if classification.precision
                else None
            ),
            "classification_recall_binary": (
                classification.recall.get("binary")
                if classification.recall
                else None
            ),
            "classification_f1_binary": (
                classification.f1.get("binary")
                if classification.f1
                else None
            ),
        }
        evidence: list[MetricEvidence] = []
        for name, value in values.items():
            binary_metric = name.endswith("_binary")
            binary_unavailable = (
                binary_metric
                and value is None
                and classification.status == "available"
            )
            if binary_unavailable:
                evidence.append(
                    MetricEvidence(
                        metric_name=name,
                        average_score=None,
                        scored_count=0,
                        applicable_count=0,
                        coverage=None,
                        not_applicable_count=model_execution.total_test_cases,
                        missing_data_count=0,
                        failed_count=0,
                        pending_count=0,
                        skipped_count=0,
                        eligible=False,
                        evidence_level="insufficient",
                        reason=classification.reason
                        or "Binary averaging requires a configured positive label.",
                    )
                )
                continue

            scored = (
                classification.total_predictions
                if classification.status == "available" and value is not None
                else 0
            )
            denominator = model_execution.total_test_cases
            coverage = scored / denominator if denominator else None
            missing = max(denominator - scored, 0)
            eligible = (
                value is not None
                and scored > 0
                and coverage is not None
                and coverage >= MIN_METRIC_COVERAGE
            )
            reason = None
            if value is None:
                reason = classification.reason or (
                    "Classification score is not available."
                )
            elif scored == 0:
                reason = "No valid scored applicable examples are available."
            elif coverage is not None and coverage < MIN_METRIC_COVERAGE:
                reason = (
                    f"Metric coverage {coverage:.1%} is below the "
                    f"{MIN_METRIC_COVERAGE:.0%} minimum."
                )
            evidence.append(
                MetricEvidence(
                    metric_name=name,
                    average_score=value,
                    scored_count=scored,
                    applicable_count=denominator,
                    coverage=coverage,
                    not_applicable_count=0,
                    missing_data_count=missing,
                    failed_count=0,
                    pending_count=0,
                    skipped_count=0,
                    eligible=eligible,
                    evidence_level=_sample_evidence_level(scored),
                    reason=reason,
                )
            )
        return evidence

    @staticmethod
    def _add_metric_dimension(
        evidence: MetricEvidence,
        dimensions: dict[str, _DimensionValue],
        unavailable_reasons: dict[str, str],
        unit: str,
    ) -> None:
        if evidence.eligible and evidence.average_score is not None:
            dimensions[evidence.metric_name] = _DimensionValue(
                evidence.average_score,
                unit,
                evidence.scored_count,
                evidence.coverage,
            )
        else:
            unavailable_reasons[evidence.metric_name] = (
                evidence.reason or "Metric did not meet recommendation gates."
            )

    @staticmethod
    def _token_totals(
        aggregate: ModelMetricAggregate | None,
        results: list[ExecutionResult],
        planned: int,
    ) -> tuple[int | None, int | None, int | None, str]:
        if (
            aggregate is not None
            and aggregate.token_usage_status == "available"
            and _valid_token_count(aggregate.prompt_tokens)
            and _valid_token_count(aggregate.completion_tokens)
            and _valid_token_count(aggregate.total_tokens)
        ):
            return (
                aggregate.prompt_tokens,
                aggregate.completion_tokens,
                aggregate.total_tokens,
                "available",
            )
        complete = (
            planned > 0
            and len(results) == planned
            and all(
                result.status in TERMINAL_EXECUTION_STATUSES
                and _valid_token_count(result.input_tokens)
                and _valid_token_count(result.output_tokens)
                and (
                    result.total_tokens is None
                    or _valid_token_count(result.total_tokens)
                )
                for result in results
            )
        )
        if not complete:
            return None, None, None, "missing_data"
        prompt = sum(result.input_tokens or 0 for result in results)
        completion = sum(result.output_tokens or 0 for result in results)
        total = sum(
            result.total_tokens
            if result.total_tokens is not None
            else (result.input_tokens or 0) + (result.output_tokens or 0)
            for result in results
        )
        return prompt, completion, total, "available"

    @staticmethod
    def _cost_evidence(
        model_execution: ModelExecution,
        aggregate: ModelMetricAggregate | None,
        results: list[ExecutionResult],
        planned: int,
    ) -> CostEvidence:
        priced_results = [
            result
            for result in results
            if result.cost_status in {"available", "free"}
            and result.request_cost is not None
            and _valid_nonnegative(float(result.request_cost))
            and result.cost_currency in {None, model_execution.currency_snapshot}
        ]
        priced_successes = [
            result
            for result in priced_results
            if result.status == "succeeded"
        ]
        successful_count = sum(result.status == "succeeded" for result in results)
        all_with_cost = len(priced_results)
        all_missing = max(planned - all_with_cost, 0)
        successful_missing = max(successful_count - len(priced_successes), 0)
        coverage = (
            all_with_cost / planned
            if planned
            else None
        )
        average = (
            float(aggregate.average_cost_per_successful_request)
            if aggregate is not None
            and aggregate.average_successful_cost_status
            in {"available", "free"}
            and aggregate.average_cost_per_successful_request is not None
            and _valid_nonnegative(
                float(aggregate.average_cost_per_successful_request)
            )
            else (
                float(
                    sum(
                        (
                            result.request_cost
                            for result in priced_successes
                            if result.request_cost is not None
                        ),
                        start=0,
                    )
                    / len(priced_successes)
                )
                if successful_count > 0
                and len(priced_successes) == successful_count
                else None
            )
        )
        total_cost = (
            float(aggregate.total_cost)
            if aggregate is not None
            and aggregate.cost_status in {"available", "free"}
            and aggregate.total_cost is not None
            and _valid_nonnegative(float(aggregate.total_cost))
            else None
        )
        status = (
            aggregate.cost_status
            if aggregate is not None
            else (
                "free"
                if planned > 0
                and all_with_cost == planned
                and all(result.cost_status == "free" for result in priced_results)
                else "available"
                if planned > 0 and all_with_cost == planned
                else "missing_data"
            )
        )
        if status in {"available", "free"} and (
            total_cost is None or all_with_cost != planned
        ):
            status = "missing_data"
        eligible = (
            successful_count > 0
            and successful_missing == 0
            and average is not None
        )
        reason = None
        if successful_count == 0:
            reason = "No successful request cost is available."
        elif successful_missing:
            reason = (
                f"{successful_missing} successful request(s) lack calculable "
                "cost; token pricing and usage must be present."
            )
        return CostEvidence(
            currency=model_execution.currency_snapshot,
            cost_status=status,
            total_cost=total_cost,
            average_cost_per_successful_request=average,
            successful_requests_with_cost=len(priced_successes),
            successful_requests_missing_cost=successful_missing,
            all_requests_with_cost=all_with_cost,
            all_requests_missing_cost=all_missing,
            coverage=coverage,
            eligible=eligible,
            reason=reason
            or (
                aggregate.cost_reason
                if aggregate is not None
                else None
            ),
        )

    def _best_overall(
        self,
        facts: list[_ModelFacts],
        run: EvaluationRun,
        evaluation: EvaluationJob,
    ) -> RecommendationCategory:
        category = "Best Overall"
        candidates, excluded = self._candidate_cohort(facts, lambda item: bool(item.dimensions))
        shared, excluded_dimensions, _ = self._shared_dimensions(
            facts,
            candidates,
            lambda item: item.dimensions,
            lambda _: True,
        )
        quality = [name for name in shared if _is_quality_dimension(name)]
        other = [name for name in shared if not _is_quality_dimension(name)]
        if len(candidates) < 2:
            decision: RecommendationDecision = "insufficient_data"
            rationale = (
                "At least two models with eligible evidence are required for "
                "an overall comparison."
            )
            frontier: list[int] = []
        elif not quality:
            decision = "insufficient_data"
            rationale = (
                "No quality dimension is eligible across the candidate cohort; "
                "a cost/performance-only result would not establish an overall "
                "trade-off."
            )
            frontier = []
        elif not other:
            decision = "insufficient_data"
            rationale = (
                "No non-quality dimension is eligible across the candidate "
                "cohort; use the Best Quality result instead."
            )
            frontier = []
        else:
            directions = {
                name: _dimension_direction(name) for name in shared
            }
            frontier, decision = _pareto_decision(
                candidates,
                shared,
                directions,
            )
            rationale = _pareto_rationale(category, decision, frontier, shared)
        completeness = self._evidence_completeness(
            facts,
            candidates,
            shared,
            excluded,
            excluded_dimensions,
            run,
            evaluation,
        )
        return self._category_result(
            decision,
            completeness,
            candidates,
            excluded,
            shared,
            excluded_dimensions,
            frontier,
            rationale,
            _describe_tradeoffs(frontier, shared, facts),
        )

    def _best_quality(
        self,
        facts: list[_ModelFacts],
        run: EvaluationRun,
        evaluation: EvaluationJob,
    ) -> RecommendationCategory:
        candidates, excluded = self._candidate_cohort(
            facts,
            lambda item: any(_is_quality_dimension(name) for name in item.dimensions),
        )
        shared, excluded_dimensions, _ = self._shared_dimensions(
            facts,
            candidates,
            lambda item: {
                name: value
                for name, value in item.dimensions.items()
                if _is_quality_dimension(name)
            },
            _is_quality_dimension,
        )
        any_applicable = any(
            evidence.applicable_count > 0
            for item in facts
            for evidence in item.evidence.quality_metrics
        )
        if len(candidates) < 2:
            decision: RecommendationDecision = (
                "insufficient_data" if any_applicable else "not_available"
            )
            rationale = (
                "Fewer than two models have eligible quality evidence."
                if any_applicable
                else "No applicable quality metrics are available for this task."
            )
            frontier: list[int] = []
        elif not shared:
            decision = "insufficient_data"
            rationale = (
                "No quality metric meets the sample and per-metric coverage "
                "gates for every candidate model."
            )
            frontier = []
        else:
            frontier, decision = _pareto_decision(
                candidates,
                shared,
                {name: "higher" for name in shared},
            )
            rationale = _pareto_rationale(
                "Best Quality",
                decision,
                frontier,
                shared,
            )
        completeness = self._evidence_completeness(
            facts,
            candidates,
            shared,
            excluded,
            excluded_dimensions,
            run,
            evaluation,
        )
        return self._category_result(
            decision,
            completeness,
            candidates,
            excluded,
            shared,
            excluded_dimensions,
            frontier,
            rationale,
            _describe_tradeoffs(frontier, shared, facts),
        )

    def _single_dimension_category(
        self,
        facts: list[_ModelFacts],
        dimension: str,
        direction: str,
        rationale_label: str,
        category_name: str,
        run: EvaluationRun,
        evaluation: EvaluationJob,
    ) -> RecommendationCategory:
        candidates, excluded = self._candidate_cohort(
            facts,
            lambda item: dimension in item.dimensions,
        )
        shared, excluded_dimensions, _ = self._shared_dimensions(
            facts,
            candidates,
            lambda item: {
                dimension: item.dimensions[dimension]
            } if dimension in item.dimensions else {},
            lambda name: name == dimension,
        )
        if len(candidates) < 2:
            decision: RecommendationDecision = "insufficient_data"
            rationale = (
                f"At least two models need eligible {dimension} evidence to "
                f"recommend the {category_name.lower()} model."
            )
            frontier: list[int] = []
        else:
            values = {
                model_id: value.value
                for model_id, value in shared[dimension].items()
            }
            best = (
                min(values.values())
                if direction == "lower"
                else max(values.values())
            )
            frontier = [
                model_id
                for model_id, value in values.items()
                if value == best
            ]
            decision = "tie" if len(frontier) > 1 else "recommended"
            rationale = (
                f"{category_name} is selected by the {rationale_label}; "
                "observed evidence and sample counts are included."
            )
        completeness = self._evidence_completeness(
            facts,
            candidates,
            shared,
            excluded,
            excluded_dimensions,
            run,
            evaluation,
        )
        return self._category_result(
            decision,
            completeness,
            candidates,
            excluded,
            shared,
            excluded_dimensions,
            frontier,
            rationale,
            [],
        )

    def _most_reliable(
        self,
        facts: list[_ModelFacts],
        run: EvaluationRun,
        evaluation: EvaluationJob,
    ) -> RecommendationCategory:
        candidates, excluded = self._candidate_cohort(
            facts,
            lambda item: item.evidence.reliability.eligible
            and item.evidence.reliability.success_rate is not None,
        )
        shared, excluded_dimensions, _ = self._shared_dimensions(
            facts,
            candidates,
            lambda item: (
                {"success_rate": item.dimensions["success_rate"]}
                if "success_rate" in item.dimensions
                else {}
            ),
            lambda name: name == "success_rate",
        )
        frontier: list[int] = []
        decision: RecommendationDecision
        if len(candidates) < 2:
            decision = "insufficient_data"
            rationale = (
                "At least two models need terminal requests for a reliability "
                "comparison."
            )
        else:
            success_rates = {
                item.evidence.model_execution_id: item.evidence.reliability.success_rate
                for item in facts
                if item.evidence.model_execution_id in candidates
            }
            best_rate = max(rate for rate in success_rates.values() if rate is not None)
            frontier = [
                model_id
                for model_id, rate in success_rates.items()
                if rate == best_rate
            ]
            decision = "tie" if len(frontier) > 1 else "recommended"
            rationale = (
                "Selected by the highest observed success rate across terminal "
                "requests. Wilson 95% intervals are retained as supporting "
                "evidence and do not gate the observed leader."
            )
        completeness = self._evidence_completeness(
            facts,
            candidates,
            shared,
            excluded,
            excluded_dimensions,
            run,
            evaluation,
        )
        return self._category_result(
            decision,
            completeness,
            candidates,
            excluded,
            shared,
            excluded_dimensions,
            frontier,
            rationale,
            [],
        )

    def _most_cost_efficient(
        self,
        facts: list[_ModelFacts],
        run: EvaluationRun,
        evaluation: EvaluationJob,
    ) -> RecommendationCategory:
        eligible = [
            item
            for item in facts
            if item.evidence.cost.eligible
            and any(_is_quality_dimension(name) for name in item.dimensions)
        ]
        excluded = [
            ExcludedModel(
                model_execution_id=item.evidence.model_execution_id,
                model_name=item.evidence.model_name,
                reason=(
                    item.evidence.cost.reason
                    or "At least one eligible quality metric and complete "
                    "successful-request cost are required."
                ),
            )
            for item in facts
            if item not in eligible
        ]
        groups: dict[str, list[_ModelFacts]] = defaultdict(list)
        for item in eligible:
            groups[item.evidence.cost.currency].append(item)

        currency_groups: list[CurrencyRecommendationGroup] = []
        overall_candidate_ids: list[int] = []
        overall_frontier: list[int] = []
        overall_dimensions: list[str] = []
        all_exclusions: list[ExcludedDimension] = []
        all_tradeoffs: list[str] = []
        group_decisions: list[str] = []
        for currency, group in sorted(groups.items()):
            ids = [item.evidence.model_execution_id for item in group]
            overall_candidate_ids.extend(ids)
            shared, excluded_dimensions, _ = self._shared_dimensions(
                group,
                ids,
                lambda item: {
                    **{
                        name: value
                        for name, value in item.dimensions.items()
                        if _is_quality_dimension(name)
                    },
                    "average_cost_per_successful_request": item.dimensions[
                        "average_cost_per_successful_request"
                    ],
                },
                lambda name: _is_quality_dimension(name)
                or name == "average_cost_per_successful_request",
            )
            for dimension in shared:
                if dimension not in overall_dimensions:
                    overall_dimensions.append(dimension)
            all_exclusions.extend(excluded_dimensions)
            quality_dimensions = [
                name for name in shared if _is_quality_dimension(name)
            ]
            if len(ids) < 2 or not quality_dimensions or not shared.get(
                "average_cost_per_successful_request"
            ):
                group_decision: RecommendationDecision = "insufficient_data"
                group_frontier: list[int] = []
                group_rationale = (
                    f"{currency} group needs at least two models with shared "
                    "eligible quality and cost evidence."
                )
            else:
                group_frontier, group_decision = _pareto_decision(
                    ids,
                    shared,
                    {
                        name: (
                            "lower"
                            if name == "average_cost_per_successful_request"
                            else "higher"
                        )
                        for name in shared
                    },
                )
                overall_frontier.extend(group_frontier)
                group_rationale = _pareto_rationale(
                    f"Most Cost-Efficient ({currency})",
                    group_decision,
                    group_frontier,
                    shared,
                )
            group_tradeoffs = _describe_tradeoffs(
                group_frontier,
                shared,
                group,
            )
            all_tradeoffs.extend(group_tradeoffs)
            group_decisions.append(group_decision)
            currency_groups.append(
                CurrencyRecommendationGroup(
                    currency=currency,
                    status=group_decision,
                    decision_status=group_decision,
                    candidate_model_execution_ids=ids,
                    compared_dimensions=list(shared),
                    trade_offs=group_tradeoffs,
                    rationale=group_rationale,
                )
            )

        if not currency_groups:
            decision: RecommendationDecision = (
                "insufficient_data"
                if facts
                else "not_available"
            )
            rationale = (
                "Cost efficiency requires valid request costs and at least one "
                "eligible quality metric per candidate."
            )
            frontier: list[int] = []
        elif len(currency_groups) > 1:
            decision = "not_available"
            rationale = (
                "Cost-efficiency results are separated by currency. No winner "
                "is selected across currencies, and no conversion is applied."
            )
            frontier = []
        else:
            group = currency_groups[0]
            decision = group.decision_status
            frontier = (
                overall_frontier
                if decision in {"recommended", "tie", "trade_off"}
                else []
            )
            rationale = group.rationale

        completeness = self._evidence_completeness(
            facts,
            overall_candidate_ids,
            {},
            excluded,
            all_exclusions,
            run,
            evaluation,
        )
        if excluded or len(currency_groups) > 1:
            completeness = "partial"
        return self._category_result(
            decision,
            completeness,
            overall_candidate_ids,
            excluded,
            {},
            all_exclusions,
            frontier,
            rationale,
            all_tradeoffs,
            currency_groups=currency_groups,
        )

    def _best_balanced(
        self,
        facts: list[_ModelFacts],
        run: EvaluationRun,
        evaluation: EvaluationJob,
    ) -> RecommendationCategory:
        candidates, excluded = self._candidate_cohort(
            facts,
            lambda item: bool(item.dimensions),
        )
        shared, excluded_dimensions, _ = self._shared_dimensions(
            facts,
            candidates,
            lambda item: item.dimensions,
            lambda _: True,
        )
        if len(candidates) < 2 or not shared:
            decision: RecommendationDecision = "insufficient_data"
            rationale = (
                "Best Balanced requires at least two eligible candidates and "
                "one or more shared recommendation dimensions."
            )
            frontier: list[int] = []
            balanced_regrets: dict[tuple[int, str], float] = {}
        else:
            dimension_regrets = {
                name: _midrank_regrets(
                    {
                        model_id: value.value
                        for model_id, value in values.items()
                    },
                    _dimension_direction(name),
                )
                for name, values in shared.items()
            }
            totals = {
                model_id: max(
                    dimension_regrets[name][model_id]
                    for name in dimension_regrets
                )
                for model_id in candidates
            }
            best = min(totals.values())
            frontier = [
                model_id for model_id, regret in totals.items() if regret == best
            ]
            balanced_regrets = {
                (model_id, dimension): regret
                for dimension, regrets in dimension_regrets.items()
                for model_id, regret in regrets.items()
            }
            decision = "tie" if len(frontier) > 1 else "recommended"
            rationale = (
                "Selected by minimum maximum midrank-normalized regret across "
                "the eligible shared dimensions. Rank normalization is robust "
                "to magnitude outliers but depends on the candidate cohort."
            )
        completeness = self._evidence_completeness(
            facts,
            candidates,
            shared,
            excluded,
            excluded_dimensions,
            run,
            evaluation,
        )
        return self._category_result(
            decision,
            completeness,
            candidates,
            excluded,
            shared,
            excluded_dimensions,
            frontier,
            rationale,
            _describe_tradeoffs(frontier, shared, facts),
            normalized_regrets=balanced_regrets,
        )

    @staticmethod
    def _candidate_cohort(
        facts: list[_ModelFacts],
        predicate: Callable[[_ModelFacts], bool],
    ) -> tuple[list[int], list[ExcludedModel]]:
        candidates = [
            item.evidence.model_execution_id
            for item in facts
            if predicate(item)
        ]
        excluded = [
            ExcludedModel(
                model_execution_id=item.evidence.model_execution_id,
                model_name=item.evidence.model_name,
                reason=_model_no_evidence_reason(item),
            )
            for item in facts
            if item.evidence.model_execution_id not in candidates
        ]
        return candidates, excluded

    @staticmethod
    def _shared_dimensions(
        facts: list[_ModelFacts],
        candidate_ids: list[int],
        selector: Callable[[_ModelFacts], dict[str, _DimensionValue]],
        expected_dimension: Callable[[str], bool],
    ) -> tuple[
        dict[str, dict[int, _DimensionValue]],
        list[ExcludedDimension],
        bool,
    ]:
        by_id = {item.evidence.model_execution_id: item for item in facts}
        selected = {
            model_id: selector(by_id[model_id])
            for model_id in candidate_ids
        }
        names = {
            name for model_values in selected.values() for name in model_values
        }
        selected_metric_names = (
            facts[0].selected_metric_names if facts else ()
        )
        names.update(
            name
            for name in expected_recommendation_dimensions(
                selected_metric_names
            )
            if expected_dimension(name)
        )
        shared: dict[str, dict[int, _DimensionValue]] = {}
        excluded: list[ExcludedDimension] = []
        incomplete = False
        for name in sorted(names):
            present = {
                model_id: model_values[name]
                for model_id, model_values in selected.items()
                if name in model_values
            }
            if len(present) == len(candidate_ids) and candidate_ids:
                shared[name] = present
                continue
            missing_ids = [
                model_id for model_id in candidate_ids if model_id not in present
            ]
            reasons = [
                by_id[model_id].unavailable_reasons.get(name, "Evidence is unavailable.")
                for model_id in missing_ids
            ]
            reason = (
                reasons[0]
                if reasons and all(item == reasons[0] for item in reasons)
                else "Sufficient evidence is not available for every candidate."
            )
            excluded.append(
                ExcludedDimension(
                    dimension=name,
                    reason=reason,
                    model_execution_ids=missing_ids or candidate_ids,
                )
            )
            if any(
                not _is_not_applicable(by_id[model_id], name)
                for model_id in missing_ids
            ):
                incomplete = True
        return shared, excluded, incomplete

    def _evidence_completeness(
        self,
        facts: list[_ModelFacts],
        candidate_ids: list[int],
        shared: dict[str, dict[int, _DimensionValue]],
        excluded_models: list[ExcludedModel],
        excluded_dimensions: list[ExcludedDimension],
        run: EvaluationRun,
        evaluation: EvaluationJob,
    ) -> EvidenceCompleteness:
        if (
            run.status != "completed"
            or evaluation.status != "completed"
            or excluded_models
        ):
            return "partial"
        if any(
            item.evidence.reliability.pending_requests > 0
            for item in facts
            if item.evidence.model_execution_id in candidate_ids
        ):
            return "partial"
        if any(
            item.evidence.quality_metrics
            and any(
                metric.eligible and metric.coverage is not None and metric.coverage < 1
                for metric in item.evidence.quality_metrics
                if metric.metric_name in shared
            )
            for item in facts
            if item.evidence.model_execution_id in candidate_ids
        ):
            return "partial"
        if any(
            not _dimension_is_excluded_only_for_applicability(facts, item)
            for item in excluded_dimensions
        ):
            return "partial"
        return "complete"

    def _category_result(
        self,
        decision: RecommendationDecision,
        completeness: EvidenceCompleteness,
        candidates: list[int],
        excluded_models: list[ExcludedModel],
        shared: dict[str, dict[int, _DimensionValue]],
        excluded_dimensions: list[ExcludedDimension],
        frontier: list[int],
        rationale: str,
        trade_offs: list[str],
        currency_groups: list[CurrencyRecommendationGroup] | None = None,
        normalized_regrets: dict[tuple[int, str], float] | None = None,
    ) -> RecommendationCategory:
        status: RecommendationStatus = (
            "partial"
            if completeness == "partial"
            and decision in {"recommended", "tie", "trade_off"}
            else decision
        )
        evidence = [
            DimensionEvidence(
                dimension=name,
                model_execution_id=model_id,
                value=value.value,
                unit=value.unit,
                sample_count=value.sample_count,
                coverage=value.coverage,
                normalized_regret=(
                    normalized_regrets.get((model_id, name))
                    if normalized_regrets
                    else None
                ),
            )
            for name, values in sorted(shared.items())
            for model_id, value in sorted(values.items())
        ]
        return RecommendationCategory(
            status=status,
            decision_status=decision,
            evidence_completeness=completeness,
            candidate_model_execution_ids=frontier,
            eligible_model_execution_ids=candidates,
            excluded_models=excluded_models,
            compared_dimensions=sorted(shared),
            excluded_dimensions=excluded_dimensions,
            evidence=evidence,
            currency_groups=currency_groups or [],
            trade_offs=trade_offs,
            rationale=rationale,
        )

    @staticmethod
    def _populate_strengths(facts: list[_ModelFacts]) -> None:
        dimension_names = {
            dimension
            for item in facts
            for dimension in item.dimensions
        }
        for dimension in sorted(dimension_names):
            values = {
                item.evidence.model_execution_id: item.dimensions[dimension].value
                for item in facts
                if dimension in item.dimensions
            }
            if len(values) < 2 or len(set(values.values())) < 2:
                continue
            direction = _dimension_direction(dimension)
            best = max(values.values()) if direction == "higher" else min(values.values())
            worst = min(values.values()) if direction == "higher" else max(values.values())
            for item in facts:
                model_id = item.evidence.model_execution_id
                if model_id not in values:
                    continue
                if values[model_id] == best:
                    item.evidence.strengths.append(
                        f"Best observed {dimension}: {values[model_id]:.6g}."
                    )
                if values[model_id] == worst:
                    item.evidence.weaknesses.append(
                        f"Weakest observed {dimension}: {values[model_id]:.6g}."
                    )


def expected_recommendation_dimensions(
    selected_metric_names: tuple[str, ...],
) -> tuple[str, ...]:
    return (
        *selected_metric_names,
        *CLASSIFICATION_METRICS,
        *PERFORMANCE_DIMENSIONS,
    )


def _is_quality_dimension(name: str) -> bool:
    return name in METRIC_NAMES or name in CLASSIFICATION_METRICS


def _dimension_direction(name: str) -> str:
    if name in {"average_latency_ms", "average_cost_per_successful_request"}:
        return "lower"
    return "higher"


def _valid_nonnegative(value: float | None) -> TypeGuard[float]:
    return value is not None and isfinite(value) and value >= 0


def _valid_score(value: float) -> bool:
    return isfinite(value) and 0 <= value <= 1


def _valid_token_count(value: int | None) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _sample_evidence_level(sample_count: int) -> EvidenceLevel:
    if sample_count < LOW_SAMPLE_EVIDENCE_THRESHOLD:
        return "insufficient"
    if sample_count < 20:
        return "low"
    if sample_count < 50:
        return "moderate"
    return "stronger"


def _wilson_interval(
    successes: int,
    sample_count: int,
) -> tuple[float | None, float | None]:
    if sample_count <= 0:
        return None, None
    proportion = successes / sample_count
    z_squared = WILSON_Z_95**2
    denominator = 1 + z_squared / sample_count
    center = (proportion + z_squared / (2 * sample_count)) / denominator
    margin = (
        WILSON_Z_95
        * sqrt(
            proportion * (1 - proportion) / sample_count
            + z_squared / (4 * sample_count**2)
        )
        / denominator
    )
    lower = 0.0 if successes == 0 else max(0.0, center - margin)
    upper = 1.0 if successes == sample_count else min(1.0, center + margin)
    return lower, upper


def _midrank_regrets(
    values: dict[int, float],
    direction: str,
) -> dict[int, float]:
    if not values:
        return {}
    if len(set(values.values())) == 1 or len(values) == 1:
        return {model_id: 0.0 for model_id in values}
    ordered = sorted(
        values.items(),
        key=lambda item: item[1],
        reverse=direction == "higher",
    )
    regrets: dict[int, float] = {}
    position = 1
    while position <= len(ordered):
        end = position
        value = ordered[position - 1][1]
        while end < len(ordered) and ordered[end][1] == value:
            end += 1
        average_rank = (position + end) / 2
        regret = (average_rank - 1) / (len(ordered) - 1)
        for model_id, _ in ordered[position - 1:end]:
            regrets[model_id] = regret
        position = end + 1
    return regrets


def _pareto_decision(
    candidates: list[int],
    dimensions: dict[str, dict[int, _DimensionValue]],
    directions: dict[str, str],
) -> tuple[list[int], RecommendationDecision]:
    if not candidates or not dimensions:
        return [], "insufficient_data"
    frontier = [
        model_id
        for model_id in candidates
        if not any(
            other_id != model_id
            and _dominates(
                other_id,
                model_id,
                dimensions,
                directions,
            )
            for other_id in candidates
        )
    ]
    if len(frontier) == 1:
        return frontier, "recommended"
    vectors = [
        tuple(dimensions[name][model_id].value for name in sorted(dimensions))
        for model_id in frontier
    ]
    if vectors and all(vector == vectors[0] for vector in vectors[1:]):
        return frontier, "tie"
    return frontier, "trade_off"


def _dominates(
    left_id: int,
    right_id: int,
    dimensions: dict[str, dict[int, _DimensionValue]],
    directions: dict[str, str],
) -> bool:
    strictly_better = False
    for name, values in dimensions.items():
        left = values[left_id].value
        right = values[right_id].value
        if directions[name] == "higher":
            if left < right:
                return False
            strictly_better = strictly_better or left > right
        else:
            if left > right:
                return False
            strictly_better = strictly_better or left < right
    return strictly_better


def _pareto_rationale(
    category_name: str,
    decision: RecommendationDecision,
    frontier: list[int],
    dimensions: dict[str, dict[int, _DimensionValue]],
) -> str:
    if decision == "recommended":
        return (
            f"{category_name} has one Pareto-dominant model across the "
            "listed shared dimensions."
        )
    if decision == "tie":
        return (
            f"Eligible models have identical values across the shared "
            f"{category_name.lower()} dimensions."
        )
    if decision == "trade_off":
        return (
            f"No single model dominates the {category_name.lower()} frontier "
            f"({len(frontier)} models); "
            "the candidates have evidence-based trade-offs."
        )
    if not dimensions:
        return f"No comparable dimensions are eligible for {category_name.lower()}."
    return f"Insufficient comparable evidence for {category_name.lower()}."


def _describe_tradeoffs(
    frontier: list[int],
    dimensions: dict[str, dict[int, _DimensionValue]],
    facts: list[_ModelFacts],
) -> list[str]:
    if len(frontier) < 2:
        return []
    names = {
        item.evidence.model_execution_id: item.evidence.model_name
        for item in facts
    }
    leaders_by_dimension: dict[str, list[int]] = {}
    for dimension, values in dimensions.items():
        frontier_values = {
            model_id: values[model_id].value
            for model_id in frontier
            if model_id in values
        }
        if not frontier_values:
            continue
        best = (
            min(frontier_values.values())
            if _dimension_direction(dimension) == "lower"
            else max(frontier_values.values())
        )
        leaders = [
            model_id
            for model_id, value in frontier_values.items()
            if value == best
        ]
        leaders_by_dimension[dimension] = leaders

    descriptions = []
    for dimension, leaders in leaders_by_dimension.items():
        if len(leaders) == 1:
            model_id = leaders[0]
            descriptions.append(
                f"{names.get(model_id, model_id)} leads on {dimension}."
            )
    if not descriptions:
        descriptions.append(
            "Candidates are tied on the reported dimensions or have no "
            "dimension-specific leader."
        )
    return descriptions


def _missing_record_applicability(
    metric_name: str,
    result: ExecutionResult,
    task_type: str | None,
) -> str:
    if metric_name in {"faithfulness", "hallucination_detection"}:
        if _has_context(result.context_snapshot):
            return "applicable"
        return "missing_data" if task_type == "rag" else "not_applicable"
    if metric_name in {"contextual_precision", "contextual_recall"}:
        if not _has_context(result.context_snapshot):
            return "missing_data" if task_type == "rag" else "not_applicable"
        if not _has_reference(result.expected_output_snapshot):
            return "missing_data"
    return "applicable"


def _has_context(context: object) -> bool:
    if isinstance(context, list):
        return any(isinstance(item, str) and item.strip() for item in context)
    if isinstance(context, str):
        return bool(context.strip())
    return False


def _has_reference(reference: str | None) -> bool:
    return reference is not None and bool(reference.strip())


def _is_not_applicable(facts: _ModelFacts, dimension: str) -> bool:
    for evidence in facts.evidence.quality_metrics:
        if (
            evidence.metric_name == dimension
            and evidence.applicable_count == 0
            and evidence.not_applicable_count > 0
        ):
            return True
    if dimension.startswith("classification_"):
        classification = facts.evidence.classification
        if (
            classification.status == "not_applicable"
            or (
                classification.applicable_count == 0
                and dimension.endswith("_binary")
            )
        ):
            return True
    return False


def _dimension_is_excluded_only_for_applicability(
    facts: list[_ModelFacts],
    excluded: ExcludedDimension,
) -> bool:
    by_id = {item.evidence.model_execution_id: item for item in facts}
    return bool(excluded.model_execution_ids) and all(
        _is_not_applicable(by_id[model_id], excluded.dimension)
        for model_id in excluded.model_execution_ids
    )


def _model_no_evidence_reason(facts: _ModelFacts) -> str:
    if facts.unavailable_reasons:
        return next(iter(facts.unavailable_reasons.values()))
    return "No recommendation dimension has sufficient valid evidence."

