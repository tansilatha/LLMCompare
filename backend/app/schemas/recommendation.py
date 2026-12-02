from typing import Literal

from pydantic import BaseModel, Field

RecommendationStatus = Literal[
    "recommended",
    "tie",
    "trade_off",
    "partial",
    "insufficient_data",
    "not_available",
]
RecommendationDecision = Literal[
    "recommended",
    "tie",
    "trade_off",
    "insufficient_data",
    "not_available",
]
EvidenceCompleteness = Literal["complete", "partial"]
EvidenceLevel = Literal["insufficient", "low", "moderate", "stronger"]
MetricAvailability = Literal["available", "not_applicable", "missing_data"]


class MetricEvidence(BaseModel):
    metric_name: str
    average_score: float | None
    scored_count: int
    applicable_count: int
    coverage: float | None
    not_applicable_count: int
    missing_data_count: int
    failed_count: int
    pending_count: int
    skipped_count: int
    eligible: bool
    evidence_level: EvidenceLevel
    reason: str | None


class ReliabilityEvidence(BaseModel):
    successful_requests: int
    failed_requests: int
    pending_requests: int
    sample_count: int
    success_rate: float | None
    failure_rate: float | None
    wilson_95_lower: float | None
    wilson_95_upper: float | None
    eligible: bool
    evidence_level: EvidenceLevel
    reason: str | None


class PerformanceEvidence(BaseModel):
    average_latency_ms: float | None
    total_latency_ms: float | None
    latency_sample_count: int
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    latency_eligible: bool
    token_usage_status: str
    evidence_level: EvidenceLevel
    reason: str | None


class CostEvidence(BaseModel):
    currency: str
    cost_status: str
    total_cost: float | None
    average_cost_per_successful_request: float | None
    successful_requests_with_cost: int
    successful_requests_missing_cost: int
    all_requests_with_cost: int
    all_requests_missing_cost: int
    coverage: float | None
    eligible: bool
    reason: str | None


class ClassificationEvidence(BaseModel):
    status: MetricAvailability
    reason: str | None
    accuracy: float | None
    precision: dict[str, float | None] | None
    recall: dict[str, float | None] | None
    f1: dict[str, float | None] | None
    labels: list[str] | None
    confusion_columns: list[str | None] | None
    confusion_matrix: list[list[int]] | None
    total_predictions: int
    valid_predictions: int
    invalid_predictions: int
    applicable_count: int
    coverage: float | None


class ModelRecommendationEvidence(BaseModel):
    model_execution_id: int
    model_name: str
    model_identifier: str
    planned_requests: int
    quality_metrics: list[MetricEvidence]
    classification: ClassificationEvidence
    reliability: ReliabilityEvidence
    performance: PerformanceEvidence
    cost: CostEvidence
    strengths: list[str]
    weaknesses: list[str]


class ExcludedModel(BaseModel):
    model_execution_id: int
    model_name: str
    reason: str


class ExcludedDimension(BaseModel):
    dimension: str
    reason: str
    model_execution_ids: list[int]


class DimensionEvidence(BaseModel):
    dimension: str
    model_execution_id: int
    value: float | None
    unit: str | None
    sample_count: int
    coverage: float | None
    normalized_regret: float | None = None


class CurrencyRecommendationGroup(BaseModel):
    currency: str
    status: RecommendationStatus
    decision_status: RecommendationDecision
    candidate_model_execution_ids: list[int]
    compared_dimensions: list[str]
    trade_offs: list[str]
    rationale: str


class RecommendationCategory(BaseModel):
    status: RecommendationStatus
    decision_status: RecommendationDecision
    evidence_completeness: EvidenceCompleteness
    candidate_model_execution_ids: list[int]
    eligible_model_execution_ids: list[int]
    excluded_models: list[ExcludedModel]
    compared_dimensions: list[str]
    excluded_dimensions: list[ExcludedDimension]
    evidence: list[DimensionEvidence]
    currency_groups: list[CurrencyRecommendationGroup] = Field(
        default_factory=list
    )
    trade_offs: list[str]
    rationale: str


class RecommendationCategories(BaseModel):
    best_overall: RecommendationCategory
    best_quality: RecommendationCategory
    fastest: RecommendationCategory
    most_reliable: RecommendationCategory
    most_cost_efficient: RecommendationCategory
    best_balanced: RecommendationCategory


class RecommendationResponse(BaseModel):
    evaluation_id: int
    evaluation_run_id: int
    methodology_version: str
    status: RecommendationStatus
    decision_status: RecommendationDecision
    evidence_completeness: EvidenceCompleteness
    categories: RecommendationCategories
    models: list[ModelRecommendationEvidence]
    warnings: list[str]
