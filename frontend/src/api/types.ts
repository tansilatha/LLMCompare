export interface Project {
  id: number;
  name: string;
  description: string | null;
  created_at: string;
  updated_at: string;
}

export interface Dataset {
  id: number;
  project_id: number;
  name: string;
  original_filename: string;
  test_case_count: number;
  task_type: string | null;
  positive_label: string | null;
  uploaded_at: string;
}

export interface TestCase {
  id: number;
  dataset_id: number;
  input: string;
  expected_output: string | null;
  expected_label: string | null;
  label_category: string | null;
  context: string[] | null;
  created_at: string;
}

export interface ModelConfig {
  id: number;
  project_id: number;
  name: string;
  provider: string;
  model_identifier: string;
  api_base_url: string | null;
  api_key_configured: boolean;
  input_token_price: number | null;
  output_token_price: number | null;
  currency: string;
  parameters: Record<string, unknown>;
  created_at: string;
  updated_at: string;
}

export interface ModelConfigInput {
  name: string;
  provider: string;
  model_identifier: string;
  api_base_url: string | null;
  input_token_price: number | null;
  output_token_price: number | null;
  currency: string;
  api_key?: string;
  parameters: Record<string, unknown>;
}

export interface ModelConnectionDraftInput {
  provider: string;
  model_identifier: string;
  api_base_url: string | null;
  api_key?: string;
  parameters: Record<string, unknown>;
}

export interface ModelConnectionDraftResponse {
  success: true;
  model_identifier: string;
  duration_ms: number;
}

export type RunStatus =
  | "pending"
  | "running"
  | "completed"
  | "completed_with_failures"
  | "failed";

export interface ModelExecution {
  id: number;
  evaluation_run_id: number;
  model_config_id: number | null;
  model_config_id_snapshot: number;
  model_name_snapshot: string;
  provider_snapshot: string;
  model_identifier_snapshot: string;
  pricing_source_snapshot: string | null;
  pricing_snapshot: Record<string, string | null> | null;
  status: RunStatus;
  total_test_cases: number;
  completed_executions: number;
  failed_executions: number;
  created_at: string;
  started_at: string | null;
  completed_at: string | null;
}

export interface EvaluationRun {
  id: number;
  project_id: number;
  dataset_id: number;
  metric_names: string[] | null;
  status: RunStatus;
  total_test_cases: number;
  total_models: number;
  total_executions: number;
  completed_executions: number;
  failed_executions: number;
  created_at: string;
  started_at: string | null;
  completed_at: string | null;
  model_executions?: ModelExecution[];
}

export interface EvaluationMetric {
  name: string;
  label: string;
  description: string;
}

export type EvaluationJobStatus = RunStatus;

export interface EvaluationJob {
  id: number;
  evaluation_run_id: number;
  status: EvaluationJobStatus;
  total_responses: number;
  processed_responses: number;
  failed_responses: number;
  created_at: string;
  started_at: string | null;
  completed_at: string | null;
}

export interface EvaluationMetricAggregate {
  metric_name: string;
  average_score: number | null;
  scored_responses: number;
  skipped_responses: number;
  not_applicable_responses: number;
  missing_data_responses: number;
  failed_responses: number;
  pending_responses: number;
}

export interface EvaluationSummaryResponse {
  evaluation_id: number;
  metrics: EvaluationMetricAggregate[];
}

export type DashboardActivityType =
  | "project_created"
  | "dataset_uploaded"
  | "model_configured"
  | "evaluation_queued"
  | "evaluation_started"
  | "evaluation_completed"
  | "evaluation_partially_completed"
  | "evaluation_failed";

export interface DashboardOverview {
  total_projects: number;
  total_datasets: number;
  total_configured_models: number;
  total_evaluation_runs: number;
  completed_evaluations: number;
  partially_completed_evaluations: number;
  running_evaluations: number;
  pending_evaluations: number;
  failed_evaluations: number;
}

export interface DashboardMetricOverview {
  metric_name: string;
  average_score: number | null;
  scored_results: number;
  skipped_results: number;
  failed_results: number;
  pending_results: number;
  missing_score_results: number;
}

export interface DashboardActivityTrend {
  date: string;
  total_runs: number;
  completed_runs: number;
  partially_completed_runs: number;
  running_runs: number;
  pending_runs: number;
  failed_runs: number;
}

export interface DashboardMetricTrend {
  date: string;
  metric_name: string;
  average_score: number;
  scored_results: number;
}

export interface DashboardRecentEvaluation {
  run_id: number;
  project_id: number;
  project_name: string;
  dataset_id: number;
  dataset_name: string;
  model_names: string[];
  run_status: RunStatus;
  evaluation_id: number | null;
  evaluation_status: EvaluationJobStatus | null;
  orchestration_id: number | null;
  created_at: string;
  completed_at: string | null;
}

export interface DashboardActivity {
  activity_type: DashboardActivityType;
  title: string;
  description: string;
  timestamp: string;
  project_id: number | null;
  run_id: number | null;
  orchestration_id: number | null;
}

export interface DashboardLatestComparison {
  evaluation_id: number;
  project_name: string;
  dataset_name: string;
  completed_at: string;
  total_test_cases: number;
  comparison: ModelComparisonResponse;
}

export interface DashboardInsightsResponse {
  generated_at: string;
  trend_window_days: number;
  overview: DashboardOverview;
  metrics: DashboardMetricOverview[];
  evaluation_activity: DashboardActivityTrend[];
  metric_trends: DashboardMetricTrend[];
  recent_evaluations: DashboardRecentEvaluation[];
  latest_comparison: DashboardLatestComparison | null;
  recent_activity: DashboardActivity[];
}

export type OrchestrationStatus =
  | "pending"
  | "running"
  | "evaluation_running"
  | "completed"
  | "partially_completed"
  | "failed";

export type OrchestrationStage =
  | "pending"
  | "execution"
  | "evaluation"
  | "completed"
  | "failed";

export interface OrchestrationProgress {
  total_models: number;
  completed_models: number;
  failed_models: number;
  total_execution_cases: number;
  completed_execution_cases: number;
  failed_execution_cases: number;
  execution_progress_percent: number;
  total_evaluation_responses: number;
  completed_evaluation_responses: number;
  failed_evaluation_responses: number;
  failed_metrics: number;
  evaluation_progress_percent: number;
  overall_progress_percent: number;
}

export interface EvaluationOrchestration {
  id: number;
  evaluation_run_id: number;
  evaluation_job_id: number | null;
  status: OrchestrationStatus;
  current_stage: OrchestrationStage;
  error_code: string | null;
  error_message: string | null;
  created_at: string;
  started_at: string | null;
  completed_at: string | null;
  progress: OrchestrationProgress;
}

export interface MetricComparisonStats {
  average_score: number | null;
  scored_responses: number;
  skipped_results: number;
  not_applicable_results: number;
  missing_data_results: number;
  failed_results: number;
  pending_or_missing_results: number;
}

export type MetricAvailabilityStatus =
  | "available"
  | "not_applicable"
  | "missing_data";

export type CostAvailabilityStatus =
  | "available"
  | "free"
  | "not_applicable"
  | "missing_data";

export interface ModelMetricAggregates {
  classification_status: MetricAvailabilityStatus;
  classification_reason: string | null;
  classification_accuracy: number | null;
  classification_precision: Record<string, number | null> | null;
  classification_recall: Record<string, number | null> | null;
  classification_f1: Record<string, number | null> | null;
  classification_labels: string[] | null;
  classification_confusion_columns: (string | null)[] | null;
  classification_confusion_matrix: number[][] | null;
  classification_total_predictions: number;
  classification_valid_predictions: number;
  classification_invalid_predictions: number;
  execution_status: MetricAvailabilityStatus;
  execution_reason: string | null;
  successful_requests: number;
  failed_requests: number;
  pending_requests: number;
  success_rate: number | null;
  failure_rate: number | null;
  average_latency_status: MetricAvailabilityStatus;
  total_latency_status: MetricAvailabilityStatus;
  latency_reason: string | null;
  average_latency_ms: number | null;
  total_latency_ms: number | null;
  token_usage_status: MetricAvailabilityStatus;
  token_usage_reason: string | null;
  prompt_tokens: number | null;
  completion_tokens: number | null;
  total_tokens: number | null;
  cached_input_tokens: number | null;
  cache_creation_input_tokens: number | null;
  reasoning_tokens: number | null;
  cost_status: CostAvailabilityStatus;
  cost_reason: string | null;
  input_cost_status: CostAvailabilityStatus;
  output_cost_status: CostAvailabilityStatus;
  input_cost: number | null;
  output_cost: number | null;
  cached_input_cost: number | null;
  cache_creation_input_cost: number | null;
  reasoning_cost: number | null;
  total_cost: number | null;
  average_successful_cost_status: CostAvailabilityStatus;
  average_successful_cost_reason: string | null;
  average_cost_per_successful_request: number | null;
  currency: string;
}

export interface EvaluationCostTotal {
  currency: string;
  status: CostAvailabilityStatus;
  total_cost: number | null;
  model_count: number;
}

export interface MetricWinner {
  model_execution_ids: number[];
  score: number | null;
}

export interface ModelComparison {
  model_execution_id: number;
  model_config_id_snapshot: number;
  model_name: string;
  model_identifier: string;
  planned_test_cases: number;
  successful_generations: number;
  failed_generations: number;
  pending_generations: number;
  responses_in_job: number;
  responses_with_scores: number;
  response_evaluations: {
    total: number;
    completed: number;
    partial: number;
    failed: number;
    pending: number;
  };
  metrics: Record<string, MetricComparisonStats>;
  aggregates: ModelMetricAggregates | null;
}

export interface ModelComparisonResponse {
  evaluation_id: number;
  evaluation_run_id: number;
  evaluation_status: EvaluationJobStatus;
  comparison_status: "ready" | "partial" | "no_scores";
  totals: {
    planned_model_responses: number;
    successful_generations: number;
    failed_generations: number;
    pending_generations: number;
    responses_in_job: number;
    responses_with_scores: number;
    scored_metric_results: number;
    skipped_metric_results: number;
    not_applicable_metric_results: number;
    missing_data_metric_results: number;
    failed_metric_results: number;
    pending_or_missing_metric_results: number;
  };
  models: ModelComparison[];
  evaluation_costs: EvaluationCostTotal[];
  best_by_metric: Record<string, MetricWinner>;
  overall_winner: null;
}

export interface TestCaseMetricResult {
  metric_name: string;
  status:
    | "completed"
    | "skipped"
    | "not_applicable"
    | "missing_data"
    | "failed"
    | "pending"
    | "not_evaluated";
  score: number | null;
  reason: string | null;
  error_code: string | null;
  error_message: string | null;
}

export interface TestCaseModelResult {
  model_execution_id: number;
  model_config_id_snapshot: number;
  model_name: string;
  model_identifier: string;
  execution_result_id: number | null;
  execution_status: "pending" | "running" | "succeeded" | "failed" | "missing";
  actual_output: string | null;
  error_code: string | null;
  error_message: string | null;
  input_cost: number | null;
  output_cost: number | null;
  provider_reported_cost: number | null;
  request_cost: number | null;
  cost_currency: string | null;
  cost_status: CostAvailabilityStatus;
  cost_reason: string | null;
  cost_source: string | null;
  response_evaluation_status: string | null;
  metrics: TestCaseMetricResult[];
}

export interface TestCaseComparison {
  test_case_id: number;
  input: string | null;
  expected_output: string | null;
  models: TestCaseModelResult[];
  best_by_metric: Record<string, MetricWinner>;
}

export interface TestCaseComparisonPage {
  evaluation_id: number;
  evaluation_run_id: number;
  metric_name: string | null;
  total_test_cases: number;
  limit: number;
  offset: number;
  items: TestCaseComparison[];
}

export interface EvaluationOrchestrationResults {
  orchestration: EvaluationOrchestration;
  evaluation_run: EvaluationRun;
  evaluation_job: EvaluationJob | null;
  comparison: ModelComparisonResponse | null;
}

export type RecommendationStatus =
  | "recommended"
  | "tie"
  | "trade_off"
  | "partial"
  | "insufficient_data"
  | "not_available";

export type RecommendationDecision =
  | "recommended"
  | "tie"
  | "trade_off"
  | "insufficient_data"
  | "not_available";

export interface RecommendationDimensionEvidence {
  dimension: string;
  model_execution_id: number;
  value: number | null;
  unit: string | null;
  sample_count: number;
  coverage: number | null;
  normalized_regret: number | null;
}

export interface RecommendationCurrencyGroup {
  currency: string;
  status: RecommendationStatus;
  decision_status: RecommendationDecision;
  candidate_model_execution_ids: number[];
  compared_dimensions: string[];
  trade_offs: string[];
  rationale: string;
}

export interface RecommendationExcludedModel {
  model_execution_id: number;
  model_name: string;
  reason: string;
}

export interface RecommendationExcludedDimension {
  dimension: string;
  reason: string;
  model_execution_ids: number[];
}

export interface RecommendationCategory {
  status: RecommendationStatus;
  decision_status: RecommendationDecision;
  evidence_completeness: "complete" | "partial";
  candidate_model_execution_ids: number[];
  eligible_model_execution_ids: number[];
  excluded_models: RecommendationExcludedModel[];
  compared_dimensions: string[];
  excluded_dimensions: RecommendationExcludedDimension[];
  evidence: RecommendationDimensionEvidence[];
  currency_groups: RecommendationCurrencyGroup[];
  trade_offs: string[];
  rationale: string;
}

export interface RecommendationMetricEvidence {
  metric_name: string;
  average_score: number | null;
  scored_count: number;
  applicable_count: number;
  coverage: number | null;
  not_applicable_count: number;
  missing_data_count: number;
  failed_count: number;
  pending_count: number;
  skipped_count: number;
  eligible: boolean;
  evidence_level: "insufficient" | "low" | "moderate" | "stronger";
  reason: string | null;
}

export interface RecommendationClassificationEvidence {
  status: MetricAvailabilityStatus;
  reason: string | null;
  accuracy: number | null;
  precision: Record<string, number | null> | null;
  recall: Record<string, number | null> | null;
  f1: Record<string, number | null> | null;
  labels: string[] | null;
  confusion_columns: (string | null)[] | null;
  confusion_matrix: number[][] | null;
  total_predictions: number;
  valid_predictions: number;
  invalid_predictions: number;
  applicable_count: number;
  coverage: number | null;
}

export interface RecommendationReliabilityEvidence {
  successful_requests: number;
  failed_requests: number;
  pending_requests: number;
  sample_count: number;
  success_rate: number | null;
  failure_rate: number | null;
  wilson_95_lower: number | null;
  wilson_95_upper: number | null;
  eligible: boolean;
  evidence_level: "insufficient" | "low" | "moderate" | "stronger";
  reason: string | null;
}

export interface RecommendationPerformanceEvidence {
  average_latency_ms: number | null;
  total_latency_ms: number | null;
  latency_sample_count: number;
  prompt_tokens: number | null;
  completion_tokens: number | null;
  total_tokens: number | null;
  latency_eligible: boolean;
  token_usage_status: string;
  evidence_level: "insufficient" | "low" | "moderate" | "stronger";
  reason: string | null;
}

export interface RecommendationCostEvidence {
  currency: string;
  cost_status: string;
  total_cost: number | null;
  average_cost_per_successful_request: number | null;
  successful_requests_with_cost: number;
  successful_requests_missing_cost: number;
  all_requests_with_cost: number;
  all_requests_missing_cost: number;
  coverage: number | null;
  eligible: boolean;
  reason: string | null;
}

export interface ModelRecommendationEvidence {
  model_execution_id: number;
  model_name: string;
  model_identifier: string;
  planned_requests: number;
  quality_metrics: RecommendationMetricEvidence[];
  classification: RecommendationClassificationEvidence;
  reliability: RecommendationReliabilityEvidence;
  performance: RecommendationPerformanceEvidence;
  cost: RecommendationCostEvidence;
  strengths: string[];
  weaknesses: string[];
}

export interface RecommendationResponse {
  evaluation_id: number;
  evaluation_run_id: number;
  methodology_version: string;
  status: RecommendationStatus;
  decision_status: RecommendationDecision;
  evidence_completeness: "complete" | "partial";
  categories: {
    best_overall: RecommendationCategory;
    best_quality: RecommendationCategory;
    fastest: RecommendationCategory;
    most_reliable: RecommendationCategory;
    most_cost_efficient: RecommendationCategory;
    best_balanced: RecommendationCategory;
  };
  models: ModelRecommendationEvidence[];
  warnings: string[];
}

export interface ModelConnectionResponse {
  success: true;
  model_config_id: number;
  model_identifier: string;
  model: string | null;
  content: string | null;
  input_tokens: number | null;
  output_tokens: number | null;
  total_tokens: number | null;
  finish_reason: string | null;
  duration_ms: number;
}
