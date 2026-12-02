import { useEffect, useRef, useState } from "react";
import { useParams } from "react-router-dom";
import { CheckCircle2, CircleAlert, GitCompareArrows, Layers3, XCircle } from "lucide-react";
import { Link } from "react-router-dom";
import { ApiError, api } from "../api/client";
import type {
  EvaluationOrchestration,
  EvaluationOrchestrationResults,
  ModelComparison,
  RecommendationCategory,
  RecommendationResponse,
} from "../api/types";
import { ModelAggregateSummary } from "../components/ModelAggregateSummary";
import { EmptyState, ErrorState, LoadingState, PageHeader, ProgressBar, ScoreBar, SectionHeading, StatusBadge } from "../components/ui";
import { formatDate } from "../lib/format";

const TERMINAL_ORCHESTRATION_STATUSES = new Set(["completed", "partially_completed", "failed"]);
const TERMINAL_EVALUATION_STATUSES = new Set(["completed", "completed_with_failures", "failed"]);

function metricTitle(metric: string) {
  return metric.replaceAll("_", " ").replace(/\b\w/g, (letter) => letter.toUpperCase());
}

function formatEvidenceValue(value: number | null, unit: string | null) {
  if (value === null) return "Unavailable";
  const formatted = new Intl.NumberFormat(undefined, { maximumSignificantDigits: 5 }).format(value);
  return unit ? `${formatted} ${unit}` : formatted;
}

function RecommendationCard({
  title,
  category,
  recommendation,
}: {
  title: string;
  category: RecommendationCategory;
  recommendation: RecommendationResponse;
}) {
  const modelNames = new Map(
    recommendation.models.map((model) => [model.model_execution_id, model.model_name]),
  );
  const candidates = category.candidate_model_execution_ids.map(
    (id) => modelNames.get(id) ?? `Model execution #${id}`,
  );

  return (
    <article className="recommendation-card">
      <div className="recommendation-card-heading">
        <h3>{title}</h3>
        <StatusBadge status={category.status} />
      </div>
      <div className="recommendation-meta">
        <span>Decision <StatusBadge status={category.decision_status} /></span>
        <span>Evidence sufficiency <StatusBadge status={category.evidence_completeness} /></span>
      </div>
      {candidates.length > 0 ? (
        <div className="recommendation-models">
          <span>Recommended model{candidates.length === 1 ? "" : "s"}</span>
          <strong>{candidates.join(" · ")}</strong>
        </div>
      ) : (
        <div className="recommendation-unavailable">
          <strong>No model recommended</strong>
          <p>{category.rationale}</p>
        </div>
      )}
      {candidates.length > 0 && <p className="recommendation-rationale">{category.rationale}</p>}

      {category.evidence.length > 0 && (
        <div className="recommendation-evidence">
          <strong>Supporting evidence</strong>
          <div className="table-scroll">
            <table className="data-table">
              <thead><tr><th>Metric</th><th>Model</th><th>Value</th><th>Sample</th><th>Coverage</th></tr></thead>
              <tbody>
                {category.evidence.map((item) => (
                  <tr key={`${item.dimension}-${item.model_execution_id}`}>
                    <td>{metricTitle(item.dimension)}</td>
                    <td>{modelNames.get(item.model_execution_id) ?? `Model execution #${item.model_execution_id}`}</td>
                    <td>{formatEvidenceValue(item.value, item.unit)}</td>
                    <td>{item.sample_count}</td>
                    <td>{item.coverage === null ? "Unavailable" : `${(item.coverage * 100).toFixed(1)}%`}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {category.currency_groups.map((group) => (
        <div className="recommendation-currency-group" key={group.currency}>
          <div><strong>{group.currency}</strong><StatusBadge status={group.status} /></div>
          {group.candidate_model_execution_ids.length > 0 && (
            <p>
              Recommended model{group.candidate_model_execution_ids.length === 1 ? "" : "s"}:{" "}
              {group.candidate_model_execution_ids
                .map((id) => modelNames.get(id) ?? `Model execution #${id}`)
                .join(" · ")}
            </p>
          )}
          <p>{group.rationale}</p>
          {group.trade_offs.length > 0 && <ul>{group.trade_offs.map((tradeoff) => <li key={tradeoff}>{tradeoff}</li>)}</ul>}
        </div>
      ))}
      {(category.trade_offs.length > 0 || category.excluded_models.length > 0 || category.excluded_dimensions.length > 0) && (
        <details className="recommendation-details">
          <summary>Trade-offs and exclusions</summary>
          {category.trade_offs.length > 0 && <ul>{category.trade_offs.map((tradeoff) => <li key={tradeoff}>{tradeoff}</li>)}</ul>}
          {category.excluded_models.map((model) => <p key={model.model_execution_id}><strong>{model.model_name} excluded:</strong> {model.reason}</p>)}
          {category.excluded_dimensions.map((dimension) => <p key={dimension.dimension}><strong>{metricTitle(dimension.dimension)} unavailable:</strong> {dimension.reason}</p>)}
        </details>
      )}
    </article>
  );
}

function RecommendationSection({
  recommendation,
  loading,
  error,
  unavailableReason,
  onRetry,
}: {
  recommendation: RecommendationResponse | null;
  loading: boolean;
  error: string | null;
  unavailableReason: string | null;
  onRetry: () => void;
}) {
  const categories: { key: keyof RecommendationResponse["categories"]; title: string }[] = [
    { key: "best_overall", title: "Best Overall" },
    { key: "best_quality", title: "Best Quality" },
    { key: "fastest", title: "Fastest Model" },
    { key: "most_reliable", title: "Most Reliable Model" },
    { key: "most_cost_efficient", title: "Most Cost-Efficient Model" },
    { key: "best_balanced", title: "Best Balanced Model" },
  ];

  return (
    <section className="panel recommendations-panel">
      <SectionHeading
        title="Recommendations"
        detail="Recommendations and evidence are provided by the backend recommendation engine."
      />
      {loading && <LoadingState label="Calculating recommendations from persisted evaluation evidence…" />}
      {unavailableReason && <EmptyState title="Recommendations unavailable" description={unavailableReason} icon={CircleAlert} />}
      {error && <ErrorState message={error} onRetry={onRetry} />}
      {recommendation && (
        <>
          <div className="recommendation-summary">
            <span>Overall status <StatusBadge status={recommendation.status} /></span>
            <span>Evidence sufficiency <StatusBadge status={recommendation.evidence_completeness} /></span>
            <span>Methodology {recommendation.methodology_version}</span>
          </div>
          {recommendation.warnings.length > 0 && (
            <div className="recommendation-warnings">
              <strong>Evidence warnings</strong>
              <ul>{recommendation.warnings.map((warning) => <li key={warning}>{warning}</li>)}</ul>
            </div>
          )}
          <div className="recommendation-grid">
            {categories.map(({ key, title }) => (
              <RecommendationCard
                key={key}
                title={title}
                category={recommendation.categories[key]}
                recommendation={recommendation}
              />
            ))}
          </div>
        </>
      )}
    </section>
  );
}

function WorkflowProgress({ workflow }: { workflow: EvaluationOrchestration }) {
  const progress = workflow.progress;
  return (
    <section className="panel results-live-progress">
      <div className="recommendation-card-heading">
        <div><div className="eyebrow">WORKFLOW PROGRESS</div><h2>Evaluation is in progress</h2></div>
        <StatusBadge status={workflow.status} />
      </div>
      <p className="page-description">Recommendations will be requested after the evaluation reaches a terminal state.</p>
      <ProgressBar value={progress.overall_progress_percent} label="Overall" />
      <div className="phase-progress-grid">
        <ProgressBar value={progress.execution_progress_percent} label="Model execution" />
        <ProgressBar value={progress.evaluation_progress_percent} tone="green" label="Response evaluation" />
      </div>
      <div className="recommendation-progress-stats">
        <span>{progress.completed_models} / {progress.total_models} models completed</span>
        <span>{progress.completed_execution_cases} / {progress.total_execution_cases} responses generated</span>
        <span>{progress.completed_evaluation_responses} / {progress.total_evaluation_responses} responses evaluated</span>
        <span>Auto-refreshing every 2.5 seconds</span>
      </div>
      {workflow.error_message && <ErrorState message={workflow.error_message} />}
    </section>
  );
}

function bestNames(comparison: EvaluationOrchestrationResults["comparison"], metric: string) {
  if (!comparison) return "No scored responses";
  const winnerIds = comparison?.best_by_metric[metric]?.model_execution_ids ?? [];
  if (!winnerIds.length) return "No scored responses";
  return comparison.models
    .filter((model) => winnerIds.includes(model.model_execution_id))
    .map((model) => model.model_name)
    .join(" · ");
}

function ModelResultCard({ model, comparison }: { model: ModelComparison; comparison: EvaluationOrchestrationResults["comparison"] }) {
  return (
    <article className="result-model-card">
      <div className="result-model-head"><span className="result-model-icon"><Layers3 size={18} /></span><div><strong>{model.model_name}</strong><small>{model.model_identifier}</small></div></div>
      <div className="result-score-list">
        {Object.entries(model.metrics).map(([metric, stats]) => (
          <div className="result-score-row" key={metric}><div><span>{metricTitle(metric)}</span><small>{stats.scored_responses} scored · {stats.not_applicable_results} N/A · {stats.missing_data_results} missing · {stats.failed_results} failed</small></div><ScoreBar score={stats.average_score} /></div>
        ))}
        {Object.keys(model.metrics).length === 0 && <span className="muted-copy">No metric data returned.</span>}
      </div>
      <ModelAggregateSummary aggregate={model.aggregates} />
      <div className="result-model-footer"><span><CheckCircle2 size={14} /> {model.successful_generations} successful</span><span><XCircle size={14} /> {model.failed_generations} generation failures</span><span><CircleAlert size={14} /> {model.response_evaluations.failed} evaluation failures</span></div>
      <div className="result-model-winners">{Object.keys(comparison?.best_by_metric ?? {}).filter((metric) => comparison?.best_by_metric[metric]?.model_execution_ids.includes(model.model_execution_id)).map((metric) => <span className="winner-tag" key={metric}>Top {metricTitle(metric)}</span>)}</div>
    </article>
  );
}

export function EvaluationResultsPage() {
  const { orchestrationId: rawId } = useParams();
  const orchestrationId = Number(rawId);
  const [workflow, setWorkflow] = useState<EvaluationOrchestration | null>(null);
  const [data, setData] = useState<EvaluationOrchestrationResults | null>(null);
  const [recommendation, setRecommendation] = useState<RecommendationResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [recommendationLoading, setRecommendationLoading] = useState(false);
  const [recommendationError, setRecommendationError] = useState<string | null>(null);
  const [recommendationUnavailable, setRecommendationUnavailable] = useState<string | null>(null);
  const [retryKey, setRetryKey] = useState(0);
  const requestedEvaluationId = useRef<number | null>(null);
  const recommendationRouteId = useRef<number | null>(null);

  useEffect(() => {
    if (recommendationRouteId.current !== orchestrationId) {
      recommendationRouteId.current = orchestrationId;
      requestedEvaluationId.current = null;
    }
    if (!Number.isInteger(orchestrationId) || orchestrationId < 1) return;
    let active = true;
    let timeout: number | undefined;

    const poll = async () => {
      try {
        const nextWorkflow = await api.getOrchestration(orchestrationId);
        if (!active) return;
        setWorkflow(nextWorkflow);
        setError(null);
        if (!TERMINAL_ORCHESTRATION_STATUSES.has(nextWorkflow.status)) {
          setLoading(false);
          timeout = window.setTimeout(poll, 2500);
          return;
        }

        setLoading(true);
        const nextData = await api.getOrchestrationResults(orchestrationId);
        if (!active) return;
        setData(nextData);
        setWorkflow(nextData.orchestration);
        setLoading(false);

        const job = nextData.evaluation_job;
        if (!job) {
          setRecommendationLoading(false);
          setRecommendationUnavailable(
            nextWorkflow.error_code === "no_successful_responses"
              ? "No model responses succeeded, so no evaluation job or recommendation evidence was created."
              : "This workflow did not create an evaluation job, so recommendations are unavailable.",
          );
          return;
        }
        if (!TERMINAL_EVALUATION_STATUSES.has(job.status)) {
          setRecommendationLoading(true);
          timeout = window.setTimeout(poll, 2500);
          return;
        }
        if (requestedEvaluationId.current === job.id) return;
        requestedEvaluationId.current = job.id;
        setRecommendationLoading(true);
        setRecommendationUnavailable(null);
        setRecommendationError(null);
        try {
          const nextRecommendation = await api.getRecommendations(job.id);
          if (!active) return;
          if (nextRecommendation.evaluation_id !== job.id) {
            throw new Error("The recommendation response did not match this evaluation job.");
          }
          setRecommendation(nextRecommendation);
        } catch (reason) {
          if (!active) return;
          const message = reason instanceof ApiError && reason.status === 409
            ? "Recommendations are not ready because this evaluation is still finishing."
            : reason instanceof ApiError && reason.status === 404
              ? "No recommendation data was found for this evaluation job."
              : reason instanceof Error
                ? reason.message
                : "Recommendations could not be loaded.";
          setRecommendationError(message);
        } finally {
          if (active) setRecommendationLoading(false);
        }
      } catch (reason) {
        if (!active) return;
        if (reason instanceof ApiError && reason.status === 409) {
          setError(null);
          setLoading(false);
          timeout = window.setTimeout(poll, 2500);
          return;
        }
        setError(reason instanceof Error ? reason.message : "Unable to load evaluation results.");
        setLoading(false);
        timeout = window.setTimeout(poll, 5000);
      }
    };

    setWorkflow(null);
    setData(null);
    setRecommendation(null);
    setRecommendationError(null);
    setRecommendationUnavailable(null);
    setRecommendationLoading(false);
    setError(null);
    setLoading(true);
    void poll();
    return () => {
      active = false;
      if (timeout !== undefined) window.clearTimeout(timeout);
    };
  }, [orchestrationId, retryKey]);

  async function retryRecommendations() {
    const evaluationId = data?.evaluation_job?.id;
    if (!evaluationId) return;
    requestedEvaluationId.current = evaluationId;
    setRecommendationLoading(true);
    setRecommendationError(null);
    setRecommendationUnavailable(null);
    try {
      const nextRecommendation = await api.getRecommendations(evaluationId);
      if (nextRecommendation.evaluation_id !== evaluationId) {
        throw new Error("The recommendation response did not match this evaluation job.");
      }
      setRecommendation(nextRecommendation);
    } catch (reason) {
      const message = reason instanceof ApiError && reason.status === 409
        ? "Recommendations are not ready because this evaluation is still finishing."
        : reason instanceof ApiError && reason.status === 404
          ? "No recommendation data was found for this evaluation job."
          : reason instanceof Error
            ? reason.message
            : "Recommendations could not be loaded.";
      setRecommendationError(message);
    } finally {
      setRecommendationLoading(false);
    }
  }

  if (!Number.isInteger(orchestrationId) || orchestrationId < 1) return <ErrorState message="That results URL is invalid." />;
  if (!data) {
    return (
      <>
        <PageHeader eyebrow={`RESULTS · WORKFLOW #${orchestrationId}`} title="Evaluation results" description="Waiting for the evaluation workflow to finish." />
        {workflow && !TERMINAL_ORCHESTRATION_STATUSES.has(workflow.status) && <WorkflowProgress workflow={workflow} />}
        {loading && !workflow && <LoadingState label="Loading evaluation workflow…" />}
        {error && <ErrorState message={error} onRetry={() => setRetryKey((value) => value + 1)} />}
      </>
    );
  }

  const comparison = data.comparison;
  const executions = data.evaluation_run.model_executions ?? [];
  const totals = comparison?.totals;
  const summaryCards = [
    { label: "Successful generations", value: totals?.successful_generations ?? data.evaluation_run.completed_executions - data.evaluation_run.failed_executions, icon: CheckCircle2, tone: "green" },
    { label: "Failed generations", value: totals?.failed_generations ?? data.evaluation_run.failed_executions, icon: XCircle, tone: "amber" },
    { label: "Evaluation failures", value: data.evaluation_job?.failed_responses ?? comparison?.models.reduce((sum, model) => sum + model.response_evaluations.failed, 0) ?? 0, icon: CircleAlert, tone: "blue" },
    { label: "Skipped metrics", value: totals?.skipped_metric_results ?? 0, icon: CircleAlert, tone: "violet" },
    { label: "Not applicable metrics", value: totals?.not_applicable_metric_results ?? 0, icon: CircleAlert, tone: "blue" },
    { label: "Metrics missing data", value: totals?.missing_data_metric_results ?? 0, icon: CircleAlert, tone: "amber" },
    { label: "Failed metric results", value: totals?.failed_metric_results ?? 0, icon: XCircle, tone: "amber" },
  ] as const;

  return (
    <>
      <PageHeader eyebrow={`RESULTS · WORKFLOW #${data.orchestration.id}`} title="Evaluation results" description={`Run #${data.evaluation_run.id} · Completed ${formatDate(data.orchestration.completed_at)}`} action={data.comparison ? <Link className="button button-primary" to={`/comparisons/${data.orchestration.id}`}><GitCompareArrows size={16} /> Explore comparison</Link> : undefined} />
      <div className="results-status-banner"><StatusBadge status={data.orchestration.status} /><span>Run #{data.evaluation_run.id}</span><span>·</span><span>{data.evaluation_run.total_test_cases} test cases</span><span>·</span><span>{data.evaluation_run.total_models} models</span>{data.orchestration.error_message && <span className="result-error-copy">{data.orchestration.error_message}</span>}</div>
      <section className="results-summary-grid">
        {summaryCards.map(({ label, value, icon: Icon, tone }) => <article className="result-summary-card" key={label}><span className={`summary-icon summary-${tone}`}><Icon size={18} /></span><span>{label}</span><strong>{value}</strong></article>)}
      </section>

      <RecommendationSection
        recommendation={recommendation}
        loading={recommendationLoading}
        error={recommendationError}
        unavailableReason={recommendationUnavailable}
        onRetry={retryRecommendations}
      />

      <section className="panel results-models-panel">
        <SectionHeading title="Per-model performance" detail="Metric averages include only completed metric results with scores. No combined winner is calculated." />
        {!comparison || comparison.models.length === 0 ? <EmptyState title="No comparison scores available" description="The workflow finished without any persisted score data. Review model execution and evaluation statuses below." icon={GitCompareArrows} /> : (
          <>
            <div className="metric-winner-strip">{Object.keys(comparison.best_by_metric).map((metric) => <div className="metric-winner-card" key={metric}><span>BEST {metricTitle(metric).toUpperCase()}</span><strong>{bestNames(comparison, metric)}</strong><small>{comparison.best_by_metric[metric]?.score === null || comparison.best_by_metric[metric]?.score === undefined ? "No scored responses" : `Score ${comparison.best_by_metric[metric].score?.toFixed(3)}`}</small></div>)}</div>
            <div className="result-model-grid">{comparison.models.map((model) => <ModelResultCard model={model} comparison={comparison} key={model.model_execution_id} />)}</div>
          </>
        )}
      </section>

      <section className="panel result-executions-panel">
        <SectionHeading title="Model executions" detail="Generation progress and status for each configured model." />
        {executions.length === 0 ? <EmptyState title="No execution records" description="This run did not return model execution records." icon={Layers3} /> : <div className="table-scroll"><table className="data-table"><thead><tr><th>Model</th><th>Provider</th><th>Status</th><th>Responses</th><th>Failures</th><th>Finished</th></tr></thead><tbody>{executions.map((execution) => <tr key={execution.id}><td><span className="row-primary">{execution.model_name_snapshot}</span><span className="row-secondary">{execution.model_identifier_snapshot}</span></td><td>{execution.provider_snapshot}</td><td><StatusBadge status={execution.status} /></td><td>{execution.completed_executions} / {execution.total_test_cases}</td><td>{execution.failed_executions}</td><td>{formatDate(execution.completed_at)}</td></tr>)}</tbody></table></div>}
      </section>
    </>
  );
}
