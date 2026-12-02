import {
  Activity,
  AlertTriangle,
  ArrowRight,
  Boxes,
  CheckCircle2,
  CirclePlay,
  Clock3,
  Database,
  GitCompareArrows,
  Layers3,
  RefreshCw,
  Sparkles,
  Trophy,
  XCircle,
} from "lucide-react";
import { Link } from "react-router-dom";
import type {
  DashboardActivity,
  DashboardInsightsResponse,
  DashboardMetricOverview,
  DashboardRecentEvaluation,
  ModelComparisonResponse,
} from "../api/types";
import { api } from "../api/client";
import { EvaluationActivityChart, MetricTrendChart } from "../components/DashboardCharts";
import {
  EmptyState,
  ErrorState,
  LoadingState,
  PageHeader,
  ScoreBar,
  SectionHeading,
  StatCard,
  StatusBadge,
} from "../components/ui";
import { useApiData } from "../hooks/useApiData";
import { formatDate } from "../lib/format";

function metricTitle(metric: string): string {
  return metric.replaceAll("_", " ").replace(/\b\w/g, (letter) => letter.toUpperCase());
}

function metricDetail(metric: DashboardMetricOverview): string {
  return [
    `${metric.scored_results} scored`,
    `${metric.skipped_results} skipped`,
    `${metric.failed_results} failed`,
    `${metric.pending_results} pending`,
    `${metric.missing_score_results} missing score`,
  ].join(" · ");
}

function evaluationHref(evaluation: DashboardRecentEvaluation): string {
  if (evaluation.orchestration_id !== null) {
    if (
      evaluation.run_status === "completed" ||
      evaluation.run_status === "completed_with_failures" ||
      evaluation.run_status === "failed"
    ) {
      return `/evaluations/${evaluation.orchestration_id}/results`;
    }
    return `/evaluations/${evaluation.orchestration_id}`;
  }
  if (evaluation.evaluation_id !== null) {
    return `/evaluations/jobs/${evaluation.evaluation_id}/${evaluation.run_id}`;
  }
  return `/projects/${evaluation.project_id}`;
}

function RecentEvaluationList({
  evaluations,
}: {
  evaluations: DashboardRecentEvaluation[];
}) {
  if (evaluations.length === 0) {
    return (
      <EmptyState
        title="No evaluation runs yet"
        description="Start an evaluation to see persisted run activity and results here."
        icon={Sparkles}
        action={<Link className="button button-secondary" to="/evaluations">Set up an evaluation</Link>}
      />
    );
  }

  return (
    <div className="table-scroll">
      <table className="data-table dashboard-evaluation-table">
        <thead>
          <tr><th>Evaluation</th><th>Models</th><th>Status</th><th>Created</th><th /></tr>
        </thead>
        <tbody>
          {evaluations.map((evaluation) => (
            <tr key={evaluation.run_id}>
              <td>
                <Link className="dashboard-row-link" to={evaluationHref(evaluation)}>
                  <span className="row-primary">{evaluation.project_name}</span>
                  <span className="row-secondary">{evaluation.dataset_name} · Run #{evaluation.run_id}</span>
                </Link>
              </td>
              <td>
                <span className="row-primary">{evaluation.model_names.length} {evaluation.model_names.length === 1 ? "model" : "models"}</span>
                <span className="row-secondary dashboard-model-names">{evaluation.model_names.join(", ") || "No model names recorded"}</span>
              </td>
              <td>
                <div className="dashboard-status-stack">
                  <StatusBadge status={evaluation.run_status} />
                  {evaluation.evaluation_status && <StatusBadge status={evaluation.evaluation_status} />}
                  {!evaluation.evaluation_status && <span className="muted-copy">Not evaluated</span>}
                </div>
              </td>
              <td>{formatDate(evaluation.created_at)}</td>
              <td><Link className="icon-button" aria-label={`View run ${evaluation.run_id}`} to={evaluationHref(evaluation)}><ArrowRight size={16} /></Link></td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function MetricOverview({ metrics }: { metrics: DashboardMetricOverview[] }) {
  if (metrics.length === 0) {
    return <EmptyState title="No supported metrics" description="No metric definitions are currently available." icon={Activity} />;
  }
  return (
    <div className="dashboard-metric-list">
      {metrics.map((metric) => (
        <article className="dashboard-metric-card" key={metric.metric_name}>
          <div className="dashboard-metric-heading">
            <div>
              <strong>{metricTitle(metric.metric_name)}</strong>
              <span>{metric.scored_results ? "Scored results only" : "No scored results"}</span>
            </div>
            <ScoreBar score={metric.average_score} />
          </div>
          <p>{metricDetail(metric)}</p>
        </article>
      ))}
    </div>
  );
}

function LatestComparison({
  data,
}: {
  data: DashboardInsightsResponse["latest_comparison"];
}) {
  if (!data) {
    return (
      <EmptyState
        title="No terminal evaluation comparison yet"
        description="A comparison appears here after an evaluation has persisted model metric results."
        icon={Trophy}
      />
    );
  }

  const { comparison } = data;
  const modelNames = new Map(
    comparison.models.map((model) => [model.model_execution_id, model.model_name]),
  );
  const metricNames = [
    ...new Set(comparison.models.flatMap((model) => Object.keys(model.metrics))),
  ];

  return (
    <div className="dashboard-comparison">
      <div className="dashboard-comparison-context">
        <strong>{data.project_name}</strong>
        <span>{data.dataset_name} · {data.total_test_cases} test cases · {formatDate(data.completed_at)}</span>
      </div>
      <div className="table-scroll">
        <table className="data-table dashboard-comparison-table">
          <thead><tr><th>Model</th>{metricNames.map((metric) => <th key={metric}>{metricTitle(metric)}</th>)}</tr></thead>
          <tbody>
            {comparison.models.map((model) => (
              <tr key={model.model_execution_id}>
                <td>
                  <span className="row-primary">{model.model_name}</span>
                  <span className="row-secondary">{model.successful_generations} successful · {model.failed_generations} failed</span>
                </td>
                {metricNames.map((metric) => {
                  const stats = model.metrics[metric];
                  return (
                    <td key={metric}>
                      <ScoreBar score={stats?.average_score ?? null} />
                      <span className="score-sample">{stats?.scored_responses ?? 0} scored</span>
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {metricNames.length > 0 && (
        <div className="dashboard-winner-list">
          {metricNames.map((metric) => {
            const winnerIds = comparison.best_by_metric[metric]?.model_execution_ids ?? [];
            const winnerNames = winnerIds.map((id) => modelNames.get(id) ?? `Model #${id}`);
            return (
              <div className="dashboard-winner" key={metric}>
                <Trophy size={14} />
                <span><strong>{metricTitle(metric)}:</strong> {winnerNames.length ? winnerNames.join(" · ") : "No scored responses"}{winnerNames.length > 1 ? " (tie)" : ""}</span>
              </div>
            );
          })}
        </div>
      )}
      <div className="dashboard-comparison-foot">
        <span><StatusBadge status={comparison.comparison_status} /></span>
        <span>{comparison.totals.skipped_metric_results} skipped metrics · {comparison.totals.failed_metric_results} failed metrics · {comparison.totals.failed_generations} failed generations</span>
      </div>
      {data && (
        <Link className="subtle-link" to={`/evaluations/jobs/${data.evaluation_id}/${comparison.evaluation_run_id}`}>
          View evaluation details <ArrowRight size={14} />
        </Link>
      )}
    </div>
  );
}

const ACTIVITY_ICONS: Record<DashboardActivity["activity_type"], typeof Activity> = {
  project_created: Boxes,
  dataset_uploaded: Database,
  model_configured: Layers3,
  evaluation_queued: Clock3,
  evaluation_started: CirclePlay,
  evaluation_completed: CheckCircle2,
  evaluation_partially_completed: AlertTriangle,
  evaluation_failed: XCircle,
};

function RecentActivity({ items }: { items: DashboardActivity[] }) {
  if (items.length === 0) {
    return <p className="chart-empty">No recent persisted project, dataset, model, or evaluation activity.</p>;
  }
  return (
    <div className="dashboard-activity-list">
      {items.map((item, index) => {
        const Icon = ACTIVITY_ICONS[item.activity_type];
        const target = item.orchestration_id
          ? `/evaluations/${item.orchestration_id}`
          : item.project_id
            ? `/projects/${item.project_id}`
            : null;
        const content = (
          <>
            <span className="dashboard-activity-icon"><Icon size={15} /></span>
            <span className="dashboard-activity-copy"><strong>{item.title}</strong><small>{item.description}</small></span>
            <time>{formatDate(item.timestamp)}</time>
          </>
        );
        return target ? (
          <Link className="dashboard-activity-item" to={target} key={`${item.activity_type}-${item.timestamp}-${index}`}>{content}</Link>
        ) : (
          <div className="dashboard-activity-item" key={`${item.activity_type}-${item.timestamp}-${index}`}>{content}</div>
        );
      })}
    </div>
  );
}

function ComparisonStatusNote({ comparison }: { comparison: ModelComparisonResponse | null }) {
  if (!comparison) return null;
  return (
    <p className="dashboard-insight-note">
      Per-metric winners use the existing comparison results. EvalSuite does not calculate an overall model score.
    </p>
  );
}

export function DashboardPage() {
  const { data, error, loading, refresh } = useApiData(
    () => api.getDashboardInsights(),
    [],
  );
  const overview = data?.overview;

  return (
    <>
      <PageHeader
        eyebrow="EVALUATION INTELLIGENCE"
        title="Model intelligence, at a glance."
        description="Persisted evaluation activity, scored metric results, and per-metric comparison insights."
        action={
          <div className="dashboard-header-actions">
            <button className="button button-secondary" type="button" onClick={refresh} disabled={loading}>
              <RefreshCw size={15} /> Refresh
            </button>
            <Link className="button button-primary" to="/evaluations">
              <CirclePlay size={17} /> Start an evaluation
            </Link>
          </div>
        }
      />

      {loading && <LoadingState label="Loading persisted evaluation insights…" />}
      {error && <ErrorState message={error} onRetry={refresh} />}
      {!loading && !error && data && overview && (
        <>
          <section className="stats-grid dashboard-stats-grid">
            <StatCard label="Evaluation runs" value={overview.total_evaluation_runs} detail="Persisted across projects" icon={GitCompareArrows} tone="blue" />
            <StatCard label="Completed" value={overview.completed_evaluations} detail={`${overview.partially_completed_evaluations} partial completion`} icon={CheckCircle2} tone="green" />
            <StatCard label="Running" value={overview.running_evaluations} detail={`${overview.pending_evaluations} pending` } icon={Activity} tone="violet" />
            <StatCard label="Failed" value={overview.failed_evaluations} detail="Evaluation runs" icon={XCircle} tone="amber" />
            <StatCard label="Projects" value={overview.total_projects} detail="Evaluation workspaces" icon={Boxes} tone="blue" />
            <StatCard label="Datasets" value={overview.total_datasets} detail="Uploaded datasets" icon={Database} tone="violet" />
            <StatCard label="Configured models" value={overview.total_configured_models} detail="Across all projects" icon={Layers3} tone="green" />
          </section>

          <section className="dashboard-insights-grid">
            <article className="panel dashboard-chart-panel">
              <SectionHeading title="Evaluation activity" detail={`Runs created in the last ${data.trend_window_days} days, grouped by current status.`} />
              <EvaluationActivityChart data={data.evaluation_activity} generatedAt={data.generated_at} windowDays={data.trend_window_days} />
            </article>
            <article className="panel dashboard-metric-panel">
              <SectionHeading title="Model performance overview" detail="Global averages include completed metric results with non-null scores only." />
              <MetricOverview metrics={data.metrics} />
            </article>
          </section>

          <section className="panel dashboard-trend-panel">
            <SectionHeading title="Metric score trends" detail={`Daily scored-result averages over the last ${data.trend_window_days} days; missing and failed scores are excluded.`} />
            <MetricTrendChart data={data.metric_trends} generatedAt={data.generated_at} windowDays={data.trend_window_days} />
          </section>

          <section className="panel dashboard-recent-panel">
            <div className="panel-heading">
              <div><div className="eyebrow">PERSISTED RUNS</div><h2>Recent evaluations</h2></div>
              <Link className="subtle-link" to="/evaluations">Start evaluation <ArrowRight size={14} /></Link>
            </div>
            <RecentEvaluationList evaluations={data.recent_evaluations} />
          </section>

          <section className="dashboard-insights-grid dashboard-lower-grid">
            <article className="panel dashboard-comparison-panel">
              <SectionHeading title="Latest model comparison" detail="Metric-wise winners and actual sample outcomes from the latest terminal evaluation." />
              <LatestComparison data={data.latest_comparison} />
              <ComparisonStatusNote comparison={data.latest_comparison?.comparison ?? null} />
            </article>
            <article className="panel dashboard-activity-panel">
              <SectionHeading title="Recent activity" detail="Derived from persisted project, dataset, model, and run records." />
              <RecentActivity items={data.recent_activity} />
            </article>
          </section>

          <section className="panel quickstart-panel dashboard-quickstart">
            <div className="quickstart-copy">
              <span className="quickstart-icon"><Sparkles size={19} /></span>
              <div><h2>Ready to compare models?</h2><p>Run a dataset against multiple configurations and inspect metric-level outcomes.</p></div>
            </div>
            <div className="quickstart-actions">
              <Link className="button button-secondary" to="/projects">View projects</Link>
              <Link className="button button-primary" to="/evaluations">Build an evaluation <ArrowRight size={16} /></Link>
            </div>
          </section>
        </>
      )}
    </>
  );
}
