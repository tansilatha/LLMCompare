import { useEffect, useState } from "react";
import { ArrowLeft, CircleAlert, Layers3, XCircle } from "lucide-react";
import { Link, useParams } from "react-router-dom";
import { api } from "../api/client";
import type {
  EvaluationJob,
  EvaluationRun,
  ModelComparisonResponse,
} from "../api/types";
import { ModelAggregateSummary } from "../components/ModelAggregateSummary";
import {
  EmptyState,
  ErrorState,
  LoadingState,
  PageHeader,
  ProgressBar,
  ScoreBar,
  SectionHeading,
  StatusBadge,
} from "../components/ui";
import { formatDate } from "../lib/format";

function isTerminal(status: EvaluationJob["status"]): boolean {
  return ["completed", "completed_with_failures", "failed"].includes(status);
}

function metricTitle(metric: string): string {
  return metric.replaceAll("_", " ").replace(/\b\w/g, (letter) => letter.toUpperCase());
}

export function EvaluationJobDetailPage() {
  const { evaluationId: rawEvaluationId, runId: rawRunId } = useParams();
  const evaluationId = Number(rawEvaluationId);
  const runId = Number(rawRunId);
  const [job, setJob] = useState<EvaluationJob | null>(null);
  const [run, setRun] = useState<EvaluationRun | null>(null);
  const [comparison, setComparison] = useState<ModelComparisonResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [retry, setRetry] = useState(0);

  useEffect(() => {
    let active = true;
    let timer: ReturnType<typeof setTimeout> | undefined;

    const load = async () => {
      try {
        const [nextJob, nextRun] = await Promise.all([
          api.getEvaluation(evaluationId),
          api.getRun(runId),
        ]);
        const nextComparison = isTerminal(nextJob.status)
          ? await api.getComparison(evaluationId)
          : null;
        if (!active) return;
        setJob(nextJob);
        setRun(nextRun);
        setComparison(nextComparison);
        setError(null);
        setLoading(false);
        if (!isTerminal(nextJob.status)) {
          timer = setTimeout(() => void load(), 2500);
        }
      } catch (reason) {
        if (!active) return;
        setError(reason instanceof Error ? reason.message : "Unable to load evaluation results.");
        setLoading(false);
      }
    };

    setLoading(true);
    setError(null);
    void load();
    return () => {
      active = false;
      if (timer) clearTimeout(timer);
    };
  }, [evaluationId, runId, retry]);

  if (!Number.isInteger(evaluationId) || evaluationId < 1 || !Number.isInteger(runId) || runId < 1) {
    return <ErrorState message="That evaluation URL is invalid." />;
  }
  if (loading) return <LoadingState label="Loading evaluation details…" />;
  if (error || !job || !run) {
    return <ErrorState message={error ?? "Evaluation details are unavailable."} onRetry={() => setRetry((value) => value + 1)} />;
  }

  const modelExecutions = run.model_executions ?? [];
  const metricNames = [
    ...new Set((comparison?.models ?? []).flatMap((model) => Object.keys(model.metrics))),
  ];

  return (
    <>
      <Link to="/evaluations" className="back-link"><ArrowLeft size={15} /> Evaluations</Link>
      <PageHeader
        eyebrow={`EVALUATION JOB · #${job.id}`}
        title="Evaluation results"
        description={`Run #${run.id} · Created ${formatDate(run.created_at)}`}
        action={<StatusBadge status={job.status} />}
      />
      <section className="panel direct-evaluation-overview">
        <div className="direct-evaluation-stats">
          <div><span>Evaluation responses</span><strong>{job.processed_responses} / {job.total_responses}</strong></div>
          <div><span>Evaluation failures</span><strong>{job.failed_responses}</strong></div>
          <div><span>Run status</span><StatusBadge status={run.status} /></div>
          <div><span>Completed</span><strong>{formatDate(job.completed_at)}</strong></div>
        </div>
        {!isTerminal(job.status) && (
          <ProgressBar
            value={job.total_responses ? (job.processed_responses / job.total_responses) * 100 : 0}
            label="Evaluation progress"
          />
        )}
      </section>

      <section className="panel direct-evaluation-results">
        <SectionHeading
          title="Per-model metric results"
          detail="Averages include completed scores only. Not-applicable, missing-data and failed results remain distinct."
        />
        {!isTerminal(job.status) ? (
          <LoadingState label="Evaluation is still running. This page refreshes automatically." />
        ) : !comparison || comparison.models.length === 0 ? (
          <EmptyState
            title="No model comparison data"
            description="The evaluation completed without model comparison records."
            icon={CircleAlert}
          />
        ) : (
          <div className="table-scroll">
            <table className="data-table direct-evaluation-table">
              <thead>
                <tr>
                  <th>Model</th>
                  <th>Generation</th>
                  <th>Evaluation</th>
                  {metricNames.map((metric) => <th key={metric}>{metricTitle(metric)}</th>)}
                </tr>
              </thead>
              <tbody>
                {comparison.models.map((model) => (
                  <tr key={model.model_execution_id}>
                    <td><span className="row-primary">{model.model_name}</span><span className="row-secondary">{model.model_identifier}</span></td>
                    <td>{model.successful_generations} successful · {model.failed_generations} failed</td>
                    <td>{model.response_evaluations.completed} completed · {model.response_evaluations.failed} failed</td>
                    {metricNames.map((metric) => (
                      <td key={metric}>
                        <ScoreBar score={model.metrics[metric]?.average_score ?? null} />
                        <span className="score-sample">{model.metrics[metric]?.scored_responses ?? 0} scored · {model.metrics[metric]?.not_applicable_results ?? 0} N/A · {model.metrics[metric]?.missing_data_results ?? 0} missing · {model.metrics[metric]?.failed_results ?? 0} failed</span>
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        {comparison && (
          <div className="direct-evaluation-foot">
            <StatusBadge status={comparison.comparison_status} />
            <span>{comparison.totals.skipped_metric_results} skipped metrics</span>
            <span>{comparison.totals.not_applicable_metric_results} not applicable</span>
            <span>{comparison.totals.missing_data_metric_results} missing data</span>
            <span>{comparison.totals.failed_metric_results} failed metrics</span>
            <span>{comparison.totals.pending_or_missing_metric_results} pending or missing</span>
          </div>
        )}
        {comparison && (
          <>
            <div className="aggregate-model-grid">
              {comparison.models.map((model) => (
                <section className="aggregate-model-panel" key={model.model_execution_id}>
                  <h3>{model.model_name}</h3>
                  <ModelAggregateSummary aggregate={model.aggregates} />
                </section>
              ))}
            </div>
            <div className="evaluation-cost-summary">
              <strong>Total evaluation cost</strong>
              {comparison.evaluation_costs.map((cost) => (
                <span key={cost.currency}>
                  {(cost.status === "available" || cost.status === "free") && cost.total_cost !== null
                    ? `${new Intl.NumberFormat(undefined, { maximumSignificantDigits: 8 }).format(cost.total_cost)} ${cost.currency}`
                    : `${cost.currency}: ${cost.status.replaceAll("_", " ")}`}
                </span>
              ))}
            </div>
          </>
        )}
      </section>

      <section className="panel direct-evaluation-executions">
        <SectionHeading title="Model execution records" detail="Generation progress and failures persisted for this run." />
        {modelExecutions.length === 0 ? (
          <EmptyState title="No model execution records" description="No execution detail was returned for this run." icon={Layers3} />
        ) : (
          <div className="table-scroll">
            <table className="data-table">
              <thead><tr><th>Model</th><th>Status</th><th>Completed</th><th>Failed</th><th>Finished</th></tr></thead>
              <tbody>
                {modelExecutions.map((execution) => (
                  <tr key={execution.id}>
                    <td><span className="row-primary">{execution.model_name_snapshot}</span><span className="row-secondary">{execution.model_identifier_snapshot}</span></td>
                    <td><StatusBadge status={execution.status} /></td>
                    <td>{execution.completed_executions} / {execution.total_test_cases}</td>
                    <td><span className="direct-failure-count"><XCircle size={13} /> {execution.failed_executions}</span></td>
                    <td>{formatDate(execution.completed_at)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </>
  );
}
