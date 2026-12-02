import { useEffect, useState } from "react";
import { Activity, ArrowRight, CheckCircle2, CircleAlert, CirclePlay, RefreshCw, XCircle } from "lucide-react";
import { Link, useParams } from "react-router-dom";
import { api } from "../api/client";
import type { EvaluationOrchestration } from "../api/types";
import { Button, ErrorState, LoadingState, PageHeader, ProgressBar, StatusBadge } from "../components/ui";
import { formatDate } from "../lib/format";

const TERMINAL_STATUSES = new Set(["completed", "partially_completed", "failed"]);

export function EvaluationDetailPage() {
  const { orchestrationId: rawId } = useParams();
  const orchestrationId = Number(rawId);
  const [workflow, setWorkflow] = useState<EvaluationOrchestration | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [refreshKey, setRefreshKey] = useState(0);

  useEffect(() => {
    if (!Number.isInteger(orchestrationId) || orchestrationId < 1) return;
    let active = true;
    let timeout: number | undefined;
    const poll = async () => {
      try {
        const status = await api.getOrchestration(orchestrationId);
        if (!active) return;
        setWorkflow(status);
        setError(null);
        setLoading(false);
        if (!TERMINAL_STATUSES.has(status.status)) timeout = window.setTimeout(poll, 2500);
      } catch (reason) {
        if (!active) return;
        setError(reason instanceof Error ? reason.message : "Unable to retrieve workflow status.");
        setLoading(false);
        timeout = window.setTimeout(poll, 5000);
      }
    };
    setLoading(true);
    void poll();
    return () => {
      active = false;
      if (timeout !== undefined) window.clearTimeout(timeout);
    };
  }, [orchestrationId, refreshKey]);

  if (!Number.isInteger(orchestrationId) || orchestrationId < 1) return <ErrorState message="That evaluation workflow URL is invalid." />;

  const progress = workflow?.progress;
  const finished = workflow ? TERMINAL_STATUSES.has(workflow.status) : false;
  const stageItems = [
    { key: "execution", title: "Model execution", detail: "Generate responses for each test case" },
    { key: "evaluation", title: "Response evaluation", detail: "Score completed responses" },
    { key: "completed", title: "Comparison ready", detail: "Aggregate persisted metrics" },
  ];
  const stageIndex = workflow?.current_stage === "execution" ? 0 : workflow?.current_stage === "evaluation" ? 1 : workflow?.current_stage === "completed" ? 2 : -1;

  return (
    <>
      <PageHeader eyebrow={`WORKFLOW · #${orchestrationId}`} title="Evaluation progress" description="Live progress is read from the persisted orchestration and execution records." action={<Button variant="secondary" onClick={() => setRefreshKey((value) => value + 1)}><RefreshCw size={15} /> Refresh</Button>} />
      {loading && !workflow && <LoadingState label="Connecting to workflow…" />}
      {error && <ErrorState message={error} onRetry={() => setRefreshKey((value) => value + 1)} />}
      {workflow && (
        <>
          <div className="workflow-overview panel">
            <div className="workflow-overview-main">
              <span className={`workflow-status-icon ${finished ? workflow.status === "failed" ? "failed" : "success" : "active"}`}>
                {finished ? workflow.status === "failed" ? <XCircle size={22} /> : <CheckCircle2 size={22} /> : <Activity size={22} />}
              </span>
              <div><div className="workflow-id-line"><span>Workflow #{workflow.id}</span><StatusBadge status={workflow.status} /></div><p>{workflow.error_message || `Current stage: ${workflow.current_stage.replaceAll("_", " ")}.`}</p></div>
            </div>
            <div className="workflow-dates"><span>Started</span><strong>{formatDate(workflow.started_at ?? workflow.created_at)}</strong><span>Finished</span><strong>{formatDate(workflow.completed_at)}</strong></div>
            {finished && <Link className="button button-primary" to={`/evaluations/${workflow.id}/results`}>View evaluation results <ArrowRight size={16} /></Link>}
          </div>

          <div className="workflow-stepper">
            {stageItems.map((stage, index) => {
              const isDone = finished ? index <= stageIndex : index < stageIndex;
              const isCurrent = !finished && index === stageIndex;
              return <div className={`stepper-item ${isDone ? "step-done" : ""} ${isCurrent ? "step-current" : ""}`} key={stage.key}><span className="stepper-marker">{isDone ? <CheckCircle2 size={16} /> : index + 1}</span><div><strong>{stage.title}</strong><small>{stage.detail}</small></div></div>;
            })}
          </div>

          {progress && (
            <>
              <section className="panel overall-progress-panel">
                <div className="overall-progress-heading"><div><div className="eyebrow">WORKFLOW PROGRESS</div><h2>{progress.overall_progress_percent.toFixed(0)}% <span>complete</span></h2></div><span className="progress-live"><span className={finished ? "live-dot complete" : "live-dot"} />{finished ? "Final status" : "Auto-refreshing every 2.5 seconds"}</span></div>
                <ProgressBar value={progress.overall_progress_percent} label="Overall" />
                <div className="phase-progress-grid">
                  <ProgressBar value={progress.execution_progress_percent} label="Model execution" />
                  <ProgressBar value={progress.evaluation_progress_percent} tone="green" label="Response evaluation" />
                </div>
              </section>

              <section className="progress-count-grid">
                <div className="progress-count-card"><span>MODELS</span><strong>{progress.completed_models}<small> / {progress.total_models}</small></strong><div className="count-detail"><CheckCircle2 size={14} /> {progress.failed_models} failed</div></div>
                <div className="progress-count-card"><span>MODEL RESPONSES</span><strong>{progress.completed_execution_cases}<small> / {progress.total_execution_cases}</small></strong><div className="count-detail"><CircleAlert size={14} /> {progress.failed_execution_cases} generation failures</div></div>
                <div className="progress-count-card"><span>EVALUATIONS</span><strong>{progress.completed_evaluation_responses}<small> / {progress.total_evaluation_responses}</small></strong><div className="count-detail"><XCircle size={14} /> {progress.failed_evaluation_responses} response failures</div></div>
                <div className="progress-count-card"><span>FAILED METRICS</span><strong>{progress.failed_metrics}</strong><div className="count-detail">Recorded by evaluation engine</div></div>
              </section>
            </>
          )}
          <div className="workflow-note"><CirclePlay size={16} /><span>Workflows run in the backend process. If the server restarts, an active in-process task may be interrupted.</span></div>
        </>
      )}
    </>
  );
}
