import { useEffect, useState } from "react";
import { ArrowRight, GitCompareArrows, History, Sparkles } from "lucide-react";
import { Link } from "react-router-dom";
import { api } from "../api/client";
import type { EvaluationOrchestration } from "../api/types";
import { EmptyState, ErrorState, LoadingState, PageHeader, ProgressBar, StatusBadge } from "../components/ui";
import { readTrackedWorkflows, type TrackedWorkflow } from "../lib/recent-workflows";
import { formatDate } from "../lib/format";

interface WorkflowRow {
  tracked: TrackedWorkflow;
  status: EvaluationOrchestration | null;
}

export function ComparisonsPage() {
  const [rows, setRows] = useState<WorkflowRow[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [reload, setReload] = useState(0);

  useEffect(() => {
    let active = true;
    const tracked = readTrackedWorkflows();
    setLoading(true);
    setError(null);
    void Promise.allSettled(tracked.map(async (item) => ({
      tracked: item,
      status: await api.getOrchestration(item.id),
    }))).then((results) => {
      if (!active) return;
      const failures = results.filter((result) => result.status === "rejected");
      setRows(results.flatMap((result) => result.status === "fulfilled" ? [result.value] : []));
      if (failures.length && results.every((result) => result.status === "rejected")) {
        setError("Could not retrieve any browser-tracked workflows from the backend.");
      }
    }).finally(() => active && setLoading(false));
    return () => { active = false; };
  }, [reload]);

  return (
    <>
      <PageHeader eyebrow="MODEL ANALYSIS" title="Comparisons" description="Review completed model comparisons and explore outputs test case by test case." action={<Link className="button button-primary" to="/evaluations"><Sparkles size={16} /> New evaluation</Link>} />
      <div className="local-history-note"><History size={16} /><span>This list includes only workflows started in this browser. EvalSuite does not expose a global orchestration listing API.</span></div>
      {loading && <LoadingState label="Refreshing tracked workflows…" />}
      {error && <ErrorState message={error} onRetry={() => setReload((value) => value + 1)} />}
      {!loading && rows.length === 0 && !error && <EmptyState title="No tracked evaluations yet" description="Start an evaluation workflow here. Its comparison will appear in this browser's recent list." icon={GitCompareArrows} action={<Link className="button button-primary" to="/evaluations">Start an evaluation</Link>} />}
      {!loading && rows.length > 0 && (
        <div className="comparison-workflow-list">
          {rows.map(({ tracked, status }) => (
            <article className="comparison-workflow-card" key={tracked.id}>
              <div className="comparison-workflow-main">
                <span className="comparison-workflow-icon"><GitCompareArrows size={19} /></span>
                <div><div className="comparison-title-row"><h2>Workflow #{tracked.id}</h2>{status && <StatusBadge status={status.status} />}</div><p>{tracked.projectName} · started {formatDate(tracked.startedAt)}</p></div>
              </div>
              {status ? <div className="comparison-workflow-progress"><ProgressBar value={status.progress.overall_progress_percent} /><small>{status.progress.completed_models} of {status.progress.total_models} models completed</small></div> : <div className="comparison-workflow-progress"><span className="muted-copy">Status unavailable</span></div>}
              <Link to={status && !["completed", "partially_completed", "failed"].includes(status.status) ? `/evaluations/${tracked.id}` : `/comparisons/${tracked.id}`} className={`button ${status && !["completed", "partially_completed", "failed"].includes(status.status) ? "button-secondary" : "button-primary"}`}>{status && !["completed", "partially_completed", "failed"].includes(status.status) ? "View progress" : "Open comparison"} <ArrowRight size={15} /></Link>
            </article>
          ))}
        </div>
      )}
    </>
  );
}
