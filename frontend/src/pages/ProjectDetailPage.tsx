import { useState } from "react";
import { Activity, ArrowRight, Database, GitCompareArrows, Layers3, Pencil, Save, Trash2, X } from "lucide-react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { api } from "../api/client";
import type { Dataset, EvaluationRun, ModelConfig, Project } from "../api/types";
import { Button, EmptyState, ErrorState, LoadingState, PageHeader, SectionHeading, StatusBadge } from "../components/ui";
import { useApiData } from "../hooks/useApiData";
import { useToast } from "../context/ToastContext";
import { formatDate } from "../lib/format";

interface ProjectBundle {
  project: Project;
  datasets: Dataset[];
  models: ModelConfig[];
  runs: EvaluationRun[];
}

export function ProjectDetailPage() {
  const { projectId: rawId } = useParams();
  const projectId = Number(rawId);
  const navigate = useNavigate();
  const { notify } = useToast();
  const { data, error, loading, refresh } = useApiData(
    async (): Promise<ProjectBundle> => {
      const [project, datasets, models, runs] = await Promise.all([
        api.getProject(projectId),
        api.listDatasets(projectId),
        api.listModels(projectId),
        api.listRuns(projectId),
      ]);
      return { project, datasets, models, runs };
    },
    [projectId],
  );
  const [editing, setEditing] = useState(false);
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const [busy, setBusy] = useState(false);

  async function saveProject(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!data || !name.trim()) return;
    setBusy(true);
    try {
      await api.updateProject(data.project.id, { name: name.trim(), description: description.trim() || null });
      setEditing(false);
      refresh();
      notify("Project updated", "success");
    } catch (reason) {
      notify("Unable to update project", "error", reason instanceof Error ? reason.message : "Please try again.");
    } finally {
      setBusy(false);
    }
  }

  async function deleteProject() {
    if (!data || !window.confirm(`Delete “${data.project.name}”?`)) return;
    try {
      await api.deleteProject(data.project.id);
      notify("Project deleted", "success");
      navigate("/projects");
    } catch (reason) {
      notify("Unable to delete project", "error", reason instanceof Error ? reason.message : "Please try again.");
    }
  }

  if (!Number.isInteger(projectId) || projectId < 1) return <ErrorState message="That project URL is invalid." />;
  if (loading) return <LoadingState label="Loading project workspace…" />;
  if (error || !data) return <ErrorState message={error ?? "Project not found."} onRetry={refresh} />;

  return (
    <>
      <PageHeader
        eyebrow={`PROJECT · #${data.project.id}`}
        title={data.project.name}
        description={data.project.description || "A focused workspace for model evaluation."}
        action={<Link className="button button-primary" to={`/evaluations?project=${data.project.id}`}><GitCompareArrows size={17} /> Run evaluation</Link>}
      />
      <div className="project-detail-toolbar">
        <span>Created {formatDate(data.project.created_at)}</span>
        <div>
          <Button variant="secondary" onClick={() => { setName(data.project.name); setDescription(data.project.description ?? ""); setEditing((value) => !value); }}><Pencil size={15} /> Edit project</Button>
          <Button variant="ghost" className="danger-ghost" onClick={() => void deleteProject()}><Trash2 size={15} /> Delete</Button>
        </div>
      </div>

      {editing && (
        <form className="panel form-panel" onSubmit={saveProject}>
          <div className="form-grid two-columns">
            <label className="field"><span className="field-label">Project name</span><input className="text-input" value={name} onChange={(event) => setName(event.target.value)} required maxLength={255} /></label>
            <label className="field"><span className="field-label">Description</span><input className="text-input" value={description} onChange={(event) => setDescription(event.target.value)} /></label>
          </div>
          <div className="form-actions"><Button type="button" variant="ghost" onClick={() => setEditing(false)}><X size={15} /> Cancel</Button><Button disabled={busy}><Save size={15} /> Save changes</Button></div>
        </form>
      )}

      <section className="stats-grid project-stat-grid">
        <div className="mini-stat"><span className="mini-stat-icon violet"><Database size={17} /></span><span><strong>{data.datasets.length}</strong><small>Datasets</small></span></div>
        <div className="mini-stat"><span className="mini-stat-icon green"><Layers3 size={17} /></span><span><strong>{data.models.length}</strong><small>Model configs</small></span></div>
        <div className="mini-stat"><span className="mini-stat-icon amber"><Activity size={17} /></span><span><strong>{data.runs.length}</strong><small>Evaluation runs</small></span></div>
      </section>

      <div className="project-sections-grid">
        <section className="panel">
          <SectionHeading title="Datasets" detail="Test data available for evaluation" action={<Link className="subtle-link" to={`/datasets?project=${data.project.id}`}>Manage <ArrowRight size={14} /></Link>} />
          {data.datasets.length === 0 ? <EmptyState title="No datasets yet" description="Upload a CSV with an input column to get started." icon={Database} action={<Link className="button button-secondary" to={`/datasets?project=${data.project.id}`}>Add a dataset</Link>} /> : <div className="compact-list">{data.datasets.slice(0, 4).map((dataset) => <Link className="compact-list-item" key={dataset.id} to={`/datasets/${dataset.id}`}><span className="list-item-icon violet"><Database size={16} /></span><span className="list-item-copy"><strong>{dataset.name}</strong><small>{dataset.test_case_count} test cases · {dataset.original_filename}</small></span><ArrowRight size={15} /></Link>)}</div>}
        </section>
        <section className="panel">
          <SectionHeading title="Model configurations" detail="Providers ready to compare" action={<Link className="subtle-link" to={`/models?project=${data.project.id}`}>Manage <ArrowRight size={14} /></Link>} />
          {data.models.length === 0 ? <EmptyState title="No models configured" description="Add provider and model identifiers before running an evaluation." icon={Layers3} action={<Link className="button button-secondary" to={`/models?project=${data.project.id}`}>Configure a model</Link>} /> : <div className="compact-list">{data.models.slice(0, 4).map((model) => <div className="compact-list-item" key={model.id}><span className="list-item-icon green"><Layers3 size={16} /></span><span className="list-item-copy"><strong>{model.name}</strong><small>{model.provider} · {model.model_identifier}</small></span></div>)}</div>}
        </section>
      </div>

      <section className="panel project-runs-panel">
        <SectionHeading title="Evaluation runs" detail="Execution runs created in this project" />
        {data.runs.length === 0 ? <EmptyState title="Your evaluation history is empty" description="Completed runs will be available here." icon={Activity} action={<Link className="button button-primary" to={`/evaluations?project=${data.project.id}`}>Start an evaluation</Link>} /> : (
          <div className="table-scroll"><table className="data-table"><thead><tr><th>Run</th><th>Dataset</th><th>Test cases</th><th>Models</th><th>Started</th><th>Status</th></tr></thead><tbody>{[...data.runs].sort((a, b) => b.id - a.id).map((run) => <tr key={run.id}><td><span className="row-primary">Run #{run.id}</span></td><td>{data.datasets.find((dataset) => dataset.id === run.dataset_id)?.name ?? `Dataset #${run.dataset_id}`}</td><td>{run.total_test_cases}</td><td>{run.total_models}</td><td>{formatDate(run.created_at)}</td><td><StatusBadge status={run.status} /></td></tr>)}</tbody></table></div>
        )}
      </section>
    </>
  );
}
