import { useEffect, useState } from "react";
import { ArrowRight, Check, CirclePlay, Database, Layers3, LoaderCircle, Sparkles } from "lucide-react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import { api } from "../api/client";
import type { Dataset, EvaluationMetric, ModelConfig, Project } from "../api/types";
import { Button, EmptyState, ErrorState, Field, LoadingState, PageHeader } from "../components/ui";
import { useToast } from "../context/ToastContext";
import { trackWorkflow } from "../lib/recent-workflows";

export function EvaluationsPage() {
  const [searchParams] = useSearchParams();
  const navigate = useNavigate();
  const [projects, setProjects] = useState<Project[] | null>(null);
  const [projectError, setProjectError] = useState<string | null>(null);
  const [projectId, setProjectId] = useState(searchParams.get("project") ?? "");
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [models, setModels] = useState<ModelConfig[]>([]);
  const [evaluationMetrics, setEvaluationMetrics] = useState<EvaluationMetric[] | null>(null);
  const [metricsError, setMetricsError] = useState<string | null>(null);
  const [resourcesLoading, setResourcesLoading] = useState(false);
  const [resourcesError, setResourcesError] = useState<string | null>(null);
  const [datasetId, setDatasetId] = useState("");
  const [selectedModels, setSelectedModels] = useState<number[]>([]);
  const [selectedMetricNames, setSelectedMetricNames] = useState<string[]>([]);
  const [starting, setStarting] = useState(false);
  const [startError, setStartError] = useState<string | null>(null);
  const { notify } = useToast();

  useEffect(() => {
    let active = true;
    void api.listProjects().then((items) => {
      if (!active) return;
      setProjects(items);
      if (!projectId && items.length) setProjectId(String(items[0].id));
    }).catch((reason: unknown) => active && setProjectError(reason instanceof Error ? reason.message : "Unable to load projects."));
    return () => { active = false; };
  }, []);

  useEffect(() => {
    let active = true;
    void api.listEvaluationMetrics()
      .then((items) => {
        if (!active) return;
        setEvaluationMetrics(items);
        setSelectedMetricNames(items.map((metric) => metric.name));
      })
      .catch((reason: unknown) => {
        if (active) {
          setMetricsError(
            reason instanceof Error
              ? reason.message
              : "Unable to load evaluation metrics.",
          );
        }
      });
    return () => { active = false; };
  }, []);

  useEffect(() => {
    if (!projectId) {
      setDatasets([]);
      setModels([]);
      setDatasetId("");
      setSelectedModels([]);
      return;
    }
    let active = true;
    setResourcesLoading(true);
    setResourcesError(null);
    setDatasetId("");
    setSelectedModels([]);
    void Promise.all([api.listDatasets(Number(projectId)), api.listModels(Number(projectId))])
      .then(([nextDatasets, nextModels]) => {
        if (!active) return;
        setDatasets(nextDatasets);
        setModels(nextModels);
      })
      .catch((reason: unknown) => active && setResourcesError(reason instanceof Error ? reason.message : "Unable to load project resources."))
      .finally(() => active && setResourcesLoading(false));
    return () => { active = false; };
  }, [projectId]);

  function toggleModel(id: number) {
    setSelectedModels((current) => current.includes(id) ? current.filter((value) => value !== id) : [...current, id]);
  }

  function toggleMetric(name: string) {
    setSelectedMetricNames((current) => current.includes(name)
      ? current.filter((value) => value !== name)
      : [...current, name]);
  }

  async function startEvaluation(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!projectId || !datasetId || selectedModels.length === 0 || selectedMetricNames.length === 0) return;
    setStarting(true);
    setStartError(null);
    try {
      const workflow = await api.startOrchestration(Number(projectId), {
        dataset_id: Number(datasetId),
        model_config_ids: selectedModels,
        metric_names: selectedMetricNames,
      });
      const projectName = projects?.find((project) => project.id === Number(projectId))?.name ?? `Project #${projectId}`;
      try {
        trackWorkflow({ id: workflow.id, projectId: Number(projectId), projectName, startedAt: workflow.created_at });
        notify("Evaluation workflow started", "success", `Workflow #${workflow.id} is now queued.`);
      } catch (reason) {
        const detail = reason instanceof Error ? reason.message : "Browser storage is unavailable.";
        notify("Evaluation workflow started", "info", `Workflow #${workflow.id} is running, but browser history could not be saved: ${detail}`);
      }
      navigate(`/evaluations/${workflow.id}`);
    } catch (reason) {
      setStartError(reason instanceof Error ? reason.message : "Unable to start evaluation.");
    } finally {
      setStarting(false);
    }
  }

  if (!projects && !projectError) return <LoadingState label="Loading project workspaces…" />;

  return (
    <>
      <PageHeader eyebrow="ORCHESTRATION" title="Start an evaluation" description="Run selected models against the same dataset, then evaluate and compare their outputs." />
      {projectError && <ErrorState message={projectError} />}
      {projects?.length === 0 && <EmptyState title="Create a project to begin" description="Evaluation workflows use project-owned datasets and model configurations." icon={Sparkles} action={<Link className="button button-primary" to="/projects">Create a project</Link>} />}
      {projects && projects.length > 0 && (
        <form className="evaluation-builder" onSubmit={startEvaluation}>
          <section className="panel builder-panel">
            <div className="builder-step"><span>01</span><div><h2>Choose a project</h2><p>Select the workspace containing your evaluation assets.</p></div></div>
            <Field label="Project workspace">
              <select className="text-input" value={projectId} onChange={(event) => setProjectId(event.target.value)} required>
                <option value="" disabled>Select a project</option>
                {projects.map((project) => <option value={project.id} key={project.id}>{project.name}</option>)}
              </select>
            </Field>
          </section>

          <section className="panel builder-panel">
            <div className="builder-step"><span>02</span><div><h2>Select a dataset</h2><p>Each model will receive the same test cases.</p></div></div>
            {resourcesLoading ? <LoadingState label="Loading project datasets…" /> : resourcesError ? <ErrorState message={resourcesError} /> : datasets.length === 0 ? <EmptyState title="No datasets available" description="Upload a CSV dataset before starting a run." icon={Database} action={<Link className="button button-secondary" to={`/datasets?project=${projectId}`}>Upload a dataset</Link>} /> : (
              <div className="choice-grid">
                {datasets.map((dataset) => (
                  <label className={`choice-card ${datasetId === String(dataset.id) ? "choice-card-selected" : ""}`} key={dataset.id}>
                    <input type="radio" name="dataset" value={dataset.id} checked={datasetId === String(dataset.id)} onChange={(event) => setDatasetId(event.target.value)} />
                    <span className="choice-icon violet"><Database size={18} /></span>
                    <span className="choice-copy"><strong>{dataset.name}</strong><small>{dataset.test_case_count} test cases · {dataset.original_filename}</small></span>
                    <span className="choice-check"><Check size={14} /></span>
                  </label>
                ))}
              </div>
            )}
          </section>

          <section className="panel builder-panel">
            <div className="builder-step"><span>03</span><div><h2>Choose models</h2><p>Select one or more configurations to evaluate side by side.</p></div></div>
            {resourcesLoading ? <LoadingState label="Loading model configurations…" /> : resourcesError ? null : models.length === 0 ? <EmptyState title="No models available" description="Add at least one model configuration to this project." icon={Layers3} action={<Link className="button button-secondary" to={`/models?project=${projectId}`}>Configure a model</Link>} /> : (
              <div className="choice-grid">
                {models.map((model) => {
                  const checked = selectedModels.includes(model.id);
                  return (
                    <label className={`choice-card ${checked ? "choice-card-selected" : ""}`} key={model.id}>
                      <input type="checkbox" checked={checked} onChange={() => toggleModel(model.id)} />
                      <span className="choice-icon green"><Layers3 size={18} /></span>
                      <span className="choice-copy"><strong>{model.name}</strong><small>{model.provider} · {model.model_identifier}</small></span>
                      <span className="choice-check"><Check size={14} /></span>
                    </label>
                  );
                })}
              </div>
            )}
          </section>

          <section className="panel builder-panel">
            <div className="builder-step"><span>04</span><div><h2>Select Evaluation Metrics</h2><p>Choose the metrics to run for each successful model response.</p></div></div>
            {metricsError ? <ErrorState message={metricsError} /> : evaluationMetrics === null ? <LoadingState label="Loading evaluation metrics…" /> : (
              <>
                <div className="builder-actions">
                  <Button
                    type="button"
                    variant="secondary"
                    className="small-button"
                    onClick={() => setSelectedMetricNames(evaluationMetrics.map((metric) => metric.name))}
                  >
                    Select All
                  </Button>
                  <Button
                    type="button"
                    variant="secondary"
                    className="small-button"
                    onClick={() => setSelectedMetricNames([])}
                  >
                    Clear All
                  </Button>
                </div>
                <div className="choice-grid">
                  {evaluationMetrics.map((metric) => {
                    const checked = selectedMetricNames.includes(metric.name);
                    return (
                      <label className={`choice-card metric-choice-card ${checked ? "choice-card-selected" : ""}`} key={metric.name}>
                        <input
                          type="checkbox"
                          checked={checked}
                          onChange={() => toggleMetric(metric.name)}
                        />
                        <span className="choice-copy">
                          <strong>{metric.label}</strong>
                          <small>{metric.description}</small>
                        </span>
                        <span className="choice-check"><Check size={14} /></span>
                      </label>
                    );
                  })}
                </div>
                {selectedMetricNames.length === 0 && <p role="status">Choose at least one evaluation metric to start.</p>}
              </>
            )}
          </section>

          <aside className="evaluation-notice"><Sparkles size={17} /><span>EvalSuite runs generation and evaluation sequentially. Provider calls and judge usage may incur charges.</span></aside>
          {startError && <ErrorState message={startError} />}
          <div className="builder-submit">
            <div><strong>{selectedModels.length} model{selectedModels.length === 1 ? "" : "s"} selected</strong><span>{datasetId ? datasets.find((dataset) => String(dataset.id) === datasetId)?.test_case_count ?? 0 : 0} test cases · {selectedMetricNames.length} metrics selected</span></div>
            <Button disabled={starting || resourcesLoading || !evaluationMetrics || !!metricsError || !projectId || !datasetId || !selectedModels.length || !selectedMetricNames.length}>
              {starting ? <><LoaderCircle size={16} className="spin" /> Starting workflow…</> : <><CirclePlay size={17} /> Start full evaluation <ArrowRight size={16} /></>}
            </Button>
          </div>
        </form>
      )}
    </>
  );
}
