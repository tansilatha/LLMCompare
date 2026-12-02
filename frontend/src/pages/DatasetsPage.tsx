import { useEffect, useState } from "react";
import { ArrowRight, Database, FileUp, FolderOpen, Upload } from "lucide-react";
import { Link, useSearchParams } from "react-router-dom";
import { api } from "../api/client";
import type { Dataset, Project } from "../api/types";
import { Button, EmptyState, ErrorState, Field, LoadingState, PageHeader, SectionHeading } from "../components/ui";
import { useToast } from "../context/ToastContext";
import { formatDate } from "../lib/format";

export function DatasetsPage() {
  const [searchParams] = useSearchParams();
  const [projects, setProjects] = useState<Project[] | null>(null);
  const [projectError, setProjectError] = useState<string | null>(null);
  const [selectedProject, setSelectedProject] = useState(searchParams.get("project") ?? "");
  const [datasets, setDatasets] = useState<Dataset[] | null>(null);
  const [loadingDatasets, setLoadingDatasets] = useState(false);
  const [datasetError, setDatasetError] = useState<string | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [datasetName, setDatasetName] = useState("");
  const [taskType, setTaskType] = useState("");
  const [positiveLabel, setPositiveLabel] = useState("");
  const [uploading, setUploading] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [reload, setReload] = useState(0);
  const { notify } = useToast();

  useEffect(() => {
    let active = true;
    void api.listProjects().then((items) => {
      if (!active) return;
      setProjects(items);
      if (!selectedProject && items.length) setSelectedProject(String(items[0].id));
    }).catch((reason: unknown) => active && setProjectError(reason instanceof Error ? reason.message : "Unable to load projects."));
    return () => { active = false; };
  }, []);

  useEffect(() => {
    if (!selectedProject) {
      setDatasets([]);
      return;
    }
    let active = true;
    setLoadingDatasets(true);
    setDatasetError(null);
    void api.listDatasets(Number(selectedProject)).then((items) => active && setDatasets(items))
      .catch((reason: unknown) => active && setDatasetError(reason instanceof Error ? reason.message : "Unable to load datasets."))
      .finally(() => active && setLoadingDatasets(false));
    return () => { active = false; };
  }, [selectedProject, reload]);

  async function upload(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!file || !selectedProject) return;
    if (!file.name.toLowerCase().endsWith(".csv")) {
      setUploadError("Choose a CSV file. EvalSuite accepts UTF-8 CSV datasets.");
      return;
    }
    const form = new FormData();
    form.append("file", file);
    if (datasetName.trim()) form.append("name", datasetName.trim());
    if (taskType) form.append("task_type", taskType);
    if (positiveLabel.trim()) form.append("positive_label", positiveLabel.trim());
    setUploading(true);
    setUploadError(null);
    try {
      const created = await api.uploadDataset(Number(selectedProject), form);
      setFile(null);
      setDatasetName("");
      setTaskType("");
      setPositiveLabel("");
      setReload((value) => value + 1);
      notify("Dataset uploaded", "success", `${created.test_case_count} test cases are ready.`);
    } catch (reason) {
      setUploadError(reason instanceof Error ? reason.message : "Dataset upload failed.");
    } finally {
      setUploading(false);
    }
  }

  return (
    <>
      <PageHeader eyebrow="EVALUATION INPUTS" title="Datasets" description="Upload and inspect the test cases that will be sent to your models." />
      {projectError && <ErrorState message={projectError} />}
      {projects && projects.length > 0 && (
        <div className="dataset-project-select">
          <label className="field dataset-project-field"><span className="field-label">Project workspace</span>
            <select className="text-input" value={selectedProject} onChange={(event) => setSelectedProject(event.target.value)}>
              {projects.map((project) => <option value={project.id} key={project.id}>{project.name}</option>)}
            </select>
          </label>
          <Link className="subtle-link" to={`/projects/${selectedProject}`}>Open project <ArrowRight size={14} /></Link>
        </div>
      )}
      {!projects && !projectError && <LoadingState label="Loading projects…" />}
      {projects?.length === 0 && <EmptyState title="Create a project first" description="Datasets belong to a project workspace." icon={FolderOpen} action={<Link className="button button-primary" to="/projects">Go to projects</Link>} />}
      {selectedProject && projects && projects.length > 0 && (
        <div className="dataset-layout">
          <section className="panel upload-panel">
            <div className="upload-illustration"><FileUp size={23} /></div>
            <h2>Upload a dataset</h2>
            <p>One test case per row. Existing CSVs need only <code>input</code>; labels and RAG context are optional.</p>
            <form onSubmit={upload}>
              <Field label="Dataset name" hint="Optional. Defaults to the CSV filename.">
                <input className="text-input" value={datasetName} onChange={(event) => setDatasetName(event.target.value)} maxLength={255} placeholder="e.g. Support questions v1" />
              </Field>
              <Field label="Task type" hint="Optional. Choose classification to enable label-based metrics, or RAG for context-based evaluation.">
                <select className="text-input" value={taskType} onChange={(event) => setTaskType(event.target.value)}>
                  <option value="">Not specified</option>
                  <option value="qa">Question answering</option>
                  <option value="classification">Classification</option>
                  <option value="rag">RAG</option>
                </select>
              </Field>
              {taskType === "classification" && <Field label="Positive label" hint="Optional. Required to calculate binary precision, recall, and F1. Must match an expected_label in the CSV.">
                <input className="text-input" value={positiveLabel} onChange={(event) => setPositiveLabel(event.target.value)} maxLength={255} placeholder="e.g. positive" />
              </Field>}
              <label className="file-drop">
                <input key={file?.name ?? "empty-file"} type="file" accept=".csv,text/csv" onChange={(event) => setFile(event.target.files?.[0] ?? null)} />
                <span className="file-drop-icon"><Upload size={19} /></span>
                <strong>{file?.name ?? "Choose a CSV file"}</strong>
                <span>{file ? `${(file.size / 1024).toFixed(1)} KB · UTF-8` : "Click to browse · .csv files only"}</span>
              </label>
              {uploadError && <ErrorState message={uploadError} />}
              <Button className="upload-submit" disabled={!file || uploading}><Upload size={16} />{uploading ? "Uploading…" : "Upload dataset"}</Button>
            </form>
            <div className="csv-example">
              <div className="csv-example-heading">EXPECTED CSV FORMAT <span>CSV</span></div>
              <code>input,expected_output,expected_label,label_category,context<br />What is 2 + 2?,4,,,<br />Is this review positive?,,positive,sentiment,"[""The review expresses satisfaction.""]"</code>
            </div>
          </section>

          <section className="panel dataset-list-panel">
            <SectionHeading title="Project datasets" detail={`${datasets?.length ?? 0} datasets in this workspace`} />
            {loadingDatasets && <LoadingState label="Loading datasets…" />}
            {datasetError && <ErrorState message={datasetError} onRetry={() => setReload((value) => value + 1)} />}
            {!loadingDatasets && !datasetError && (datasets?.length ?? 0) === 0 && <EmptyState title="No datasets in this project" description="Upload your first CSV to make test cases available for evaluation." icon={Database} />}
            {!loadingDatasets && !datasetError && (datasets?.length ?? 0) > 0 && (
              <div className="dataset-cards">
                {datasets?.map((dataset) => (
                  <Link to={`/datasets/${dataset.id}`} className="dataset-card" key={dataset.id}>
                    <span className="dataset-icon"><Database size={18} /></span>
                    <span className="dataset-card-copy"><strong>{dataset.name}</strong><small>{dataset.original_filename}</small></span>
                    <span className="dataset-count"><strong>{dataset.test_case_count}</strong><small>cases</small></span>
                    <span className="dataset-date">{formatDate(dataset.uploaded_at)}</span>
                    <ArrowRight size={16} className="dataset-arrow" />
                  </Link>
                ))}
              </div>
            )}
          </section>
        </div>
      )}
    </>
  );
}
