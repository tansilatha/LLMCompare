import { useState } from "react";
import { ArrowRight, Boxes, FolderPlus, Plus, Trash2 } from "lucide-react";
import { Link } from "react-router-dom";
import { api } from "../api/client";
import type { Project } from "../api/types";
import { Button, EmptyState, ErrorState, Field, LoadingState, PageHeader } from "../components/ui";
import { useApiData } from "../hooks/useApiData";
import { useToast } from "../context/ToastContext";
import { formatDate } from "../lib/format";

export function ProjectsPage() {
  const { data: projects, error, loading, refresh } = useApiData(() => api.listProjects(), []);
  const { notify } = useToast();
  const [creating, setCreating] = useState(false);
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const [busy, setBusy] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);

  async function createProject(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!name.trim()) return;
    setBusy(true);
    setActionError(null);
    try {
      await api.createProject({ name: name.trim(), description: description.trim() || null });
      setName("");
      setDescription("");
      setCreating(false);
      refresh();
      notify("Project created", "success");
    } catch (reason) {
      setActionError(reason instanceof Error ? reason.message : "Could not create project.");
    } finally {
      setBusy(false);
    }
  }

  async function deleteProject(project: Project) {
    if (!window.confirm(`Delete “${project.name}”? This cannot be undone.`)) return;
    setActionError(null);
    try {
      await api.deleteProject(project.id);
      refresh();
      notify("Project deleted", "success");
    } catch (reason) {
      const message = reason instanceof Error ? reason.message : "Could not delete project.";
      setActionError(message);
      notify("Unable to delete project", "error", message);
    }
  }

  return (
    <>
      <PageHeader
        eyebrow="WORKSPACES"
        title="Projects"
        description="Keep datasets, model configurations, and evaluation runs organized."
        action={<Button onClick={() => setCreating((value) => !value)}><Plus size={17} /> New project</Button>}
      />
      {creating && (
        <form className="panel form-panel compact-form" onSubmit={createProject}>
          <div className="form-panel-title"><FolderPlus size={19} /><div><h2>Create a project</h2><p>Start a workspace for one evaluation initiative.</p></div></div>
          <div className="form-grid two-columns">
            <Field label="Project name"><input className="text-input" value={name} onChange={(event) => setName(event.target.value)} maxLength={255} required placeholder="e.g. Support assistant evaluation" /></Field>
            <Field label="Description" hint="Optional"><input className="text-input" value={description} onChange={(event) => setDescription(event.target.value)} placeholder="What are you evaluating?" /></Field>
          </div>
          {actionError && <ErrorState message={actionError} />}
          <div className="form-actions"><Button type="button" variant="ghost" onClick={() => setCreating(false)}>Cancel</Button><Button disabled={busy || !name.trim()}>{busy ? "Creating…" : "Create project"}</Button></div>
        </form>
      )}
      {!creating && actionError && <ErrorState message={actionError} />}
      {loading && <LoadingState label="Loading projects…" />}
      {error && <ErrorState message={error} onRetry={refresh} />}
      {!loading && !error && !creating && (projects?.length ?? 0) === 0 && (
        <EmptyState title="Your first project starts here" description="Projects keep a dataset, model setup, and evaluation history together." icon={Boxes} action={<Button onClick={() => setCreating(true)}><Plus size={16} /> Create a project</Button>} />
      )}
      {!loading && !error && (projects?.length ?? 0) > 0 && (
        <div className="project-grid">
          {projects?.map((project, index) => (
            <article className="project-card" key={project.id}>
              <div className="project-card-top">
                <div className={`project-mark project-mark-${index % 4}`}><Boxes size={20} /></div>
                <button className="icon-button project-menu" aria-label={`Delete ${project.name}`} onClick={() => void deleteProject(project)}><Trash2 size={16} /></button>
              </div>
              <Link to={`/projects/${project.id}`} className="project-card-title">{project.name}</Link>
              <p>{project.description || "No project description yet."}</p>
              <div className="project-card-footer">
                <span>Created {formatDate(project.created_at)}</span>
                <Link to={`/projects/${project.id}`} className="project-open">Open <ArrowRight size={15} /></Link>
              </div>
            </article>
          ))}
        </div>
      )}
    </>
  );
}
