import { useEffect, useState } from "react";
import { CheckCircle2, CircleHelp, Layers3, Pencil, Plus, Server, Trash2, X } from "lucide-react";
import { Link, useSearchParams } from "react-router-dom";
import { api } from "../api/client";
import type { ModelConfig, ModelConfigInput, Project } from "../api/types";
import { Button, EmptyState, ErrorState, Field, LoadingState, PageHeader, StatusBadge } from "../components/ui";
import { useToast } from "../context/ToastContext";

const EMPTY_MODEL: ModelConfigInput = { name: "", provider: "", model_identifier: "", api_base_url: null, input_token_price: null, output_token_price: null, currency: "USD", parameters: {} };

export function ModelsPage() {
  const [searchParams] = useSearchParams();
  const [projects, setProjects] = useState<Project[] | null>(null);
  const [projectError, setProjectError] = useState<string | null>(null);
  const [projectId, setProjectId] = useState(searchParams.get("project") ?? "");
  const [models, setModels] = useState<ModelConfig[] | null>(null);
  const [loadingModels, setLoadingModels] = useState(false);
  const [modelsError, setModelsError] = useState<string | null>(null);
  const [reload, setReload] = useState(0);
  const [editingId, setEditingId] = useState<number | null>(null);
  const [showForm, setShowForm] = useState(false);
  const [form, setForm] = useState<ModelConfigInput>(EMPTY_MODEL);
  const [parametersText, setParametersText] = useState("{}");
  const [formError, setFormError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [testingId, setTestingId] = useState<number | null>(null);
  const [testingDraft, setTestingDraft] = useState(false);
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
    if (!projectId) { setModels([]); return; }
    let active = true;
    setLoadingModels(true);
    setModelsError(null);
    void api.listModels(Number(projectId)).then((items) => active && setModels(items))
      .catch((reason: unknown) => active && setModelsError(reason instanceof Error ? reason.message : "Unable to load model configurations."))
      .finally(() => active && setLoadingModels(false));
    return () => { active = false; };
  }, [projectId, reload]);

  function startCreate() {
    setEditingId(null);
    setShowForm(true);
    setForm(EMPTY_MODEL);
    setParametersText("{}");
    setFormError(null);
  }

  function startEdit(model: ModelConfig) {
    setEditingId(model.id);
    setShowForm(true);
    setForm({ name: model.name, provider: model.provider, model_identifier: model.model_identifier, api_base_url: model.api_base_url, input_token_price: model.input_token_price, output_token_price: model.output_token_price, currency: model.currency, parameters: model.parameters });
    setParametersText(JSON.stringify(model.parameters, null, 2));
    setFormError(null);
  }

  async function saveModel(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!projectId) return;
    let parameters: Record<string, unknown>;
    try {
      const parsed: unknown = JSON.parse(parametersText);
      if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) {
        throw new Error("Parameters must be a JSON object.");
      }
      parameters = parsed as Record<string, unknown>;
    } catch (reason) {
      setFormError(reason instanceof Error ? reason.message : "Parameters must be valid JSON.");
      return;
    }
    const payload: ModelConfigInput = { ...form, name: form.name.trim(), provider: form.provider.trim(), model_identifier: form.model_identifier.trim(), api_base_url: form.api_base_url?.trim() || null, parameters };
    if (!payload.api_key) delete payload.api_key;
    if (!payload.name || !payload.provider || !payload.model_identifier) {
      setFormError("Name, provider, and model identifier are required.");
      return;
    }
    setSaving(true);
    setFormError(null);
    try {
      if (editingId) await api.updateModel(editingId, payload);
      else await api.createModel(Number(projectId), payload);
      setEditingId(null);
      setShowForm(false);
      setForm(EMPTY_MODEL);
      setReload((value) => value + 1);
      notify(editingId ? "Model configuration updated" : "Model configuration added", "success");
    } catch (reason) {
      setFormError(reason instanceof Error ? reason.message : "Could not save model configuration.");
    } finally {
      setSaving(false);
    }
  }

  async function testDraftConnection() {
    if (!form.provider.trim() || !form.model_identifier.trim()) {
      setFormError("Provider and model identifier are required to test the connection.");
      return;
    }
    if (!window.confirm(`Send a test prompt to ${form.model_identifier.trim()}? This makes a real provider request and may incur usage charges. The unsaved configuration will not be stored.`)) return;

    let parameters: Record<string, unknown>;
    try {
      const parsed: unknown = JSON.parse(parametersText);
      if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) {
        throw new Error("Parameters must be a JSON object.");
      }
      parameters = parsed as Record<string, unknown>;
    } catch (reason) {
      setFormError(reason instanceof Error ? reason.message : "Parameters must be valid JSON.");
      return;
    }

    const payload = {
      provider: form.provider.trim(),
      model_identifier: form.model_identifier.trim(),
      api_base_url: form.api_base_url?.trim() || null,
      parameters,
      ...(form.api_key ? { api_key: form.api_key } : {}),
    };
    setTestingDraft(true);
    setFormError(null);
    try {
      const result = await api.testModelConnectionDraft(payload, editingId ?? undefined);
      notify("Connection successful", "success", `${result.model_identifier} responded in ${Math.round(result.duration_ms)} ms. The configuration was not saved.`);
    } catch (reason) {
      setFormError(reason instanceof Error ? reason.message : "Connection test failed. Check the endpoint, model, and API key.");
    } finally {
      setTestingDraft(false);
    }
  }

  async function removeModel(model: ModelConfig) {
    if (!window.confirm(`Delete model configuration “${model.name}”?`)) return;
    try {
      await api.deleteModel(model.id);
      setReload((value) => value + 1);
      notify("Model configuration deleted", "success");
    } catch (reason) {
      notify("Unable to delete model", "error", reason instanceof Error ? reason.message : "Please try again.");
    }
  }

  async function testConnection(model: ModelConfig) {
    if (!window.confirm(`Send a test prompt to ${model.model_identifier}? This makes a real provider request and may incur usage charges.`)) return;
    setTestingId(model.id);
    try {
      const result = await api.testModelConnection(model.id);
      notify("Connection successful", "success", `${model.model_identifier} responded in ${Math.round(result.duration_ms)} ms.`);
    } catch (reason) {
      notify("Connection test failed", "error", reason instanceof Error ? reason.message : "Please check provider configuration.");
    } finally {
      setTestingId(null);
    }
  }

  return (
    <>
      <PageHeader eyebrow="MODEL REGISTRY" title="Model configurations" description="Connect models using provider credentials and custom OpenAI-compatible endpoints." action={projectId ? <Button onClick={startCreate}><Plus size={16} /> Add model</Button> : undefined} />
      {projectError && <ErrorState message={projectError} />}
      {!projects && !projectError && <LoadingState label="Loading projects…" />}
      {projects && projects.length > 0 && <div className="dataset-project-select"><label className="field dataset-project-field"><span className="field-label">Project workspace</span><select className="text-input" value={projectId} onChange={(event) => { setProjectId(event.target.value); setEditingId(null); setShowForm(false); setForm(EMPTY_MODEL); }} >{projects.map((project) => <option key={project.id} value={project.id}>{project.name}</option>)}</select></label><Link className="subtle-link" to={`/projects/${projectId}`}>Open project</Link></div>}
      {projects?.length === 0 && <EmptyState title="Create a project first" description="Model configurations are scoped to a project." icon={Server} action={<Link className="button button-primary" to="/projects">Go to projects</Link>} />}

      {projectId && !showForm && (
        <div className="model-guidance"><CircleHelp size={17} /><span>Use a LiteLLM model identifier. Model API keys are encrypted by the backend and are never returned by the API; the evaluation judge remains separately configured on the backend.</span></div>
      )}
      {projectId && showForm && (
        <form className="panel form-panel model-form" onSubmit={saveModel}>
          <div className="form-panel-title"><Layers3 size={19} /><div><h2>{editingId ? "Edit model configuration" : "Add model configuration"}</h2><p>Model keys are encrypted before storage. The evaluation judge uses separate backend credentials.</p></div></div>
          <div className="form-grid three-columns">
            <Field label="Display name"><input className="text-input" value={form.name} onChange={(event) => setForm({ ...form, name: event.target.value })} required maxLength={255} placeholder="Production assistant" /></Field>
            <Field label="Provider"><input className="text-input" value={form.provider} onChange={(event) => setForm({ ...form, provider: event.target.value })} required maxLength={255} placeholder="OpenAI" /></Field>
            <Field label="Model identifier"><input className="text-input" value={form.model_identifier} onChange={(event) => setForm({ ...form, model_identifier: event.target.value })} required maxLength={255} placeholder="openai/gpt-4o-mini" /></Field>
          </div>
          <div className="form-grid two-columns">
            <Field label="API Base URL / Endpoint" hint="Optional for the provider default; set this for custom OpenAI-compatible services."><input className="text-input" type="url" value={form.api_base_url ?? ""} onChange={(event) => setForm({ ...form, api_base_url: event.target.value || null })} maxLength={2048} placeholder="https://api.example.com/v1" /></Field>
            <Field label="API Key" hint={editingId ? "Leave blank to keep the saved key. A newly entered key replaces it." : "Sent securely to the backend and encrypted before storage."}><input className="text-input" type="password" autoComplete="new-password" value={form.api_key ?? ""} onChange={(event) => setForm({ ...form, api_key: event.target.value })} placeholder={models?.find((model) => model.id === editingId)?.api_key_configured ? "A key is saved; enter a new one to replace it" : "Provider API key"} /></Field>
          </div>
          <div className="form-grid three-columns">
            <Field label="Input token price" hint="Optional price per 1 million input tokens. Leave blank when unknown.">
              <input className="text-input" type="number" min="0" step="any" value={form.input_token_price ?? ""} onChange={(event) => setForm({ ...form, input_token_price: event.target.value === "" ? null : Number(event.target.value) })} placeholder="Not configured" />
            </Field>
            <Field label="Output token price" hint="Optional price per 1 million output tokens. Leave blank when unknown.">
              <input className="text-input" type="number" min="0" step="any" value={form.output_token_price ?? ""} onChange={(event) => setForm({ ...form, output_token_price: event.target.value === "" ? null : Number(event.target.value) })} placeholder="Not configured" />
            </Field>
            <Field label="Currency" hint="Three-letter currency code. No currency conversion is performed.">
              <input className="text-input" value={form.currency} onChange={(event) => setForm({ ...form, currency: event.target.value.toUpperCase() })} maxLength={3} minLength={3} required />
            </Field>
          </div>
          <Field label="Model parameters (JSON)" hint="Optional provider/model parameters. Secret, key, token, or credential fields are rejected by the API."><textarea className="text-input code-input" value={parametersText} onChange={(event) => setParametersText(event.target.value)} rows={5} spellCheck={false} /></Field>
          {formError && <ErrorState message={formError} />}
          <div className="form-actions"><Button type="button" variant="ghost" onClick={() => { setShowForm(false); setForm(EMPTY_MODEL); }}><X size={15} /> Cancel</Button><Button type="button" variant="secondary" disabled={saving || testingDraft} onClick={() => void testDraftConnection()}><CheckCircle2 size={15} />{testingDraft ? "Testing…" : "Test connection"}</Button><Button disabled={saving || testingDraft}>{saving ? "Saving…" : editingId ? "Save changes" : "Add model"}</Button></div>
        </form>
      )}

      {projectId && models?.length === 0 && !loadingModels && !showForm && <EmptyState title="No models configured" description="Add a model identifier to make it available for comparisons." icon={Layers3} action={<Button onClick={startCreate}><Plus size={16} /> Add a model</Button>} />}
      {loadingModels && <LoadingState label="Loading model configurations…" />}
      {modelsError && <ErrorState message={modelsError} onRetry={() => setReload((value) => value + 1)} />}
      {models && models.length > 0 && (
        <div className="model-card-grid">
          {models.map((model, index) => (
            <article className="model-card" key={model.id}>
              <div className="model-card-heading"><span className={`model-provider-icon provider-${index % 4}`}><Layers3 size={19} /></span><div className="model-title"><strong>{model.name}</strong><small>{model.provider}</small></div><span className="model-index">M{String(index + 1).padStart(2, "0")}</span></div>
              <div className="model-identifier">{model.model_identifier}</div>
              {model.api_base_url && <div className="model-identifier">{model.api_base_url}</div>}
              {(model.input_token_price !== null || model.output_token_price !== null) && <div className="model-identifier">Pricing ({model.currency}/1M tokens): input {model.input_token_price ?? "unavailable"} · output {model.output_token_price ?? "unavailable"}</div>}
              <div className="model-card-meta"><span><StatusBadge status="ready" /> {model.api_key_configured ? "Per-model key set" : "No per-model key"}</span><span>Updated {new Date(model.updated_at).toLocaleDateString()}</span></div>
              <div className="model-card-actions">
                <Button variant="secondary" className="small-button" onClick={() => void testConnection(model)} disabled={testingId === model.id}><CheckCircle2 size={14} />{testingId === model.id ? "Testing…" : "Test connection"}</Button>
                <Button variant="ghost" className="small-button" onClick={() => startEdit(model)}><Pencil size={14} /> Edit</Button>
                <button className="icon-button danger-icon" onClick={() => void removeModel(model)} aria-label={`Delete ${model.name}`}><Trash2 size={15} /></button>
              </div>
            </article>
          ))}
        </div>
      )}
    </>
  );
}
