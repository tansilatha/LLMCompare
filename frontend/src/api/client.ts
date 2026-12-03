import type {
  Dataset,
  DashboardInsightsResponse,
  EvaluationJob,
  EvaluationMetric,
  EvaluationSummaryResponse,
  EvaluationOrchestration,
  EvaluationOrchestrationResults,
  EvaluationRun,
  ModelComparisonResponse,
  ModelConfig,
  ModelConfigInput,
  ModelConnectionDraftInput,
  ModelConnectionDraftResponse,
  ModelConnectionResponse,
  Project,
  RecommendationResponse,
  TestCase,
  TestCaseComparisonPage,
} from "./types";

const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || "/api").replace(
  /\/$/,
  "",
);

type RequestOptions = Omit<RequestInit, "body"> & {
  body?: BodyInit | object | null;
};

export class ApiError extends Error {
  readonly status: number;

  constructor(
    message: string,
    status: number,
  ) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

function formatDetail(detail: unknown): string {
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    return detail
      .map((item) => {
        if (typeof item !== "object" || item === null) return String(item);
        const error = item as { loc?: unknown[]; msg?: unknown };
        const location = Array.isArray(error.loc)
          ? error.loc.filter((part) => part !== "body").join(".")
          : "";
        return [location, error.msg ?? "Invalid value"].filter(Boolean).join(": ");
      })
      .join(" · ");
  }
  if (typeof detail === "object" && detail !== null && "error" in detail) {
    const error = (detail as { error?: { message?: unknown } }).error;
    if (typeof error?.message === "string") return error.message;
  }
  return "The request could not be completed.";
}

async function request<T>(
  path: string,
  init: RequestOptions = {},
): Promise<T> {
  const isFormData = init.body instanceof FormData;
  const headers = new Headers(init.headers);
  if (init.body !== undefined && init.body !== null && !isFormData) {
    headers.set("Content-Type", "application/json");
  }

  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, {
      ...init,
      headers,
      body:
        init.body === undefined || init.body === null || isFormData
          ? (init.body as BodyInit | null | undefined)
          : JSON.stringify(init.body),
    });
  } catch {
    throw new ApiError(
      "Cannot reach the EvalSuite API. Check that the backend is running.",
      0,
    );
  }

  const contentType = response.headers.get("content-type") ?? "";
  const payload: unknown = contentType.includes("application/json")
    ? await response.json().catch(() => null)
    : await response.text().catch(() => "");

  if (!response.ok) {
    const detail =
      typeof payload === "object" && payload !== null && "detail" in payload
        ? (payload as { detail: unknown }).detail
        : payload;
    throw new ApiError(formatDetail(detail), response.status);
  }
  return payload as T;
}

const json = (method: string, body?: object): RequestOptions => ({
  method,
  ...(body === undefined ? {} : { body }),
});

export const api = {
  health: () => request<{ status: string }>("/health"),
  getDashboardInsights: () =>
    request<DashboardInsightsResponse>("/dashboard/insights"),
  listProjects: () => request<Project[]>("/projects"),
  getProject: (projectId: number) => request<Project>(`/projects/${projectId}`),
  createProject: (body: { name: string; description: string | null }) =>
    request<Project>("/projects", json("POST", body)),
  updateProject: (
    projectId: number,
    body: { name: string; description: string | null },
  ) => request<Project>(`/projects/${projectId}`, json("PUT", body)),
  deleteProject: (projectId: number) =>
    request<{ message: string }>(`/projects/${projectId}`, { method: "DELETE" }),
  listDatasets: (projectId: number) =>
    request<Dataset[]>(`/projects/${projectId}/datasets`),
  getDataset: (datasetId: number) => request<Dataset>(`/datasets/${datasetId}`),
  listTestCases: (datasetId: number) =>
    request<TestCase[]>(`/datasets/${datasetId}/test-cases`),
  uploadDataset: (projectId: number, form: FormData) =>
    request<Dataset>(`/projects/${projectId}/datasets`, {
      method: "POST",
      body: form,
    }),
  listModels: (projectId: number) =>
    request<ModelConfig[]>(`/projects/${projectId}/model-configs`),
  createModel: (projectId: number, body: ModelConfigInput) =>
    request<ModelConfig>(
      `/projects/${projectId}/model-configs`,
      json("POST", body),
    ),
  updateModel: (modelId: number, body: ModelConfigInput) =>
    request<ModelConfig>(`/model-configs/${modelId}`, json("PUT", body)),
  deleteModel: (modelId: number) =>
    request<{ message: string }>(`/model-configs/${modelId}`, {
      method: "DELETE",
    }),
  testModelConnection: (modelId: number) =>
    request<ModelConnectionResponse>(
      `/model-configs/${modelId}/test-connection`,
      { method: "POST" },
    ),
  testModelConnectionDraft: (
    body: ModelConnectionDraftInput,
    modelId?: number,
  ) =>
    request<ModelConnectionDraftResponse>(
      modelId
        ? `/model-configs/${modelId}/test-connection-draft`
        : "/model-configs/test-connection",
      json("POST", body),
    ),
  listRuns: (projectId: number) =>
    request<EvaluationRun[]>(`/projects/${projectId}/evaluation-runs`),
  getRun: (runId: number) => request<EvaluationRun>(`/evaluation-runs/${runId}`),
  getEvaluation: (evaluationId: number) =>
    request<EvaluationJob>(`/evaluations/${evaluationId}`),
  getEvaluationSummary: (evaluationId: number) =>
    request<EvaluationSummaryResponse>(`/evaluations/${evaluationId}/summary`),
  listEvaluationMetrics: () =>
    request<EvaluationMetric[]>("/evaluation-metrics"),
  startOrchestration: (
    projectId: number,
    body: {
      dataset_id: number;
      model_config_ids: number[];
      metric_names: string[];
    },
  ) =>
    request<EvaluationOrchestration>(
      `/projects/${projectId}/evaluation-orchestrations`,
      json("POST", body),
    ),
  getOrchestration: (orchestrationId: number) =>
    request<EvaluationOrchestration>(
      `/evaluation-orchestrations/${orchestrationId}`,
    ),
  getOrchestrationResults: (orchestrationId: number) =>
    request<EvaluationOrchestrationResults>(
      `/evaluation-orchestrations/${orchestrationId}/results`,
    ),
  getComparison: (evaluationId: number) =>
    request<ModelComparisonResponse>(
      `/evaluations/${evaluationId}/comparison`,
    ),
  getRecommendations: (evaluationId: number) =>
    request<RecommendationResponse>(
      `/evaluations/${evaluationId}/recommendations`,
    ),
  getTestCaseComparison: (
    evaluationId: number,
    options: {
      limit: number;
      offset: number;
      testCaseId?: number;
      metricName?: string;
    },
  ) => {
    const params = new URLSearchParams({
      limit: String(options.limit),
      offset: String(options.offset),
    });
    if (options.testCaseId) {
      params.set("test_case_id", String(options.testCaseId));
    }
    if (options.metricName) {
      params.set("metric_name", options.metricName);
    }
    return request<TestCaseComparisonPage>(
      `/evaluations/${evaluationId}/comparison/test-cases?${params.toString()}`,
    );
  },
};
