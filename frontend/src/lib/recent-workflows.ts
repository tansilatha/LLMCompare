export interface TrackedWorkflow {
  id: number;
  projectId: number;
  projectName: string;
  startedAt: string;
}

const STORAGE_KEY = "evalsuite.recent-workflows";
const MAX_TRACKED_WORKFLOWS = 20;

export function readTrackedWorkflows(): TrackedWorkflow[] {
  try {
    const parsed: unknown = JSON.parse(
      window.localStorage.getItem(STORAGE_KEY) ?? "[]",
    );
    if (!Array.isArray(parsed)) return [];
    return parsed.filter(
      (item): item is TrackedWorkflow =>
        typeof item === "object" &&
        item !== null &&
        "id" in item &&
        typeof item.id === "number" &&
        "projectId" in item &&
        typeof item.projectId === "number" &&
        "projectName" in item &&
        typeof item.projectName === "string" &&
        "startedAt" in item &&
        typeof item.startedAt === "string",
    );
  } catch {
    return [];
  }
}

export function trackWorkflow(workflow: TrackedWorkflow): void {
  const remaining = readTrackedWorkflows().filter(
    (item) => item.id !== workflow.id,
  );
  window.localStorage.setItem(
    STORAGE_KEY,
    JSON.stringify([workflow, ...remaining].slice(0, MAX_TRACKED_WORKFLOWS)),
  );
}
