import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { AppShell } from "./components/AppShell";
import { ToastProvider } from "./context/ToastContext";
import { ComparisonsPage } from "./pages/ComparisonsPage";
import { ComparisonDetailPage } from "./pages/ComparisonDetailPage";
import { DashboardPage } from "./pages/DashboardPage";
import { DatasetDetailPage } from "./pages/DatasetDetailPage";
import { DatasetsPage } from "./pages/DatasetsPage";
import { EvaluationDetailPage } from "./pages/EvaluationDetailPage";
import { EvaluationJobDetailPage } from "./pages/EvaluationJobDetailPage";
import { EvaluationResultsPage } from "./pages/EvaluationResultsPage";
import { EvaluationsPage } from "./pages/EvaluationsPage";
import { ModelsPage } from "./pages/ModelsPage";
import { ProjectDetailPage } from "./pages/ProjectDetailPage";
import { ProjectsPage } from "./pages/ProjectsPage";

export function App() {
  return (
    <ToastProvider>
      <BrowserRouter>
        <Routes>
          <Route element={<AppShell />}>
            <Route index element={<DashboardPage />} />
            <Route path="projects" element={<ProjectsPage />} />
            <Route path="projects/:projectId" element={<ProjectDetailPage />} />
            <Route path="datasets" element={<DatasetsPage />} />
            <Route path="datasets/:datasetId" element={<DatasetDetailPage />} />
            <Route path="models" element={<ModelsPage />} />
            <Route path="evaluations" element={<EvaluationsPage />} />
            <Route
              path="evaluations/jobs/:evaluationId/:runId"
              element={<EvaluationJobDetailPage />}
            />
            <Route
              path="evaluations/:orchestrationId"
              element={<EvaluationDetailPage />}
            />
            <Route
              path="evaluations/:orchestrationId/results"
              element={<EvaluationResultsPage />}
            />
            <Route path="comparisons" element={<ComparisonsPage />} />
            <Route
              path="comparisons/:orchestrationId"
              element={<ComparisonDetailPage />}
            />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Route>
        </Routes>
      </BrowserRouter>
    </ToastProvider>
  );
}
