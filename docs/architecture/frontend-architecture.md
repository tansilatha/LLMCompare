# Frontend architecture

The frontend is a React 19 and TypeScript single-page application built with Vite. Its source is under `frontend/src/`; `main.tsx` mounts `App`, which provides toast context and React Router routes within the shared `AppShell`.

```mermaid
flowchart TB
    main[main.tsx]
    app[App.tsx and React Router]
    shell[AppShell and shared UI]
    pages[Feature pages]
    hooks[useApiData hook]
    client[Typed API client]
    types[API TypeScript contracts]
    context[ToastContext]
    libs[Formatting and recent-workflow helpers]
    vite[Vite development server]
    proxy[Development proxy /api]
    api[FastAPI backend]

    main --> app
    app --> shell
    shell --> pages
    pages --> hooks
    pages --> client
    client --> types
    pages --> context
    pages --> libs
    client --> vite
    vite --> proxy
    proxy --> api
    api --> proxy
    proxy --> client
```

## Pages and routes

| Route | Page and responsibility |
| --- | --- |
| `/` | `DashboardPage`: persisted overview, activity, trends, and latest comparison |
| `/projects`, `/projects/:projectId` | Project list and project details |
| `/datasets`, `/datasets/:datasetId` | CSV upload, project dataset list, and read-only test cases |
| `/models` | Project-scoped model configuration forms and real connection tests |
| `/evaluations` | Project/dataset/model selection, metric selection, and orchestration start |
| `/evaluations/:orchestrationId` | Orchestration progress |
| `/evaluations/:orchestrationId/results` | Run results, aggregates, recommendations, and links to comparisons |
| `/evaluations/jobs/:evaluationId/:runId` | Direct evaluation-job details |
| `/comparisons`, `/comparisons/:orchestrationId` | Browser-listed workflows and model/per-test-case comparison |

Routes are declared in `App.tsx`. `AppShell` provides navigation, page labels, and a periodic `/health` check. Shared visual primitives are in `components/ui.tsx`; charts are in `components/DashboardCharts.tsx`; model aggregates are displayed by `components/ModelAggregateSummary.tsx`.

## API and state flow

`api/client.ts` owns the fetch wrapper, JSON/multipart serialization, typed endpoint methods, and `ApiError` formatting. Response/request types are in `api/types.ts`. `VITE_API_BASE_URL` defaults to `/api`; `vite.config.ts` proxies that prefix to `http://127.0.0.1:8000` and removes the prefix. This development proxy avoids needing a separate local CORS configuration.

Pages use React state/effects and the `useApiData` hook for request lifecycle state. Toast messages use `ToastContext`. `lib/format.ts` centralizes display formatting. `lib/recent-workflows.ts` stores browser-local shortcuts used by the Comparisons index; it is not the source of evaluation records. The dashboard and results load their evidence from the backend.

The UI displays recommendations from the backend recommendation endpoint on workflow results. It does not calculate an overall model score or call model providers directly. Provider connection tests and evaluation requests are initiated by user actions and may incur provider charges.

## Build commands

From `frontend/`, `npm ci` installs the lockfile-defined packages, `npm run typecheck` runs `tsc --noEmit`, and `npm run build` runs the typecheck followed by the Vite production build. See [local development setup](../setup/local-development.md).
