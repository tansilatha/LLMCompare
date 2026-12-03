# EvalSuite

EvalSuite is an AI model evaluation and comparison platform. The backend supports project and dataset management, model configuration and execution, DeepEval evaluations, classification and RAG metrics, performance and cost aggregation, model comparison, and workflow tracking. The React frontend displays execution and evaluation results with explicit availability and missing-data states.

## Problem statement

Choosing a language model for an application requires more than checking one answer or comparing model names. EvalSuite provides a workflow for running the same dataset against configured models and reviewing persisted quality, reliability, latency, token usage, and cost evidence side by side.

## Key features

- Organize projects, upload CSV evaluation datasets, and configure multiple models.
- Select any non-empty subset of the backend's supported evaluation metrics for each run.
- Execute the same test cases across models and persist responses and request metadata.
- Evaluate generated responses with DeepEval quality and context-dependent metrics, and calculate classification metrics from labels.
- Review run-level metrics, performance and cost aggregates, per-case comparisons, dashboard insights, and recommendation evidence.
- Request deterministic recommendations from a completed evaluation without rerunning generation or metric evaluation.
- Represent missing, failed, pending, and not-applicable evidence explicitly; unknown pricing is never assumed to be zero.

## Documentation

- [Project overview](docs/project-overview.md)
- [Local Windows development setup](docs/setup/local-development.md)
- [API reference](docs/api-reference.md)
- [High-level architecture](docs/architecture/high-level-architecture.md)
- [Backend architecture](docs/architecture/backend-architecture.md)
- [Frontend architecture](docs/architecture/frontend-architecture.md)
- [Evaluation workflow](docs/architecture/evaluation-workflow.md)
- [Model execution flow](docs/architecture/model-execution-flow.md)
- [Database ERD](docs/architecture/database-erd.md)

## Architecture

The FastAPI backend separates HTTP routers, Pydantic schemas, SQLAlchemy models, and services. A model runner persists generation results; the evaluation engine persists per-response metric results; aggregation and comparison services summarize the persisted evidence. The recommendation service reads one completed evaluation job and its run data to return deterministic category comparisons. The React and TypeScript frontend uses a typed API client to consume the backend. SQLite is the local-development database; the documented workflow does not require a separate service.

## Technology stack

- Python
- FastAPI
- Uvicorn
- Pydantic and Pydantic Settings
- python-dotenv
- SQLAlchemy 2.x
- python-multipart (for CSV file uploads)
- LiteLLM (centralized model-provider interface)
- DeepEval (LLM quality and context-dependent evaluation metrics)
- React, TypeScript, Vite, React Router, Tailwind CSS, and Lucide icons (frontend)

## Project structure

```text
EvalSuite/
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── config.py
│   │   ├── database.py
│   │   ├── evaluation_metrics.py
│   │   ├── main.py
│   │   ├── models/
│   │   │   ├── __init__.py
│   │   │   ├── dataset.py
│   │   │   ├── evaluation_job.py
│   │   │   ├── evaluation_orchestration.py
│   │   │   ├── evaluation_run.py
│   │   │   ├── execution_result.py
│   │   │   ├── metric_result.py
│   │   │   ├── model_config.py
│   │   │   ├── model_execution.py
│   │   │   ├── model_metric_aggregate.py
│   │   │   ├── project.py
│   │   │   ├── response_evaluation.py
│   │   │   └── test_case.py
│   │   ├── routers/
│   │   │   ├── __init__.py
│   │   │   ├── datasets.py
│   │   │   ├── comparisons.py
│   │   │   ├── dashboard.py
│   │   │   ├── evaluation_runs.py
│   │   │   ├── evaluations.py
│   │   │   ├── model_configs.py
│   │   │   ├── orchestrations.py
│   │   │   ├── recommendations.py
│   │   │   └── projects.py
│   │   ├── services/
│   │   │   ├── __init__.py
│   │   │   ├── classification_metrics.py
│   │   │   ├── credentials.py
│   │   │   ├── dashboard_insights.py
│   │   │   ├── deepeval_adapter.py
│   │   │   ├── evaluation_engine.py
│   │   │   ├── evaluation_orchestrator.py
│   │   │   ├── evaluation_run_factory.py
│   │   │   ├── llm.py
│   │   │   ├── model_comparison.py
│   │   │   ├── model_runner.py
│   │   │   ├── pricing.py
│   │   │   ├── recommendation_engine.py
│   │   │   └── run_metrics_aggregator.py
│   │   └── schemas/
│   │       ├── __init__.py
│   │       ├── dataset.py
│   │       ├── dashboard.py
│   │       ├── evaluation.py
│   │       ├── evaluation_orchestration.py
│   │       ├── evaluation_run.py
│   │       ├── model_comparison.py
│   │       ├── llm.py
│   │       ├── model_config.py
│   │       ├── model_metric_aggregate.py
│   │       ├── recommendation.py
│   │       └── project.py
│   ├── tests/
│   │   ├── test_evaluation_engine.py
│   │   ├── test_evaluation_orchestration.py
│   │   ├── test_end_to_end_workflow.py
│   │   ├── test_model_comparison.py
│   │   ├── test_dashboard_insights.py
│   │   ├── test_llm_integration.py
│   │   ├── test_model_runner.py
│   │   ├── test_classification_metrics.py
│   │   ├── test_pricing.py
│   │   ├── test_run_metrics_aggregator.py
│   │   └── test_recommendation_engine.py
│   ├── .env.example
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── api/              # Typed API client and backend response contracts
│   │   ├── components/       # Application shell, shared UI, dashboard charts
│   │   ├── context/          # Toast notifications
│   │   ├── hooks/            # API loading state
│   │   ├── lib/              # Formatting and browser-local workflow history
│   │   ├── pages/            # Dashboard, project, dataset, model, evaluation, comparison pages
│   │   ├── App.tsx
│   │   ├── main.tsx
│   │   └── styles.css
│   ├── .env.example
│   ├── package.json
│   ├── tsconfig.json
│   └── vite.config.ts
├── sample_data/
│   └── customer_support_eval.csv
├── docs/
│   ├── architecture/
│   ├── screenshots/
│   ├── setup/
│   └── project-overview.md
├── .gitignore
└── README.md
```

## Setup and run

From the project root, navigate to the backend:

```powershell
cd backend
```

Create a virtual environment on Windows and install the backend requirements into that environment:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

If you prefer activating the environment, run:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
```

Create the local environment file from the example if it does not already exist:

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Start the development server using the same environment's Python:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

The requirements file includes DeepEval and the other backend runtime dependencies. Use the `.venv` Python for both installation and startup; a bare `uvicorn` command can resolve to a different, system-wide Python if the virtual environment is not active. The local configuration is loaded from `backend/.env`. The default `DATABASE_URL` is `sqlite:///./evalsuite.db`, so the database file is created in the backend directory when the server is started from there. The app creates the tables at startup. SQLAlchemy's shared engine and session factory are in `app/database.py`; routes can obtain a short-lived session using its `get_db` dependency.

Model A and Model B credentials are entered in the Model Registry. The backend encrypts each API key before storing it in SQLite, and the API never returns the key. To enable encrypted storage, generate a Fernet key from the backend directory:

```powershell
.\.venv\Scripts\python.exe -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
```

Copy the generated value into the ignored `backend/.env` as `MODEL_CREDENTIAL_ENCRYPTION_KEY=...`. Keep this key private and stable: changing or losing it makes already-stored model keys unreadable. For deployments, inject it through the deployment secret mechanism and use HTTPS. The model API key is sent to LiteLLM only for that model's connection test or execution. Custom OpenAI-compatible endpoints can be set per model in the registry.

The evaluation judge remains separate from Model Registry credentials. Configure `EVALUATION_JUDGE_MODEL` and the matching LiteLLM provider credentials in the ignored `backend/.env`; the example includes OpenAI-compatible and OpenRouter settings. The judge is used by DeepEval's Answer Relevancy, Correctness, and Completeness metrics. A model key entered in the registry is never used for the judge. Never put provider credentials in `.env.example`, frontend code, model parameters, or committed files. `LLM_REQUEST_TIMEOUT_SECONDS` defaults to 30 seconds.

LLM requests are throttled in-process and HTTP 429 responses use bounded exponential backoff. These settings can be overridden in `backend/.env` or the deployment environment:

| Setting | Default | Bound / behavior |
| --- | ---: | --- |
| `LLM_MIN_REQUEST_INTERVAL_SECONDS` | `1` | 0–60 seconds between request starts to the same configured endpoint/provider |
| `LLM_RATE_LIMIT_MAX_RETRIES` | `3` | 0–5 retries after the initial request |
| `LLM_RATE_LIMIT_BASE_DELAY_SECONDS` | `1` | 0–60 seconds; exponential starting delay |
| `LLM_RATE_LIMIT_MAX_DELAY_SECONDS` | `30` | 0–300 seconds; caps backoff and provider `Retry-After` |

Only 429 errors are retried. After the retry limit, the request is saved as a rate-limit failure and the remaining test cases/metrics continue. Token counts are stored when the provider returns usage information. Throttling and background work are process-local; multiple backend processes do not share counters or schedules.

## Project API

The project management endpoints are documented in Swagger at `/docs`:

- `POST /projects` — create a project.
- `GET /projects` — list all projects.
- `GET /projects/{project_id}` — retrieve one project.
- `PUT /projects/{project_id}` — replace its name and description.
- `DELETE /projects/{project_id}` — delete a project.

Request and response models are defined in `app/schemas/project.py`; the routes are in `app/routers/projects.py`.
Projects with uploaded datasets, model configurations, or evaluation runs cannot be deleted; the API returns `409 Conflict` rather than removing associated data.

## Dataset upload API

Upload a CSV as multipart form data to `POST /projects/{project_id}/datasets` using the `file` field. The CSV must be UTF-8 and include an `input` column. Supported optional columns are `expected_output`, `task_type`, `expected_label`, `label_category`, and `context`. `task_type` may also be supplied as an upload field and must be consistent across rows (`classification`, `qa`, or `rag`). For classification datasets, set the optional `positive_label` upload field to enable binary precision/recall/F1; it must match a ground-truth label.

The `context` column accepts one passage as plain text or a JSON array of passage strings. Context-dependent metrics are calculated only for rows that include context. The dataset name defaults to the filename without its extension and can be overridden with the optional `name` field. Each valid row is stored as a test case in SQLite.

- `GET /projects/{project_id}/datasets` — list datasets for a project.
- `GET /datasets/{dataset_id}` — retrieve dataset metadata.
- `GET /datasets/{dataset_id}/test-cases` — list its stored test cases.

The upload and dataset endpoints are available in Swagger at `/docs`.

## Model configuration API

Model configurations are project-scoped and store a display name, provider, LiteLLM model identifier, optional API base URL, and generic JSON parameters. A supplied model API key is encrypted before it is stored. API responses expose only whether a per-model key is configured; they never return the key or its encrypted form. Configure `MODEL_CREDENTIAL_ENCRYPTION_KEY` as described above before saving a model key. When no per-model key is supplied, LiteLLM may use provider credentials configured in the backend environment.

Optional `input_token_price` and `output_token_price` fields configure custom rates per million tokens; `currency` is a three-letter uppercase code and defaults to `USD`. For each model, pricing is resolved from configured rates, verified OpenRouter `:free` variants, or LiteLLM's bundled model catalog, and the source/rates are snapshotted for that run. Provider-reported request totals are used when available in USD. Cost states distinguish `available`, verified `free`, `missing_data`, and `not_applicable`; unknown pricing is never assumed to be zero. Different currencies are reported separately without conversion. See [token usage and pricing](docs/project-overview.md#token-usage-and-pricing) for details.

- `POST /projects/{project_id}/model-configs` — add a configuration to a project.
- `GET /projects/{project_id}/model-configs` — list a project's configurations.
- `GET /model-configs/{model_config_id}` — retrieve one configuration.
- `PUT /model-configs/{model_config_id}` — replace its metadata, endpoint, and parameters; omit/leave `api_key` blank to keep the current key, or provide a new one to replace it.
- `DELETE /model-configs/{model_config_id}` — delete a configuration.

Projects with datasets, model configurations, or evaluation runs cannot be deleted; the API returns `409 Conflict` rather than removing associated data. Model configuration routes are documented in Swagger at `/docs`.

## LLM connection test

`POST /model-configs/test-connection` accepts a new draft provider, model identifier, optional endpoint/key, and model parameters. `POST /model-configs/{model_config_id}/test-connection-draft` tests edits using the submitted key or, when blank, the saved key. Neither draft endpoint saves changes or returns generated content. `POST /model-configs/{model_config_id}/test-connection` tests the saved configuration and returns the normalized provider response. These endpoints make real provider requests and may incur usage charges.

Configure `model_identifier` using the provider's model ID. For `provider=openai`, the backend adds LiteLLM's required `openai/` routing prefix when it is absent; already-prefixed identifiers are preserved. Other providers should use the LiteLLM routing format they require. API keys are passed only to their model's test and generation calls. The evaluation judge continues using `EVALUATION_JUDGE_MODEL` and credentials configured in the backend environment; it never uses Model Registry keys. Automated tests mock LiteLLM and make no external requests.

Run the automated regression and evaluation tests from `backend/`:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Model Runner

Start a run with `POST /projects/{project_id}/evaluation-runs` and a JSON body containing the dataset and selected model configuration IDs:

```json
{
  "dataset_id": 1,
  "model_config_ids": [1, 2],
  "metric_names": ["answer_relevancy", "correctness"]
}
```

`metric_names` accepts any non-empty, duplicate-free subset of the six supported metrics and defaults to all supported metrics when omitted. The backend validates metric names and required dataset fields before creating the run. The endpoint returns `202 Accepted` with a pending run. The backend then executes each model/test-case pair sequentially in an in-process background task using LiteLLM. Progress is available from `GET /evaluation-runs/{run_id}`; that response includes per-model execution status and counts. Use `GET /projects/{project_id}/evaluation-runs` to list runs, `GET /evaluation-runs/{run_id}/model-executions/{model_execution_id}` for a model execution, and `GET /evaluation-runs/{run_id}/results` for generated results. Results support optional `model_execution_id` and `test_case_id` filters and `limit`/`offset` pagination.

Once execution ends, the backend persists per-model latency, token usage, success/failure, classification, and cost aggregates. The results endpoint includes each request's cost and its availability status.

Run and model statuses are `pending`, `running`, `completed`, `completed_with_failures`, or `failed`. A run is completed when all model calls succeed, completed with failures when successes and failures coexist, and failed when all calls fail or the runner aborts. `completed_executions` counts terminal requests (successes plus failures); `failed_executions` is the failed subset. Individual results are `pending`, `running`, `succeeded`, or `failed`. Each run preserves the input/expected-output snapshots and model configuration settings used at creation time; deleting a model configuration keeps its run history. Projects with evaluation runs cannot be deleted.

Execution is sequential, with a process-local lock allowing only one run to call providers at a time. The shared LiteLLM service also serializes calls to the same configured endpoint/provider, applies the minimum request interval, and retries 429 responses with bounded exponential backoff. After retry exhaustion, that test case remains a recorded failure and later cases continue. This avoids unbounded provider requests and reduces SQLite write contention. Background execution and throttling are process-local and are not durable or coordinated across multiple backend processes; production restart recovery or multi-process rate coordination would require shared job/rate-limit infrastructure in a later phase.

## Evaluation Engine

Start evaluation for a terminal model run with `POST /evaluation-runs/{run_id}/evaluations`. The API returns `202 Accepted` with a job ID; `GET /evaluations/{evaluation_id}` reports status and progress. Fetch paginated per-response results from `GET /evaluations/{evaluation_id}/results`, or one response's metrics from `GET /evaluations/{evaluation_id}/results/{execution_result_id}`. `GET /evaluations/{evaluation_id}/summary` returns average scores and scored, not-applicable, missing-data, skipped, and failed counts by metric.

The engine evaluates successful model responses using only the metrics selected in the run snapshot. The six supported metrics are Answer Relevancy, reference-based Correctness and Completeness, Faithfulness, Hallucination Detection, and Contextual Recall. The API rejects an empty selection, duplicate names, and unsupported names; it also validates required dataset fields before starting the full workflow. Completeness uses a reference-grounded GEval rubric. Faithfulness and Hallucination Detection require context; Contextual Recall requires both context and an expected output. Classification metrics are computed independently from ground-truth labels and exact normalized model-output labels; free-form text is never guessed as a label. Binary averages require an explicit positive label, while micro, macro, and weighted averages are reported where applicable. Confusion matrices include a distinct invalid-prediction column. Unselected metrics are not created or counted as missing or failed.

| Metric | Required dataset information | Description |
| --- | --- | --- |
| Answer Relevancy | Input and generated response | Measures whether the response addresses the user's input. |
| Correctness | Expected output and generated response | Evaluates the response against the reference answer. |
| Completeness | Expected output and generated response | Checks reference-grounded coverage of the expected answer. |
| Faithfulness | Context and generated response | Measures whether claims are supported by the supplied context. |
| Hallucination Detection | Context and generated response | Checks for claims unsupported by the supplied context. |
| Contextual Recall | Context, expected output, and generated response | Measures how much of the reference answer is supported by context. |

The Evaluations page selects all six metrics by default and provides individual selection, **Select All**, and **Clear All** controls. Users can run any non-empty subset; unselected metrics are not expected results.

Evaluation job statuses are `pending`, `running`, `completed`, `completed_with_failures`, and `failed`. Metric outcomes distinguish `completed`, `not_applicable`, `missing_data`, legacy `skipped`, and `failed`; missing values are never represented as zero. Failures are recorded per metric and do not stop remaining work. Evaluations use in-process FastAPI background tasks and are sequential to limit provider concurrency and SQLite contention; active jobs are not durable across backend restarts or coordinated across multiple worker processes.

The automated tests mock both model generation and metric calls, so they do not require judge credentials or provider credits:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Model comparison

`GET /evaluations/{evaluation_id}/comparison` returns model-level averages for the metrics selected for that run, persisted classification/performance/cost aggregates, score and availability counts, and total cost grouped by currency. `GET /evaluations/{evaluation_id}/comparison/test-cases` returns paginated side-by-side responses, selected metric states, and per-request costs; optionally filter with `test_case_id` and `metric_name`.

Comparison is calculated from one EvaluationJob and its EvaluationRun, so repeated evaluation attempts are not mixed. Averages include only completed metric results with a score; unavailable, missing-data, failed, pending, and legacy skipped results are excluded and reported separately. Generation failures are reported separately from evaluation-metric failures. The existing per-metric winner output is limited to Answer Relevancy and Correctness when selected; no overall winner or combined score is produced. Unselected metrics are not included in comparison coverage.

Comparison is available after the EvaluationJob reaches a terminal status. `ready` indicates score data with no generation/metric failures or missing results; `partial` indicates some such failures or missing results; `no_scores` means no scores are available. Missing expected outputs are counted as skipped correctness results and do not by themselves make the comparison partial.

## Dashboard insights (Phase 12)

`GET /dashboard/insights` returns a read-only summary derived from persisted projects, datasets, model configurations, evaluation runs, evaluation jobs, and metric results. It requires no request body and creates no database tables.

The response includes:

- Counts for projects, datasets, configured models, and evaluation runs, with completed, partially completed, running, pending, and failed run statuses kept distinct.
- Global per-metric averages and scored, skipped, failed, pending, and completed-without-score counts derived from persisted results. Runs contribute results only for their selected metrics; only completed metric results with non-null scores contribute to averages, and missing scores are never treated as zero.
- Daily run-creation counts and scored metric averages for the last 30 days. Dates with no records are omitted; charts do not synthesize history.
- Recent evaluations with their project, dataset, models, run/evaluation statuses, and available orchestration link.
- The latest terminal evaluation's existing model-comparison response, including per-metric winners/ties and failure/sample counts. No overall model score is calculated.
- A bounded recent-activity list derived from persisted project, dataset, model, and evaluation records. There is no separate activity-event store.

The dashboard displays these values and offers links to orchestration results or direct evaluation-job details. The direct job detail view polls while the evaluation is pending/running and loads the persisted comparison once terminal. The API contract is defined in `app/schemas/dashboard.py`, aggregation is in `app/services/dashboard_insights.py`, and the router is in `app/routers/dashboard.py`.

## Evaluation orchestration

Start the full Dataset → Model Execution → Evaluation → Metrics → Model Comparison workflow with `POST /projects/{project_id}/evaluation-orchestrations`. The request uses the same body as the Model Runner:

```json
{
  "dataset_id": 1,
  "model_config_ids": [1, 2],
  "metric_names": ["answer_relevancy", "correctness"]
}
```

The API returns `202 Accepted` with an orchestration ID. Poll `GET /evaluation-orchestrations/{orchestration_id}` for persisted stage and progress information. Once the workflow is terminal, `GET /evaluation-orchestrations/{orchestration_id}/results` returns the execution run, evaluation job (if any), and the model comparison summary. Individual generated responses and metric results remain available through the existing Model Runner and Evaluation Engine APIs using the returned run and evaluation IDs. The selected metric snapshot is retained with the run and drives summaries, comparison coverage, and recommendation evidence.

The orchestration statuses are `pending` → `running` → `evaluation_running` → `completed`, `partially_completed`, or `failed`. The current stage is `pending`, `execution`, `evaluation`, `completed`, or `failed`; comparison is calculated from persisted evaluation data on request rather than run as a separate background stage. `completed` requires successful model execution and evaluation. `partially_completed` means some generation or evaluation work failed but usable results were preserved. If no model responses succeeded, evaluation is skipped and the workflow ends as `failed`. Provider and metric errors remain available on their existing execution/evaluation records; orchestration-level error fields are reserved for workflow-level failures and contain sanitized messages.

Progress is calculated from persisted model executions, execution results, response evaluations, and metric results. Execution and evaluation each contribute half of overall progress; their individual percentages use terminal records divided by planned records. The response separately reports total/completed/failed models, execution cases, evaluation responses, and failed metrics. When all model calls fail, no evaluation responses exist, and the execution stage is terminal, the workflow reports 100% as a finished (failed) workflow.

The evaluation judge must be configured before a workflow can be started; otherwise the API returns `503 Service Unavailable`. Work is sequential and uses the existing Phase 7 runner, Phase 8 evaluation engine, and Phase 9 comparison service. Cancellation is not exposed: provider calls run synchronously in a worker thread and cannot be interrupted safely. FastAPI background tasks and the workflow lock are process-local; a server restart can interrupt a workflow, and multiple application processes do not share scheduling or locks. A persistent queue and recovery mechanism are deferred.

The existing single-run evaluation endpoint returns `409 Conflict` while a run is actively controlled by an orchestration, preventing a second evaluation job from racing the coordinated workflow.

## Frontend and dashboard insights (Phases 11–12)

The React frontend provides these routes:

- `/` — dashboard insights from `GET /dashboard/insights`: actual global counts, recent persisted evaluations/activity, scored-only metric averages, 30-day trends when data exists, and the latest per-metric model comparison.
- `/projects` and `/projects/{id}` — project listing, create, update, delete (the backend rejects deletion when dependent resources exist), and project resources.
- `/datasets` and `/datasets/{id}` — project-scoped UTF-8 CSV upload, dataset metadata, and read-only test cases. CSV files must contain a non-empty `input` column; `expected_output` is optional.
- `/models` — project-scoped model configuration create, edit, delete, and an explicitly confirmed provider connection test. The test makes a real provider request and may incur charges.
- `/evaluations` — start an orchestration by selecting one project dataset, one or more configured models, and any supported subset of evaluation metrics.
- `/evaluations/{orchestration_id}` — poll persisted workflow status and execution/evaluation progress.
- `/evaluations/{orchestration_id}/results` — workflow results, model-level metric summaries, and classification/performance/cost aggregates.
- `/evaluations/jobs/{evaluation_id}/{run_id}` — direct evaluation-job status, progress, metric summaries, and execution records for runs not associated with an orchestration.
- `/comparisons` and `/comparisons/{orchestration_id}` — browser-tracked workflows, metric status counts, existing Answer Relevancy/Correctness winners, aggregate performance/cost, and paginated per-test-case comparisons.

The UI integrates with the existing FastAPI contracts and does not create fake dashboard data or calculate a combined overall model score. Model registry forms accept credentials, but the backend encrypts saved keys and never returns them in API responses. Test cases are view-only because the backend does not currently expose test-case mutation endpoints. Local Vite development proxies `/api/*` to `http://127.0.0.1:8000`; this does not require changing backend CORS settings. For a separately hosted frontend, configure an appropriate `VITE_API_BASE_URL` and allow that origin in the backend deployment.

The backend also exposes `GET /evaluations/{evaluation_id}/recommendations`, which compares persisted evidence for one terminal evaluation job. Recommendations are deterministic, show trade-offs and exclusions, and do not invoke model providers or metric judges. The orchestration results page displays recommendation categories and their evidence; which categories can be evaluated depends on selected metric evidence and availability of cost/performance data.

The dashboard's recent evaluations and activity are read from persisted backend records, not browser-local tracking. The Comparisons index retains browser-local workflow shortcuts because the backend has no global orchestration-list endpoint; clearing browser storage removes those shortcuts but does not delete server records. Evaluation progress is fetched from persisted backend records. As documented above, active workflows use in-process FastAPI background tasks and may be interrupted by a backend restart.

### Run the frontend

Start the backend in one terminal by following the setup steps above. In a second terminal, from the repository root:

```powershell
cd frontend
npm ci
Copy-Item .env.example .env
npm run dev
```

Open the Vite URL printed in the terminal (normally `http://localhost:5173`). The frontend API proxy expects FastAPI at `http://127.0.0.1:8000`. For production output and type validation, run:

```powershell
npm run build
```

`npm ci` and copying `.env.example` are first-time setup steps; subsequent starts only need `npm run dev`. See [local development setup](docs/setup/local-development.md) for the separated setup and startup commands.

## End-to-end reliability tests (Phase 13)

The backend integration suite uses an isolated in-memory SQLite database and deterministic model/metric fixtures. `test_end_to_end_workflow.py` exercises project creation, CSV upload and validation, model configuration and mocked connection tests, orchestration, persisted execution/evaluation records, partial failures, model and test-case comparisons, and dashboard insights without paid provider calls. Existing phase tests cover additional invalid IDs, request validation, provider error mapping, and orchestration failure cases.

Run the backend regression suite from `backend/`:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Run the frontend type check and production build from `frontend/`:

```powershell
npm run build
```

FastAPI `BackgroundTasks` remain process-local: work can be interrupted by a restart and is not coordinated across multiple application processes. Tests execute the background task within the in-process API test client; they do not prove durable queue or restart recovery.

## API endpoints

For request schemas, parameters, responses, and errors, see the [API reference](docs/api-reference.md). With the server running, open:

- Root: [http://127.0.0.1:8000/](http://127.0.0.1:8000/) — returns a welcome message and running status.
- Health check: [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health) — returns a healthy status.
- Swagger UI: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- ReDoc: [http://127.0.0.1:8000/redoc](http://127.0.0.1:8000/redoc)

## Application screenshots

These screenshots are from the supplied EvalSuite application captures. They show existing UI states and results; they do not represent fabricated or newly run evaluations.
No screenshots were supplied for project setup, dataset upload, the model registry, metric selection, or live execution progress, so those pages are not illustrated here.

### Dashboard

Overview of persisted activity and dashboard insights.

![EvalSuite dashboard](docs/screenshots/dashboard.png)

The lower dashboard view shows recent activity and additional summary content.

![EvalSuite dashboard activity](docs/screenshots/dashboard-activity.png)

### Evaluation results

Run-level summary and recommendation overview.

![Evaluation results](docs/screenshots/evaluation-results.png)

Model-level metrics and result aggregates.

![Evaluation model details](docs/screenshots/evaluation-model-details.png)

Recommendation categories and their supporting evidence.

![Recommendation results](docs/screenshots/recommendations.png)

### Model comparisons

Model-level comparisons.

![Model comparison](docs/screenshots/model-comparison.png)

Side-by-side test-case responses and metrics.

![Test-case comparison](docs/screenshots/test-case-comparison.png)

## Example workflow

1. Create a project and upload a UTF-8 CSV dataset with an `input` column; add `expected_output` and `context` when needed by the selected metrics.
2. Register the target models and configure their provider credentials or endpoints.
3. In **Evaluations**, select the dataset, models, and desired metric subset. The backend validates metric support and dataset requirements.
4. Follow execution and evaluation progress, then review generated responses, selected metric scores, comparison evidence, cost states, and recommendations.

See the [local setup guide](docs/setup/local-development.md) to start the application and [API reference](docs/api-reference.md) for programmatic use.

## Current limitations and future work

- Evaluation and orchestration jobs use in-process background tasks; a backend restart can interrupt active work, and multiple backend processes do not share their locks or throttling state.
- The application uses SQLite by default and initializes/updates the local schema at startup; a separate migration workflow is not currently provided.
- Live model connection tests, generation, and judge evaluations make provider requests and can incur charges. The automated test suite mocks provider calls.
- Pricing is only comparable when known rates use the same currency; the application does not convert currencies.
- The frontend does not expose test-case editing, workflow cancellation, or a combined overall model score.

Potential follow-up work includes durable job processing and restart recovery, multi-worker coordination, explicit database migrations, test-case editing, and configurable cross-currency cost reporting.

## Contributing and license

Contributions should preserve the existing backend/frontend contracts and add focused tests for behavior changes. No license file is currently included in this repository; do not assume usage rights beyond the repository's applicable terms.
