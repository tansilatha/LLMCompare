# Backend architecture

The backend is organized under `backend/app/`. `app.main` constructs FastAPI, registers routers, and initializes persistence in the application lifespan.

```mermaid
flowchart TB
    main[app.main: FastAPI app and lifespan]
    routers[routers: HTTP endpoints]
    schemas[schemas: Pydantic contracts and validation]
    services[services: business logic]
    models[models: SQLAlchemy entities]
    database[database: engine, SessionLocal, get_db, initialization]
    sqlite[(SQLite by default)]

    main --> routers
    routers --> schemas
    routers --> services
    routers --> database
    services --> models
    services --> database
    database --> models
    models --> sqlite

    subgraph evaluation [Evaluation services]
        factory[evaluation_run_factory]
        orchestrator[evaluation_orchestrator]
        runner[model_runner]
        engine[evaluation_engine]
        deepeval[deepeval_adapter]
        llm[llm]
        aggregate[run_metrics_aggregator]
        classification[classification_metrics]
        pricing[pricing]
        factory --> pricing
        orchestrator --> runner
        orchestrator --> engine
        runner --> llm
        runner --> aggregate
        engine --> deepeval
        deepeval --> llm
        aggregate --> classification
    end

    subgraph read_services [Read and decision services]
        compare[model_comparison]
        recommend[recommendation_engine]
        insights[dashboard_insights]
        compare --> recommend
    end

    services --> evaluation
    services --> read_services
```

## Application and persistence

- `app/main.py` registers project, dataset, model configuration, evaluation run, evaluation, orchestration, comparison, dashboard, and recommendation routers. `/` and `/health` are simple status endpoints.
- `app/database.py` creates the SQLAlchemy engine and session factory, exposes `get_db`, calls `Base.metadata.create_all`, and applies additive missing-column updates during startup. There is no separate migration CLI in the repository.
- `app/models/` defines the persisted entities and their foreign keys. Model/run snapshots preserve inputs and configuration values used for historical results.
- `app/schemas/` defines request/response types, validation, and status contracts. The metric catalog and run request validation are in `app/evaluation_metrics.py` and `app/schemas/evaluation_run.py`.
- `app/config.py` loads `backend/.env` and process environment settings. Provider credentials can also be supplied to a model configuration; see [local development](../setup/local-development.md).

## Routers

Routers are thin HTTP boundaries. They obtain database sessions, validate IDs and request bodies, call services, map known failures to HTTP responses, and schedule in-process FastAPI `BackgroundTasks` for work. The exact route inventory is in the [API reference](../api-reference.md).

| Router | Responsibility |
| --- | --- |
| `projects.py` | Project CRUD and safe refusal to delete projects with dependent data |
| `datasets.py` | CSV parsing/validation, dataset listing, and test-case reads |
| `model_configs.py` | Model configuration CRUD, encrypted API-key handling, and connection tests |
| `evaluation_runs.py` | Create, list, and read model generation runs and results |
| `evaluations.py` | Metric catalog, evaluation job lifecycle, per-response results, and summaries |
| `orchestrations.py` | Full generation/evaluation workflow lifecycle and progress |
| `comparisons.py` | Model-level and per-test-case comparisons |
| `recommendations.py` | Deterministic recommendations from a terminal evaluation |
| `dashboard.py` | Read-only persisted dashboard insights |

## Service responsibilities

- `evaluation_run_factory.py` validates project/dataset/model ownership, selected metric requirements, and non-empty datasets; it creates run snapshots and resolves per-model pricing.
- `evaluation_orchestrator.py` coordinates run execution and response evaluation sequentially. If there are no successful generations, it does not create an evaluation job.
- `model_runner.py` builds provider requests from snapshots, persists each response/failure, and invokes run-level aggregation.
- `llm.py` adapts configurations to LiteLLM, normalizes response content and usage, maps provider exceptions, redacts diagnostics, throttles requests, and retries 429 responses with bounded backoff.
- `evaluation_engine.py` creates one response-evaluation row for each successful generated response and executes only the run's selected, applicable metrics.
- `deepeval_adapter.py` supplies DeepEval with a custom judge backed by the LiteLLM service.
- `evaluation_metrics.py` is the canonical six-metric registry and describes dataset field requirements. `classification_metrics.py` separately computes label-based metrics for classification datasets.
- `pricing.py` resolves pricing from custom configuration, verified OpenRouter `:free` identifiers, or LiteLLM's bundled model catalog. The resolved per-model snapshot is persisted with the run.
- `run_metrics_aggregator.py` calculates request and model aggregates for generations, classification, latency, token usage, and costs.
- `model_comparison.py` summarizes one evaluation job and its run, including score counts and per-test-case evidence.
- `recommendation_engine.py` evaluates selected quality and applicable operational evidence for recommendation categories, ties, Pareto frontiers, and exclusions.
- `dashboard_insights.py` summarizes persisted projects, runs, metrics, and the latest terminal comparison without creating a separate activity store.

## Error handling and execution model

Validation errors are reported through FastAPI/Pydantic responses; missing resources and unavailable state use explicit HTTP errors. Provider and metric failures are persisted with status/error fields, while logs and public messages redact credential-like values. Database initialization and tasks are process-local. Background work can be interrupted by a restart, and locks/throttles do not coordinate multiple backend processes.

The API request/response contracts and status codes are documented in the [API reference](../api-reference.md).
