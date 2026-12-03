# High-level architecture

EvalSuite is a React/TypeScript single-page application backed by a FastAPI API and SQLAlchemy persistence. The browser sends typed JSON requests and multipart CSV uploads through the Vite development proxy. FastAPI routers validate and serialize requests with Pydantic schemas, then delegate to services that read and write the configured database.

```mermaid
flowchart LR
    user([User]) --> pages

    subgraph frontend [React and TypeScript frontend]
        pages[Pages and shared components]
        apiClient[Typed API client]
        pages --> apiClient
    end

    apiClient -->|HTTP JSON or multipart| routers

    subgraph backend [FastAPI backend]
        routers[API routers]
        schemas[Pydantic schemas]
        orchestrator[Evaluation orchestrator]
        runner[Model runner]
        llm[LiteLLM service]
        engine[Evaluation engine]
        adapter[LiteLLM DeepEval judge adapter]
        metrics[DeepEval metrics]
        aggregate[Run metrics aggregator]
        comparison[Model comparison service]
        recommendation[Recommendation engine]
        dashboard[Dashboard insights service]

        routers --> schemas
        routers --> orchestrator
        orchestrator --> runner
        orchestrator --> engine
        runner --> aggregate
        engine --> metrics
        metrics --> adapter
        adapter --> llm
        comparison --> recommendation
        routers --> comparison
        routers --> recommendation
        routers --> dashboard
    end

    llm --> litellm[LiteLLM]
    litellm --> providers[External model providers]
    providers -->|generation or judge response| litellm

    routers --> db[(Configured SQLAlchemy database)]
    orchestrator --> db
    runner --> db
    engine --> db
    aggregate --> db
    comparison --> db
    recommendation --> db
    dashboard --> db

    db -->|persisted results and evidence| routers
    routers --> apiClient
    apiClient --> pages
```

## Request and workflow boundaries

- The backend is the source of truth for supported evaluation metrics, validation, persisted run data, aggregates, comparisons, and recommendation decisions.
- The UI starts the full workflow through the orchestration endpoint. The orchestrator uses the existing model runner and evaluation engine; there is no separate durable task broker.
- The model runner uses LiteLLM for generation. The evaluation engine uses DeepEval metric implementations and a custom `DeepEvalBaseLLM` adapter that sends judge prompts through the same LiteLLM service.
- Model comparison and recommendation requests read persisted evidence. They do not rerun generation or metric evaluation.
- SQLite is the local-development default; `DATABASE_URL` can select another SQLAlchemy-supported database. Work scheduling and rate-limit state remain process-local.

See [backend architecture](backend-architecture.md), [frontend architecture](frontend-architecture.md), and [evaluation workflow](evaluation-workflow.md).
