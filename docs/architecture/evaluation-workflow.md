# Evaluation workflow

The normal UI workflow runs generation, evaluation, and result aggregation as one orchestration. It accepts a project, dataset, one or more configured models, and a non-empty set of user-selected metrics.

```mermaid
flowchart TD
    user[User] --> project[Choose project]
    project --> dataset[Upload or choose dataset]
    dataset --> models[Configure and select models]
    models --> metrics[Select one or more metrics]
    metrics --> request[POST evaluation orchestration]
    request --> validate[Validate ownership, dataset, models, metric names, and required fields]
    validate --> snapshot[Persist run and per-model configuration/pricing snapshots]
    snapshot --> orchestration[Queue in-process orchestration]
    orchestration --> generation[Run model/test-case requests sequentially]
    generation --> executionData[Persist outputs, failures, latency, and usage]
    executionData --> runAggregate[Aggregate classification, execution, latency, token, and cost data]
    runAggregate --> success{Any successful generated responses?}
    success -->|No| failed[Mark workflow failed; no evaluation job]
    success -->|Yes| evaluation[Create evaluation job for successful responses]
    evaluation --> selected[Run selected and applicable DeepEval metrics]
    selected --> metricData[Persist per-response metric results and statuses]
    metricData --> results[Read comparison and recommendation evidence]
    results --> ui[Poll progress; display results and recommendations]
    failed --> ui
```

## Steps and persisted data

1. **Project and dataset.** Projects own datasets and model configurations. CSV datasets require an `input` column. Optional columns include `expected_output`, `expected_label`, `label_category`, and `context`. Dataset task types include `qa`, `rag`, and `classification`.
2. **Model selection.** Users configure provider/model identifiers and optional endpoints, credentials, parameters, custom token prices, and currency. Connection tests are separate live requests.
3. **Metric selection.** The UI obtains the supported metric catalog from `GET /evaluation-metrics`. All six metrics are initially selected, but the user may select any non-empty subset. The backend validates names, rejects duplicates, and checks required fields for selected metrics before creating a run.
4. **Snapshot and orchestration.** The request to `POST /projects/{project_id}/evaluation-orchestrations` creates an `EvaluationRun`, a `ModelExecution` for each selected configuration, an `ExecutionResult` slot for each model/test-case pair, and an `EvaluationOrchestration`. Metric names and execution inputs/configuration/pricing are saved as snapshots.
5. **Generation.** The orchestrator invokes `ModelRunner`. Model calls run sequentially through LiteLLM. Each execution result records success or a sanitized failure, latency, token usage, and cost evidence when available. Run aggregates are populated after generation.
6. **Response evaluation.** If at least one generation succeeds, the engine creates an `EvaluationJob` and `ResponseEvaluation` records for successful responses. It runs only the run's selected and applicable metrics through DeepEval and the configured judge. Failed metric calls are recorded without stopping unrelated metrics.
7. **Comparison and recommendations.** The comparison and recommendation endpoints read the terminal job/run data. They do not rerun generation or metrics. The UI polls orchestration progress, then loads persisted results and recommendations.

## Status and failure handling

Run/model statuses include `pending`, `running`, `completed`, `completed_with_failures`, and `failed`. Per-request generation statuses are `pending`, `running`, `succeeded`, and `failed`. Evaluation jobs and response evaluations distinguish completed, partial, failed, and pending work; per-metric results also represent `not_applicable`, `missing_data`, and legacy `skipped` states.

A successful generation is evaluated independently per selected metric. Missing required data is rejected before the full workflow is queued; failures during provider or judge calls remain visible on their specific result records. An unselected metric is not expected to have a result. If no model responses succeeded, the orchestration ends without an evaluation job or recommendation evidence.

The UI uses in-process FastAPI background tasks. Work is sequential and process-local; there is no durable queue, cancellation endpoint, restart recovery, or cross-process lock. These are deployment limitations, not guarantees of the workflow.

See [model execution flow](model-execution-flow.md), [API reference](../api-reference.md), and [database ERD](database-erd.md).
