# API reference

The FastAPI application exposes interactive documentation at `http://127.0.0.1:8000/docs` (Swagger UI) and `http://127.0.0.1:8000/redoc` (ReDoc). The routes below are registered by `backend/app/main.py`; request and response contracts live in `backend/app/schemas/`.

## Health and metrics

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/` | Welcome message and running status |
| `GET` | `/health` | Health status |
| `GET` | `/evaluation-metrics` | Backend catalog of supported evaluation metrics |
| `GET` | `/dashboard/insights` | Read-only persisted dashboard insights |

## Projects and datasets

| Method | Path | Purpose |
| --- | --- | --- |
| `POST` | `/projects` | Create a project |
| `GET` | `/projects` | List projects |
| `GET` | `/projects/{project_id}` | Get a project |
| `PUT` | `/projects/{project_id}` | Update a project's name/description |
| `DELETE` | `/projects/{project_id}` | Delete a project when it has no dependent data |
| `POST` | `/projects/{project_id}/datasets` | Upload a UTF-8 CSV using multipart field `file` |
| `GET` | `/projects/{project_id}/datasets` | List project datasets |
| `GET` | `/datasets/{dataset_id}` | Get dataset metadata |
| `GET` | `/datasets/{dataset_id}/test-cases` | List the dataset's test cases |

Dataset upload accepts `input` plus optional `expected_output`, `expected_label`, `label_category`, and `context` CSV columns. Optional multipart fields include `name`, `task_type`, and `positive_label`. Test-case mutation endpoints are not currently exposed.

## Model configurations

| Method | Path | Purpose |
| --- | --- | --- |
| `POST` | `/projects/{project_id}/model-configs` | Create a project model configuration |
| `GET` | `/projects/{project_id}/model-configs` | List project model configurations |
| `GET` | `/model-configs/{model_config_id}` | Get a configuration |
| `PUT` | `/model-configs/{model_config_id}` | Update a configuration |
| `DELETE` | `/model-configs/{model_config_id}` | Delete a configuration while retaining run snapshots |
| `POST` | `/model-configs/test-connection` | Test an unsaved configuration |
| `POST` | `/model-configs/{model_config_id}/test-connection-draft` | Test submitted edits without saving them |
| `POST` | `/model-configs/{model_config_id}/test-connection` | Test a saved configuration |

Connection tests make real provider requests. Model API keys are write-only request inputs, encrypted by the backend, and omitted from responses.

## Runs and orchestrations

| Method | Path | Purpose |
| --- | --- | --- |
| `POST` | `/projects/{project_id}/evaluation-runs` | Queue model generation without automatically creating an evaluation job |
| `GET` | `/projects/{project_id}/evaluation-runs` | List project runs |
| `GET` | `/evaluation-runs/{run_id}` | Get run status and model executions |
| `GET` | `/evaluation-runs/{run_id}/model-executions/{model_execution_id}` | Get one model execution |
| `GET` | `/evaluation-runs/{run_id}/results` | List generated results; supports model/test-case filters and pagination |
| `POST` | `/projects/{project_id}/evaluation-orchestrations` | Queue the full generation, evaluation, and persisted-results workflow |
| `GET` | `/evaluation-orchestrations/{orchestration_id}` | Get orchestration status and progress |
| `GET` | `/evaluation-orchestrations/{orchestration_id}/results` | Get terminal workflow results and model comparison |

The run/orchestration request body has this shape:

```json
{
  "dataset_id": 1,
  "model_config_ids": [1, 2],
  "metric_names": ["answer_relevancy", "correctness"]
}
```

`metric_names` accepts a non-empty, duplicate-free list of names from `/evaluation-metrics`. If omitted, all currently supported metrics are selected. The backend rejects unsupported names and validates selected metrics against dataset fields before starting model work. The asynchronous endpoints return `202 Accepted`; the tasks run in-process.

## Evaluation jobs and results

| Method | Path | Purpose |
| --- | --- | --- |
| `POST` | `/evaluation-runs/{run_id}/evaluations` | Queue a separate evaluation job for a terminal run |
| `GET` | `/evaluations/{evaluation_id}` | Get evaluation job status and progress |
| `GET` | `/evaluations/{evaluation_id}/results` | List response-level evaluation records |
| `GET` | `/evaluations/{evaluation_id}/results/{execution_result_id}` | Get metrics for one generated response |
| `GET` | `/evaluations/{evaluation_id}/summary` | Get metric averages and outcome counts |

Only successful generated responses are added to an evaluation job. A configured `EVALUATION_JUDGE_MODEL` and corresponding LiteLLM credentials are required.

## Comparisons and recommendations

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/evaluations/{evaluation_id}/comparison` | Compare model aggregates and selected metric results |
| `GET` | `/evaluations/{evaluation_id}/comparison/test-cases` | Paginated side-by-side test-case results |
| `GET` | `/evaluations/{evaluation_id}/recommendations` | Generate deterministic recommendations from persisted evidence |

The per-test-case comparison accepts `limit` (1-500), `offset`, optional `test_case_id`, and optional selected `metric_name` query parameters. Comparison and recommendation endpoints require a terminal evaluation. Recommendations do not call model providers or the judge.

## Error and status behavior

FastAPI/Pydantic validation errors are returned as `422`. Missing records return `404`; endpoints that require completed work can return `409`; a missing judge configuration can return `503`. Database failures are mapped to a generic `500` message rather than returning database internals. Provider and metric failures are persisted with sanitized messages and status codes appropriate to the failed operation.
