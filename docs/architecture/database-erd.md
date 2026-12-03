# Database entity relationship diagram

The ERD below includes the SQLAlchemy entities declared in `backend/app/models/` and only relationships backed by their actual foreign keys. `EvaluationRun.metric_names`, dataset/task snapshots, model settings, and input/reference/context values are stored as columns or JSON snapshots; they are not separate entities.

```mermaid
erDiagram
    PROJECTS {
        int id PK
        string name
        string description
    }
    DATASETS {
        int id PK
        int project_id FK
        string name
        string task_type
        string positive_label
    }
    TEST_CASES {
        int id PK
        int dataset_id FK
        string input
        string expected_output
        string expected_label
        json context
    }
    MODEL_CONFIGS {
        int id PK
        int project_id FK
        string provider
        string model_identifier
        text api_key_encrypted
        json parameters
    }
    EVALUATION_RUNS {
        int id PK
        int project_id FK
        int dataset_id FK
        json metric_names
        string status
    }
    MODEL_EXECUTIONS {
        int id PK
        int evaluation_run_id FK
        int model_config_id FK
        int model_config_id_snapshot
        json pricing_snapshot
        json parameters_snapshot
        string status
    }
    EXECUTION_RESULTS {
        int id PK
        int model_execution_id FK
        int test_case_id FK
        text input_snapshot
        text expected_output_snapshot
        json context_snapshot
        text actual_output
        string status
    }
    MODEL_METRIC_AGGREGATES {
        int id PK
        int evaluation_run_id FK
        int model_execution_id FK
        string classification_status
        float classification_accuracy
        json classification_precision
        json classification_recall
        json classification_f1
        int successful_requests
        int failed_requests
        decimal total_cost
        string cost_status
    }
    EVALUATION_JOBS {
        int id PK
        int evaluation_run_id FK
        string status
    }
    RESPONSE_EVALUATIONS {
        int id PK
        int evaluation_job_id FK
        int execution_result_id FK
        string status
    }
    METRIC_RESULTS {
        int id PK
        int response_evaluation_id FK
        string metric_name
        float score
        string status
    }
    EVALUATION_ORCHESTRATIONS {
        int id PK
        int evaluation_run_id FK
        int evaluation_job_id FK
        string status
        string current_stage
    }

    PROJECTS ||--o{ DATASETS : owns
    PROJECTS ||--o{ MODEL_CONFIGS : configures
    PROJECTS ||--o{ EVALUATION_RUNS : groups
    DATASETS ||--o{ TEST_CASES : contains
    DATASETS ||--o{ EVALUATION_RUNS : evaluated_by
    EVALUATION_RUNS ||--o{ MODEL_EXECUTIONS : creates
    MODEL_CONFIGS o|--o{ MODEL_EXECUTIONS : source_config
    MODEL_EXECUTIONS ||--o{ EXECUTION_RESULTS : generates
    TEST_CASES ||--o{ EXECUTION_RESULTS : referenced_by
    EVALUATION_RUNS ||--o{ MODEL_METRIC_AGGREGATES : aggregates
    MODEL_EXECUTIONS ||--o| MODEL_METRIC_AGGREGATES : has_aggregate
    EVALUATION_RUNS ||--o{ EVALUATION_JOBS : evaluated_by
    EVALUATION_JOBS ||--o{ RESPONSE_EVALUATIONS : contains
    EXECUTION_RESULTS ||--o{ RESPONSE_EVALUATIONS : evaluated_in
    RESPONSE_EVALUATIONS ||--o{ METRIC_RESULTS : records
    EVALUATION_RUNS ||--o| EVALUATION_ORCHESTRATIONS : orchestrated_by
    EVALUATION_JOBS o|--o| EVALUATION_ORCHESTRATIONS : linked_to
```

## Relationship notes

- `ModelExecution.model_config_id` is nullable and uses `ON DELETE SET NULL`; model/provider/settings snapshots preserve the historical execution after a configuration is deleted.
- One `ModelMetricAggregate` is allowed per `ModelExecution` by a unique constraint. It also has a foreign key to `EvaluationRun`.
- A `ResponseEvaluation` links one evaluation job to one execution result. A unique constraint prevents the same result from appearing twice in one job, while a later evaluation job can create another response-evaluation record for that result.
- `EvaluationOrchestration.evaluation_run_id` is unique, so a run has at most one orchestration. Its optional `evaluation_job_id` is also unique.
- Cascades/restrictions are enforced by the model relationships and foreign-key declarations. The diagram shows cardinality and foreign-key links, not every deletion policy.
