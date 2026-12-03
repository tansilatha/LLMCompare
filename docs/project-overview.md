# EvalSuite project overview

EvalSuite is a local-first application for running configured language models against the same dataset, evaluating their successful responses, and reviewing persisted evidence side by side. It combines generation, metric evaluation, operational measurements, cost accounting, comparison, and recommendations in one workflow.

## Problem and objectives

Model selection cannot be based on a single response or a provider's model name. Teams need to compare outputs against consistent test cases while keeping quality scores, failures, latency, token usage, and cost visible as separate evidence. EvalSuite aims to make that process repeatable and inspectable without hiding unavailable data behind zero scores or a single unsupported overall score.

## Capabilities

- Organize work into projects with CSV datasets and project-scoped model configurations.
- Select one or more configured models and an explicit, non-empty subset of evaluation metrics for each run. All supported metrics are selected by default in the UI.
- Execute every selected model against the same test cases and persist request outputs, status, latency, and usage.
- Evaluate successful responses with DeepEval metrics and a separately configured LiteLLM judge.
- Calculate classification measures from ground-truth labels for classification datasets.
- Aggregate model execution, latency, token usage, and cost evidence.
- Compare models by metric and by test case; request evidence-based recommendation categories.
- Preserve per-run model, dataset, selected-metric, and pricing snapshots so results can be interpreted after configurations change.

## Evaluation metric catalog

Metric selection is stored on the evaluation run. The backend validates metric names and checks required dataset fields before it queues model work.

| Metric | What it evaluates | Required dataset information |
| --- | --- | --- |
| Answer Relevancy | Whether the response addresses the input | `input` and the generated response |
| Correctness | Whether the response answers correctly against the reference | `expected_output` |
| Completeness | Whether important reference information is covered | `expected_output` |
| Faithfulness | Whether response claims are grounded in supplied context | `context` |
| Hallucination Detection | Whether response claims are unsupported by supplied context | `context` |
| Contextual Recall | Whether the response uses context needed by the reference answer | `context`, `expected_output` |

Answer Relevancy uses DeepEval's `AnswerRelevancyMetric`; Correctness and Completeness use configured GEval criteria; Faithfulness, Hallucination Detection, and Contextual Recall use their corresponding DeepEval metrics. Metrics run only when selected and applicable. Metric failures and unavailable evidence are recorded distinctly from successful scores.

Classification is a separate, dataset-task-dependent calculation, not one of the six selectable DeepEval metrics. For classification datasets, exact normalized output labels are compared with `expected_label`. The aggregate includes accuracy, confusion counts, and micro, macro, and weighted precision, recall, and F1. Binary averages require a configured `positive_label`.

## Model configuration and execution

Model configurations belong to a project and include a display name, provider, LiteLLM model identifier, optional custom OpenAI-compatible endpoint, non-secret JSON parameters, optional encrypted API key, optional input/output prices per million tokens, and currency. A provider connection test sends a real request and may incur charges.

At run creation, EvalSuite snapshots configuration and resolves pricing once per model. The runner executes model/test-case requests sequentially through LiteLLM, normalizes provider responses, and stores successful outputs or sanitized failures. Per-model API keys are encrypted with Fernet using `MODEL_CREDENTIAL_ENCRYPTION_KEY`; they are not returned by the API. The evaluation judge uses separate backend environment credentials.

Background work and request throttling are process-local. Only provider rate-limit responses (HTTP 429) are retried, using bounded backoff. A process restart can interrupt an active run or evaluation.

## Token usage and pricing

Pricing can use configured custom rates, LiteLLM's bundled model cost catalog, or the verified OpenRouter `:free` model variant. Missing prices are not treated as zero. A provider-reported request total is used when available in USD; otherwise, the request cost is calculated from recorded token usage and the run's pricing snapshot.

The cost states are:

- `available`: cost was calculated or reported with usable pricing evidence.
- `free`: explicitly verified zero inference cost.
- `missing_data`: pricing or required usage is unavailable.
- `not_applicable`: no request was executed, so cost does not apply.

Prompt/completion, cached-input, cache-creation, and reasoning token categories are preserved when supplied. Reasoning tokens are treated as part of completion tokens, not added a second time. Cost aggregates include total evaluation cost and average cost per successful request. Currency totals are kept separate; no foreign-exchange conversion is performed. A provider-reported total may not include a component breakdown.

## Comparison and recommendations

Comparisons use one evaluation job and its run; separate evaluation attempts are not mixed. Metric averages use completed results with scores. Generation failures, selected-metric failures, missing data, pending work, and not-applicable results are reported separately. Per-metric winner output is currently limited to Answer Relevancy and Correctness when those metrics were selected. EvalSuite does not calculate an overall scalar model score.

The recommendation API and results UI provide Best Overall, Best Quality, Fastest, Most Reliable, Most Cost-Efficient, and Best Balanced categories. Recommendations use the run's selected metric snapshot, classification evidence when relevant, latency, reliability, and eligible cost evidence. Quality eligibility uses an 80% per-metric coverage threshold; small samples are labeled as insufficient evidence. The categories report trade-offs, exclusions, evidence completeness, and ties rather than forcing a winner when the evidence does not support one. Cost-efficient comparisons are separated by currency, and models with unknown cost are excluded with an explanation.

## Data and persistence

The default database is SQLite. The backend initializes tables and applies its additive column updates during application startup. Generation inputs and reference/context values, model configuration details, selected metrics, and pricing information are snapshotted for historical interpretation. Results and aggregates are read from persisted records; dashboard insights are derived from those records rather than a separate event store.

See the [database ERD](architecture/database-erd.md), [evaluation workflow](architecture/evaluation-workflow.md), and [API reference](api-reference.md) for details.

## Current limitations and possible next steps

- Background jobs, run locks, and rate-limit coordination are not durable or shared across multiple backend processes.
- The default setup is local development with SQLite. The application does not currently define an authentication layer; do not expose it to untrusted networks without adding access control and deployment hardening.
- Test cases can be uploaded and viewed, but the API does not currently provide test-case editing endpoints.
- Costs depend on available provider usage, catalog data, or configured rates. Currency conversion and non-token multimodal charges are not modeled.
- Streaming model responses are not supported by the normalized response interface.
- A persistent task queue, restart recovery, multi-process coordination, access control, and broader provider billing categories are possible future improvements, not current guarantees.

## License and contributions

The repository currently has no `LICENSE` file, so no open-source license is declared. Add a license before publishing or redistributing the project. Contribution guidance is not yet formalized; for proposed changes, open an issue or pull request, include focused tests and documentation, and never commit credentials, local databases, or virtual environments.
