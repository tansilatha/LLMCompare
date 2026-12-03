# Model execution flow

This document describes one evaluation run's model-request path, from the project registry through LiteLLM and persisted response/cost data.

```mermaid
flowchart TD
    config[Project model configuration]
    request[EvaluationRunCreate]
    factory[Run factory validates and snapshots selected models, test cases, and metrics]
    resolve[Resolve pricing from custom rates, verified free variant, or LiteLLM catalog]
    snapshot[ModelExecution snapshot and pending ExecutionResult rows]
    runner[Sequential ModelRunner]
    llm[LLMService]
    credentials[Per-model encrypted key or LiteLLM environment credentials]
    throttle[Per-endpoint/provider throttle and bounded HTTP 429 retry]
    litellm[LiteLLM completion]
    provider[Configured model provider]
    normalize[Normalize content, usage, reported cost, and latency]
    persist[Persist success or sanitized failure]
    costs[Calculate request cost from provider total or pricing snapshot]
    aggregate[RunMetricsAggregator]

    config --> request
    request --> factory
    factory --> resolve
    resolve --> snapshot
    snapshot --> runner
    runner --> llm
    credentials --> llm
    llm --> throttle
    throttle --> litellm
    litellm --> provider
    provider --> litellm
    litellm --> normalize
    normalize --> persist
    normalize --> costs
    snapshot --> costs
    costs --> persist
    persist --> aggregate
```

## Configuration and request handling

At run creation, the backend validates project ownership, dataset rows, model IDs, the selected metric list, and each selected metric's required dataset fields. The factory copies model name/provider/identifier, endpoint, parameters, pricing source/rates/currency snapshot, dataset inputs/references/context, and selected metrics into the run records.

The model API key is stored encrypted in the model configuration. The runner temporarily uses the encrypted run snapshot and the LLM service decrypts it for the provider call; the runner clears that snapshot after model execution. When a per-model key is not configured, LiteLLM can use provider credentials from the backend environment. The judge has its own environment configuration.

## Generation, normalization, and failures

The runner processes model executions and their test cases sequentially, with a process-local run lock. `LLMService` rejects streaming and secret-like generic parameters, maps provider identifiers to LiteLLM routes, and normalizes provider errors into safe messages. A per-endpoint/provider throttle serializes requests and applies configured spacing. Only HTTP 429/rate-limit failures are retried, using bounded exponential backoff and provider `Retry-After` when present.

The normalized response can include prompt and completion tokens, total tokens, cached-input tokens, cache-creation tokens, reasoning tokens, provider-reported cost, finish reason, and measured request latency. The execution result stores output and usage or the associated failure status/error code/message. Credentials are not returned in API response models.

## Pricing and accounting

Pricing is resolved once per model when the run is created and stored in `ModelExecution.pricing_snapshot`, with source, currency, rate categories, and catalog metadata. Custom token rates are configured per million tokens; the local LiteLLM catalog supplies provider/model rates when available. An OpenRouter model identifier ending in `:free` is treated as an explicit free variant; a model name merely containing the word `free` is not sufficient.

For USD runs, a provider-reported request total is used when supplied. Otherwise, request cost is calculated from token usage and the saved rate snapshot. Missing usage/pricing remains `missing_data`; a pending request is `not_applicable`. A verified zero-priced run is `free`, not unknown.

Cached input and cache-creation categories are accounted for separately where catalog rates exist. Reasoning tokens are treated as a subset of completion tokens, preventing double-counting. Provider totals may not expose input/output component costs. Currency totals are kept separate with no FX conversion. Audio, image, and other non-token fees are outside the current text request accounting.

After generation, the runner invokes `RunMetricsAggregator` to calculate request counts, classification metrics, latency, token totals, and cost totals/averages. Run snapshots allow aggregation and later comparison to use the pricing associated with that run rather than re-resolving current catalog data.
