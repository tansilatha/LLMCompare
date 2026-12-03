import type { ModelMetricAggregates } from "../api/types";
import { StatusBadge } from "./ui";

function percentage(value: number | null) {
  return value === null ? "—" : `${(value * 100).toFixed(1)}%`;
}

function cost(value: number | null, currency: string) {
  if (value === null) return "—";
  return `${new Intl.NumberFormat(undefined, {
    maximumSignificantDigits: 8,
  }).format(value)} ${currency}`;
}

function ClassificationDetails({
  aggregate,
}: {
  aggregate: ModelMetricAggregates;
}) {
  if (
    aggregate.classification_status !== "available" ||
    !aggregate.classification_labels ||
    !aggregate.classification_confusion_columns ||
    !aggregate.classification_confusion_matrix
  ) {
    return <p className="aggregate-note">{aggregate.classification_reason ?? "No classification data."}</p>;
  }

  const averages = [
    ["Precision", aggregate.classification_precision],
    ["Recall", aggregate.classification_recall],
    ["F1", aggregate.classification_f1],
  ] as const;

  return (
    <>
      <div className="aggregate-value"><span>Accuracy</span><strong>{percentage(aggregate.classification_accuracy)}</strong></div>
      <div className="aggregate-value"><span>Predictions</span><strong>{aggregate.classification_valid_predictions} valid · {aggregate.classification_invalid_predictions} invalid</strong></div>
      {averages.map(([label, values]) => (
        <div className="aggregate-average-row" key={label}>
          <span>{label}</span>
          <span>
            {(["binary", "micro", "macro", "weighted"] as const).map((average) => (
              <span className="aggregate-average" key={average}>
                {average}: {percentage(values?.[average] ?? null)}
              </span>
            ))}
          </span>
        </div>
      ))}
      {aggregate.classification_reason && <p className="aggregate-note">{aggregate.classification_reason}</p>}
      <div className="aggregate-matrix-wrap">
        <table className="aggregate-matrix">
          <thead>
            <tr>
              <th>Actual / predicted</th>
              {aggregate.classification_confusion_columns.map((label, index) => (
                <th key={`${label ?? "invalid"}-${index}`}>{label ?? "Invalid"}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {aggregate.classification_labels.map((label, row) => (
              <tr key={label}>
                <th>{label}</th>
                {aggregate.classification_confusion_columns?.map((column, index) => (
                  <td key={`${column ?? "invalid"}-${index}`}>
                    {aggregate.classification_confusion_matrix?.[row]?.[index] ?? "—"}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}

export function ModelAggregateSummary({
  aggregate,
}: {
  aggregate: ModelMetricAggregates | null;
}) {
  if (!aggregate) {
    return <p className="aggregate-missing">Aggregate metrics were not saved for this run.</p>;
  }

  return (
    <div className="metric-aggregate-grid">
      <section className="metric-aggregate-card">
        <div className="metric-aggregate-heading"><strong>Classification</strong><StatusBadge status={aggregate.classification_status} /></div>
        <ClassificationDetails aggregate={aggregate} />
      </section>
      <section className="metric-aggregate-card">
        <div className="metric-aggregate-heading"><strong>Execution & latency</strong><StatusBadge status={aggregate.execution_status} /></div>
        <div className="aggregate-value"><span>Success / failure</span><strong>{percentage(aggregate.success_rate)} / {percentage(aggregate.failure_rate)}</strong></div>
        <div className="aggregate-value"><span>Requests</span><strong>{aggregate.successful_requests} succeeded · {aggregate.failed_requests} failed · {aggregate.pending_requests} pending</strong></div>
        <div className="aggregate-value"><span>Average latency</span><strong>{aggregate.average_latency_status === "available" && aggregate.average_latency_ms !== null ? `${aggregate.average_latency_ms.toFixed(1)} ms` : aggregate.average_latency_status.replaceAll("_", " ")}</strong></div>
        <div className="aggregate-value"><span>Total latency</span><strong>{aggregate.total_latency_status === "available" && aggregate.total_latency_ms !== null ? `${aggregate.total_latency_ms.toFixed(1)} ms` : aggregate.total_latency_status.replaceAll("_", " ")}</strong></div>
        {aggregate.execution_reason && <p className="aggregate-note">{aggregate.execution_reason}</p>}
        {aggregate.latency_reason && <p className="aggregate-note">{aggregate.latency_reason}</p>}
      </section>
      <section className="metric-aggregate-card">
        <div className="metric-aggregate-heading"><strong>Token usage</strong><StatusBadge status={aggregate.token_usage_status} /></div>
        <div className="aggregate-value"><span>Prompt tokens</span><strong>{aggregate.prompt_tokens ?? "—"}</strong></div>
        <div className="aggregate-value"><span>Completion tokens</span><strong>{aggregate.completion_tokens ?? "—"}</strong></div>
        <div className="aggregate-value"><span>Cached input tokens</span><strong>{aggregate.cached_input_tokens ?? "—"}</strong></div>
        <div className="aggregate-value"><span>Cache-creation input tokens</span><strong>{aggregate.cache_creation_input_tokens ?? "—"}</strong></div>
        <div className="aggregate-value"><span>Reasoning tokens</span><strong>{aggregate.reasoning_tokens ?? "—"}</strong></div>
        <div className="aggregate-value"><span>Total tokens</span><strong>{aggregate.total_tokens ?? "—"}</strong></div>
        {aggregate.token_usage_reason && <p className="aggregate-note">{aggregate.token_usage_reason}</p>}
      </section>
      <section className="metric-aggregate-card">
        <div className="metric-aggregate-heading"><strong>Cost</strong><StatusBadge status={aggregate.cost_status} /></div>
        <div className="aggregate-value"><span>Total evaluation cost</span><strong>{cost(aggregate.total_cost, aggregate.currency)}</strong></div>
        <div className="aggregate-value"><span>Total input cost</span><strong>{aggregate.input_cost_status === "available" || aggregate.input_cost_status === "free" ? cost(aggregate.input_cost, aggregate.currency) : aggregate.input_cost_status.replaceAll("_", " ")}</strong></div>
        <div className="aggregate-value"><span>Total output cost</span><strong>{aggregate.output_cost_status === "available" || aggregate.output_cost_status === "free" ? cost(aggregate.output_cost, aggregate.currency) : aggregate.output_cost_status.replaceAll("_", " ")}</strong></div>
        <div className="aggregate-value"><span>Average per successful request</span><strong>{aggregate.average_successful_cost_status === "available" || aggregate.average_successful_cost_status === "free" ? cost(aggregate.average_cost_per_successful_request, aggregate.currency) : aggregate.average_successful_cost_status.replaceAll("_", " ")}</strong></div>
        {aggregate.cost_reason && <p className="aggregate-note">{aggregate.cost_reason}</p>}
        {aggregate.average_successful_cost_reason && <p className="aggregate-note">{aggregate.average_successful_cost_reason}</p>}
      </section>
    </div>
  );
}
