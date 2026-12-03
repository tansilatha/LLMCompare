import { useState } from "react";
import { ArrowLeft, ArrowLeftRight, ArrowRight, ChevronLeft, ChevronRight, Filter, Trophy } from "lucide-react";
import { Link, useParams } from "react-router-dom";
import { api } from "../api/client";
import type { EvaluationOrchestrationResults, TestCaseComparisonPage, ModelComparisonResponse } from "../api/types";
import { ModelAggregateSummary } from "../components/ModelAggregateSummary";
import { Button, EmptyState, ErrorState, LoadingState, PageHeader, ScoreBar, SectionHeading, StatusBadge } from "../components/ui";
import { useApiData } from "../hooks/useApiData";
import { formatDate } from "../lib/format";

const PAGE_SIZE = 8;

function metricTitle(metric: string) {
  return metric.replaceAll("_", " ").replace(/\b\w/g, (letter) => letter.toUpperCase());
}

function ModelComparisonTable({ comparison }: { comparison: ModelComparisonResponse }) {
  const modelNames = new Map(comparison.models.map((model) => [model.model_execution_id, model.model_name]));
  const metrics = [...new Set(comparison.models.flatMap((model) => Object.keys(model.metrics)))];
  const winnerMetrics = Object.keys(comparison.best_by_metric);
  return (
    <section className="panel comparison-summary-panel">
      <SectionHeading title="Model-level comparison" detail="Averages use scored responses only; unavailable, missing-data and failed results are shown separately." />
      <div className="table-scroll"><table className="data-table comparison-table"><thead><tr><th>Model</th><th>Successful</th><th>Failed gen.</th>{metrics.map((metric) => <th key={metric}>{metricTitle(metric)}</th>)}</tr></thead><tbody>
        {comparison.models.map((model) => <tr key={model.model_execution_id}><td><span className="row-primary">{model.model_name}</span><span className="row-secondary">{model.model_identifier}</span></td><td>{model.successful_generations}</td><td>{model.failed_generations}</td>{metrics.map((metric) => { const stats = model.metrics[metric]; return <td key={metric}><ScoreBar score={stats?.average_score ?? null} /><span className="score-sample">{stats?.scored_responses ?? 0} scored · {stats?.not_applicable_results ?? 0} N/A · {stats?.missing_data_results ?? 0} missing · {stats?.failed_results ?? 0} failed</span></td>; })}</tr>)}
      </tbody></table></div>
      <div className="metric-winner-strip comparison-winner-strip">
        {winnerMetrics.map((metric) => {
          const winner = comparison.best_by_metric[metric];
          const names = winner?.model_execution_ids.map((id) => modelNames.get(id) ?? `Model execution #${id}`) ?? [];
          return <div className="metric-winner-card" key={metric}><span><Trophy size={13} /> BEST {metricTitle(metric).toUpperCase()}</span><strong>{names.length ? names.join(" · ") : "No scored responses"}</strong><small>{winner?.score === null || winner?.score === undefined ? "No score" : `Score ${winner.score.toFixed(3)}${names.length > 1 ? " · tied" : ""}`}</small></div>;
        })}
        {winnerMetrics.length === 0 && <span className="muted-copy">No existing metric winner data.</span>}
      </div>
      <div className="aggregate-model-grid">
        {comparison.models.map((model) => (
          <section className="aggregate-model-panel" key={model.model_execution_id}>
            <h3>{model.model_name}</h3>
            <ModelAggregateSummary aggregate={model.aggregates} />
          </section>
        ))}
      </div>
      <div className="evaluation-cost-summary">
        <strong>Total evaluation cost</strong>
        {comparison.evaluation_costs.length === 0 ? <span>No cost data</span> : comparison.evaluation_costs.map((cost) => (
          <span key={cost.currency}>
            {(cost.status === "available" || cost.status === "free") && cost.total_cost !== null
              ? `${new Intl.NumberFormat(undefined, { maximumSignificantDigits: 8 }).format(cost.total_cost)} ${cost.currency}`
              : `${cost.currency}: ${cost.status.replaceAll("_", " ")}`}
          </span>
        ))}
      </div>
      <div className="comparison-total-line"><span>Comparison status <StatusBadge status={comparison.comparison_status} /></span><span>{comparison.totals.successful_generations} successful generations · {comparison.totals.failed_generations} failed · {comparison.totals.not_applicable_metric_results} not applicable · {comparison.totals.missing_data_metric_results} missing-data metrics</span></div>
      <p className="no-overall-winner"><ArrowLeftRight size={14} /> No combined overall winner is defined. Review each metric and its sample counts independently.</p>
    </section>
  );
}

function TestCaseCard({ item, modelNames }: { item: TestCaseComparisonPage["items"][number]; modelNames: Map<number, string> }) {
  return (
    <article className="comparison-case-card">
      <div className="comparison-case-heading"><span className="case-number">TEST CASE #{item.test_case_id}</span><span>{item.models.length} model results</span></div>
      <div className="case-prompt"><span>INPUT</span><p>{item.input ?? "Input is unavailable."}</p></div>
      {item.expected_output && <div className="case-prompt expected-prompt"><span>EXPECTED OUTPUT</span><p>{item.expected_output}</p></div>}
      <div className="case-model-grid">
        {item.models.map((model) => (
          <section className="case-model-card" key={model.model_execution_id}>
            <div className="case-model-heading"><div><strong>{model.model_name || modelNames.get(model.model_execution_id) || "Model"}</strong><small>{model.model_identifier}</small></div><StatusBadge status={model.execution_status} /></div>
            {model.actual_output ? <div className="case-output">{model.actual_output}</div> : <div className="case-output case-output-error">{model.error_message || "No generated response."}</div>}
            <div className="case-request-cost">
              Request cost: {(model.cost_status === "available" || model.cost_status === "free") && model.request_cost !== null
                ? `${new Intl.NumberFormat(undefined, { maximumSignificantDigits: 8 }).format(model.request_cost)} ${model.cost_currency ?? ""}`
                : `${model.cost_status.replaceAll("_", " ")}${model.cost_reason ? ` — ${model.cost_reason}` : ""}`}
              {model.cost_source && <small>Source: {model.cost_source}</small>}
            </div>
            <div className="case-metric-grid">
              {model.metrics.length === 0 ? <span className="muted-copy">No metric results</span> : model.metrics.map((metric) => (
                <div className="case-metric" key={metric.metric_name}><div><span>{metricTitle(metric.metric_name)}</span><StatusBadge status={metric.status} /></div><ScoreBar score={metric.score} />{metric.reason && <small>{metric.reason}</small>}{metric.error_message && <small className="metric-error">{metric.error_message}</small>}</div>
              ))}
            </div>
            {model.error_message && model.execution_status === "failed" && <div className="generation-error">{model.error_code ? `${model.error_code}: ` : ""}{model.error_message}</div>}
          </section>
        ))}
      </div>
      {Object.keys(item.best_by_metric).length > 0 && (
        <div className="case-winners">{Object.entries(item.best_by_metric).map(([metric, winner]) => <span key={metric}><Trophy size={12} /> {metricTitle(metric)}: {winner.model_execution_ids.map((id) => item.models.find((model) => model.model_execution_id === id)?.model_name ?? modelNames.get(id) ?? `#${id}`).join(" · ") || "No winner"}</span>)}</div>
      )}
    </article>
  );
}

export function ComparisonDetailPage() {
  const { orchestrationId: rawId } = useParams();
  const orchestrationId = Number(rawId);
  const { data: results, error, loading, refresh } = useApiData<EvaluationOrchestrationResults>(() => api.getOrchestrationResults(orchestrationId), [orchestrationId]);
  const [offset, setOffset] = useState(0);
  const [metricName, setMetricName] = useState("");
  const [testCaseFilter, setTestCaseFilter] = useState("");
  const evaluationId = results?.evaluation_job?.id ?? 0;
  const { data: cases, error: casesError, loading: casesLoading, refresh: refreshCases } = useApiData<TestCaseComparisonPage | null>(
    () => evaluationId ? api.getTestCaseComparison(evaluationId, {
      limit: PAGE_SIZE,
      offset,
      ...(testCaseFilter && Number.isInteger(Number(testCaseFilter)) && Number(testCaseFilter) > 0 ? { testCaseId: Number(testCaseFilter) } : {}),
      ...(metricName ? { metricName } : {}),
    }) : Promise.resolve(null),
    [evaluationId, offset, metricName, testCaseFilter],
  );

  if (!Number.isInteger(orchestrationId) || orchestrationId < 1) return <ErrorState message="That comparison URL is invalid." />;
  if (loading) return <LoadingState label="Loading model comparison…" />;
  if (error || !results) return <ErrorState message={error ?? "Comparison is unavailable."} onRetry={refresh} />;
  const comparison = results.comparison;
  const metricNames = comparison ? [...new Set(comparison.models.flatMap((model) => Object.keys(model.metrics)))].sort() : [];
  const modelNames = new Map((comparison?.models ?? []).map((model) => [model.model_execution_id, model.model_name]));

  return (
    <>
      <Link to="/comparisons" className="back-link"><ArrowLeft size={15} /> Comparisons</Link>
      <PageHeader eyebrow={`COMPARISON · WORKFLOW #${results.orchestration.id}`} title="Model comparison" description={`Evaluation #${results.evaluation_job?.id ?? "unavailable"} · ${formatDate(results.orchestration.completed_at)}`} action={<Link className="button button-secondary" to={`/evaluations/${results.orchestration.id}/results`}>Evaluation results <ArrowRight size={15} /></Link>} />
      {!comparison ? <EmptyState title="No metric comparison available" description="This workflow has no completed evaluation scores to compare. Check the execution and evaluation results." icon={Trophy} action={<Link className="button button-secondary" to={`/evaluations/${orchestrationId}/results`}>View workflow results</Link>} /> : <ModelComparisonTable comparison={comparison} />}

      {comparison && (
        <section className="panel test-comparison-panel">
          <div className="section-heading"><div><h2>Per-test-case comparison</h2><p>Inspect model outputs and scores on the same input without duplicating evaluation data.</p></div><span className="count-pill">{cases?.total_test_cases ?? "…"} test cases</span></div>
          <div className="comparison-filters">
            <label className="filter-field"><span><Filter size={14} /> Metric</span><select className="text-input" value={metricName} onChange={(event) => { setOffset(0); setMetricName(event.target.value); }}><option value="">All metrics</option>{metricNames.map((metric) => <option value={metric} key={metric}>{metricTitle(metric)}</option>)}</select></label>
            <label className="filter-field"><span>Test case ID</span><input className="text-input" type="number" min="1" value={testCaseFilter} onChange={(event) => { setOffset(0); setTestCaseFilter(event.target.value); }} placeholder="Any test case" /></label>
            <span className="filter-note">Showing {cases?.items.length ?? 0} of {cases?.total_test_cases ?? 0}</span>
          </div>
          {casesLoading && <LoadingState label="Loading side-by-side responses…" />}
          {casesError && <ErrorState message={casesError} onRetry={refreshCases} />}
          {!casesLoading && !casesError && cases && cases.items.length === 0 && <EmptyState title="No matching test cases" description="Try clearing the metric or test case filters." icon={Filter} />}
          {!casesLoading && !casesError && cases && cases.items.length > 0 && (
            <>
              <div className="comparison-case-list">{cases.items.map((item) => <TestCaseCard item={item} modelNames={modelNames} key={item.test_case_id} />)}</div>
              <div className="pagination-bar"><span>Showing {cases.offset + 1}–{Math.min(cases.offset + cases.items.length, cases.total_test_cases)} of {cases.total_test_cases}</span><div><Button variant="secondary" className="small-button" disabled={cases.offset <= 0} onClick={() => setOffset(Math.max(0, offset - PAGE_SIZE))}><ChevronLeft size={15} /> Previous</Button><Button variant="secondary" className="small-button" disabled={cases.offset + cases.limit >= cases.total_test_cases} onClick={() => setOffset(offset + PAGE_SIZE)}>Next <ChevronRight size={15} /></Button></div></div>
            </>
          )}
        </section>
      )}
    </>
  );
}
