import { useParams } from "react-router-dom";
import { ArrowLeft, ArrowRight, Database, FileText } from "lucide-react";
import { Link } from "react-router-dom";
import { api } from "../api/client";
import type { Dataset, TestCase } from "../api/types";
import { EmptyState, ErrorState, LoadingState, PageHeader } from "../components/ui";
import { useApiData } from "../hooks/useApiData";
import { formatDate } from "../lib/format";

interface DatasetBundle {
  dataset: Dataset;
  testCases: TestCase[];
}

export function DatasetDetailPage() {
  const { datasetId: rawId } = useParams();
  const datasetId = Number(rawId);
  const { data, error, loading, refresh } = useApiData(async (): Promise<DatasetBundle> => {
    const [dataset, testCases] = await Promise.all([api.getDataset(datasetId), api.listTestCases(datasetId)]);
    return { dataset, testCases };
  }, [datasetId]);

  if (!Number.isInteger(datasetId) || datasetId < 1) return <ErrorState message="That dataset URL is invalid." />;
  if (loading) return <LoadingState label="Loading dataset and test cases…" />;
  if (error || !data) return <ErrorState message={error ?? "Dataset not found."} onRetry={refresh} />;

  return (
    <>
      <Link to={`/projects/${data.dataset.project_id}`} className="back-link"><ArrowLeft size={15} /> Project workspace</Link>
      <PageHeader eyebrow={`DATASET · #${data.dataset.id}`} title={data.dataset.name} description={`${data.dataset.original_filename} · Uploaded ${formatDate(data.dataset.uploaded_at)}`} action={<Link to={`/evaluations?project=${data.dataset.project_id}`} className="button button-primary"><ArrowRight size={16} /> Evaluate this dataset</Link>} />
      <div className="dataset-detail-summary">
        <span className="dataset-summary-icon"><Database size={20} /></span>
        <div><strong>{data.dataset.test_case_count}</strong><span>test cases</span></div>
        <div className="summary-divider" />
        <div><strong>{data.testCases.filter((item) => item.expected_output !== null).length}</strong><span>with expected output</span></div>
        <div className="summary-divider" />
        <div><strong>CSV</strong><span>source format</span></div>
      </div>
      <section className="panel test-cases-panel">
        <div className="section-heading"><div><h2>Test cases</h2><p>Read-only records imported from the uploaded CSV.</p></div><span className="count-pill">{data.testCases.length} records</span></div>
        {data.testCases.length === 0 ? <EmptyState title="No test cases found" description="This dataset has no readable test case records." icon={FileText} /> : (
          <div className="test-case-list">{data.testCases.map((testCase, index) => (
            <article className="test-case-card" key={testCase.id}>
              <div className="test-case-heading"><span className="case-number">CASE {String(index + 1).padStart(2, "0")}</span><span className="case-id">ID {testCase.id}</span></div>
              <div className="test-case-field"><span>INPUT</span><p>{testCase.input}</p></div>
              <div className="test-case-field expected-field"><span>EXPECTED OUTPUT</span><p>{testCase.expected_output || <em>Not provided — correctness evaluation may be skipped.</em>}</p></div>
            </article>
          ))}</div>
        )}
      </section>
    </>
  );
}
