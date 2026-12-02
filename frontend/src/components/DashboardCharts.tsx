import type {
  DashboardActivityTrend,
  DashboardMetricTrend,
} from "../api/types";

const ACTIVITY_SERIES = [
  { key: "completed_runs", label: "Completed", color: "#37a982" },
  { key: "partially_completed_runs", label: "Partial", color: "#d99a37" },
  { key: "running_runs", label: "Running", color: "#5b79e6" },
  { key: "pending_runs", label: "Pending", color: "#9aa5b7" },
  { key: "failed_runs", label: "Failed", color: "#d56c78" },
] as const;

function dateIndex(date: string): number {
  const [year, month, day] = date.split("-").map(Number);
  return Date.UTC(year, month - 1, day) / 86_400_000;
}

function shortDate(date: string): string {
  return new Intl.DateTimeFormat(undefined, {
    month: "short",
    day: "numeric",
    timeZone: "UTC",
  }).format(new Date(`${date}T00:00:00Z`));
}

function windowStart(generatedAt: string, windowDays: number): number {
  return Math.floor(Date.parse(generatedAt) / 86_400_000) - windowDays + 1;
}

function metricTitle(metric: string): string {
  return metric.replaceAll("_", " ").replace(/\b\w/g, (letter) => letter.toUpperCase());
}

export function EvaluationActivityChart({
  data,
  generatedAt,
  windowDays,
}: {
  data: DashboardActivityTrend[];
  generatedAt: string;
  windowDays: number;
}) {
  if (data.length === 0) {
    return <p className="chart-empty">No evaluation runs were created in this period.</p>;
  }

  const start = windowStart(generatedAt, windowDays);
  const span = Math.max(1, windowDays - 1);
  const plot = { x: 42, y: 16, width: 564, height: 148 };
  const maximum = Math.max(...data.map((point) => point.total_runs), 1);
  const barWidth = Math.max(4, Math.min(15, (plot.width / windowDays) * 0.62));
  const x = (date: string) =>
    plot.x + ((dateIndex(date) - start) / span) * plot.width;

  return (
    <div className="chart-wrap">
      {new Set(data.map((point) => point.date)).size < 2 && (
        <p className="chart-note">Only one active day is available; more history is needed to show a trend.</p>
      )}
      <svg
        className="dashboard-chart"
        viewBox="0 0 640 215"
        role="img"
        aria-label={`Evaluation runs created over the last ${windowDays} days, grouped by current status`}
      >
        {[0, 0.5, 1].map((fraction) => {
          const y = plot.y + plot.height * (1 - fraction);
          return (
            <g key={fraction}>
              <line x1={plot.x} x2={plot.x + plot.width} y1={y} y2={y} className="chart-gridline" />
              <text x={plot.x - 10} y={y + 3} textAnchor="end" className="chart-axis-label">
                {Math.round(maximum * fraction)}
              </text>
            </g>
          );
        })}
        <text x={plot.x} y="187" className="chart-axis-label">
          {shortDate(new Date(start * 86_400_000).toISOString().slice(0, 10))}
        </text>
        <text x={plot.x + plot.width} y="187" textAnchor="end" className="chart-axis-label">
          {shortDate(new Date((start + span) * 86_400_000).toISOString().slice(0, 10))}
        </text>
        {data.map((point) => {
          let stackedHeight = 0;
          const barX = x(point.date) - barWidth / 2;
          const segments = ACTIVITY_SERIES.map((series) => {
            const count = point[series.key];
            const height = (count / maximum) * plot.height;
            const y = plot.y + plot.height - stackedHeight - height;
            stackedHeight += height;
            return count > 0 ? (
              <rect
                key={series.key}
                x={barX}
                y={y}
                width={barWidth}
                height={Math.max(height, 1)}
                fill={series.color}
              >
                <title>{`${shortDate(point.date)} · ${series.label}: ${count}`}</title>
              </rect>
            ) : null;
          });
          return <g key={point.date}>{segments}</g>;
        })}
      </svg>
      <div className="chart-legend">
        {ACTIVITY_SERIES.map((series) => (
          <span key={series.key}>
            <i style={{ backgroundColor: series.color }} />
            {series.label}
          </span>
        ))}
      </div>
      <p className="chart-footnote">Bars are grouped by run creation date and reflect each run's current persisted status.</p>
    </div>
  );
}

export function MetricTrendChart({
  data,
  generatedAt,
  windowDays,
}: {
  data: DashboardMetricTrend[];
  generatedAt: string;
  windowDays: number;
}) {
  if (data.length === 0) {
    return <p className="chart-empty">No completed scored metric results are available in this period.</p>;
  }

  const start = windowStart(generatedAt, windowDays);
  const span = Math.max(1, windowDays - 1);
  const plot = { x: 42, y: 14, width: 564, height: 148 };
  const metrics = [...new Set(data.map((point) => point.metric_name))];
  const colors = ["#6677e8", "#2da982", "#d39132", "#a26bd7"];
  const x = (date: string) =>
    plot.x + ((dateIndex(date) - start) / span) * plot.width;
  const y = (score: number) => plot.y + plot.height * (1 - Math.min(1, Math.max(0, score)));

  return (
    <div className="chart-wrap">
      {new Set(data.map((point) => point.date)).size < 2 && (
        <p className="chart-note">Only one active day is available; more scored history is needed to show a trend.</p>
      )}
      <svg
        className="dashboard-chart"
        viewBox="0 0 640 215"
        role="img"
        aria-label={`Daily average metric scores over the last ${windowDays} days`}
      >
        {[0, 0.5, 1].map((score) => {
          const gridY = y(score);
          return (
            <g key={score}>
              <line x1={plot.x} x2={plot.x + plot.width} y1={gridY} y2={gridY} className="chart-gridline" />
              <text x={plot.x - 10} y={gridY + 3} textAnchor="end" className="chart-axis-label">
                {score.toFixed(1)}
              </text>
            </g>
          );
        })}
        <text x={plot.x} y="187" className="chart-axis-label">
          {shortDate(new Date(start * 86_400_000).toISOString().slice(0, 10))}
        </text>
        <text x={plot.x + plot.width} y="187" textAnchor="end" className="chart-axis-label">
          {shortDate(new Date((start + span) * 86_400_000).toISOString().slice(0, 10))}
        </text>
        {metrics.map((metric, index) => {
          const points = data
            .filter((point) => point.metric_name === metric)
            .sort((a, b) => a.date.localeCompare(b.date));
          const color = colors[index % colors.length];
          return (
            <g key={metric}>
              {points.length > 1 && (
                <polyline
                  points={points.map((point) => `${x(point.date)},${y(point.average_score)}`).join(" ")}
                  fill="none"
                  stroke={color}
                  strokeWidth="2.5"
                  strokeLinejoin="round"
                  strokeLinecap="round"
                />
              )}
              {points.map((point) => (
                <circle
                  key={`${point.date}-${metric}`}
                  cx={x(point.date)}
                  cy={y(point.average_score)}
                  r="4"
                  fill={color}
                >
                  <title>{`${metricTitle(metric)} · ${shortDate(point.date)}: ${point.average_score.toFixed(3)} (${point.scored_results} scored)`}</title>
                </circle>
              ))}
            </g>
          );
        })}
      </svg>
      <div className="chart-legend">
        {metrics.map((metric, index) => (
          <span key={metric}>
            <i style={{ backgroundColor: colors[index % colors.length] }} />
            {metricTitle(metric)}
          </span>
        ))}
      </div>
      <p className="chart-footnote">Daily averages include completed metric results with non-null scores only.</p>
    </div>
  );
}
