import { useMemo, useState } from "react";

type OverviewPoint = { timestamp_ms: number; value: number };
type OverviewSeries = {
  series_id: string;
  graph_name?: string;
  display_name?: string;
  label: string;
  latest_timestamp_ms?: number | null;
  points: OverviewPoint[];
};
export type HistoryOverview = {
  status: string;
  window_start_ms: number;
  window_end_ms: number;
  latest_data_timestamp_ms?: number | null;
  days: number;
  maximum_points_per_series: number;
  series: OverviewSeries[];
};

type Props = {
  overview: HistoryOverview;
  selectedFromMs: number;
  selectedToMs: number;
  onSelectWindowEnd: (timestamp: number) => void;
};

function iranTime(timestamp: number): string {
  if (!Number.isFinite(timestamp)) return "—";
  return new Intl.DateTimeFormat("en-GB", {
    timeZone: "Asia/Tehran",
    day: "2-digit",
    month: "short",
    hour: "2-digit",
    minute: "2-digit",
    hourCycle: "h23",
  }).format(new Date(timestamp));
}

function numberLabel(value: number): string {
  return Number(value).toLocaleString("en-US", { maximumFractionDigits: 1 });
}

function graphName(series: OverviewSeries): string {
  return series.graph_name || series.display_name || series.label || series.series_id;
}

function linePath(points: OverviewPoint[], start: number, end: number, top: number, height: number): string {
  if (points.length < 2 || end <= start) return "";
  const values = points.map((point) => point.value).filter(Number.isFinite);
  if (!values.length) return "";
  const min = Math.min(...values);
  const max = Math.max(...values);
  const span = Math.max(max - min, Math.abs(max) * 0.000001, 1);
  return points.reduce((path, point, index) => {
    const x = 12 + ((point.timestamp_ms - start) / (end - start)) * 936;
    const y = top + height - ((point.value - min) / span) * height;
    return path + (index === 0 ? "M" : "L") + x.toFixed(2) + "," + y.toFixed(2) + " ";
  }, "");
}

export function HistoryNavigator({ overview, selectedFromMs, selectedToMs, onSelectWindowEnd }: Props) {
  const start = overview.window_start_ms;
  const end = overview.latest_data_timestamp_ms ?? overview.window_end_ms;
  const duration = Math.max(120_000, selectedToMs - selectedFromMs);
  const minEnd = Math.min(end, start + duration);
  const maxEnd = Math.max(minEnd, end);
  const clampEnd = (value: number) => Math.min(maxEnd, Math.max(minEnd, value));
  const [draft, setDraftEnd] = useState<number | null>(null);
  const draftEnd = draft ?? selectedToMs;

  const selectedStart = clampEnd(draftEnd) - duration;
  const left = 12 + ((selectedStart - start) / Math.max(1, end - start)) * 936;
  const right = 12 + ((clampEnd(draftEnd) - start) / Math.max(1, end - start)) * 936;
  const sessions = useMemo(() => overview.series.find((item) =>
    graphName(item) === "shad-rubika-sessions" || item.series_id === "SHAD_RUBIKA_SESSIONS"), [overview.series]);
  const other = useMemo(() => overview.series.find((item) => item !== sessions), [overview.series, sessions]);
  const commit = () => {
    onSelectWindowEnd(clampEnd(draftEnd));
    setDraftEnd(null);
  };

  return (
    <section className="shad-history-navigator" aria-label="Ninety-day history navigator">
      <div className="shad-history-navigator-head">
        <div>
          <strong>90-DAY HISTORY NAVIGATOR</strong>
          <span>Overview is downsampled for navigation only. Selected chart data and Formula V3 calculations are fetched at their original stored timestamps.</span>
        </div>
        <small>{numberLabel(overview.series.reduce((sum, item) => sum + item.points.length, 0))} overview points</small>
      </div>
      <svg className="shad-history-navigator-plot" viewBox="0 0 960 64" role="img" aria-label="Signal history with selected time window">
        <rect x="12" y="5" width="936" height="24" rx="4" fill="var(--surface-soft)" />
        <rect x="12" y="35" width="936" height="24" rx="4" fill="var(--surface-soft)" />
        <path d={sessions ? linePath(sessions.points, start, end, 7, 20) : ""} fill="none" stroke="#2563eb" strokeWidth="1.5" vectorEffect="non-scaling-stroke" />
        <path d={other ? linePath(other.points, start, end, sessions ? 37 : 7, sessions ? 20 : 50) : ""} fill="none" stroke="#0d9488" strokeWidth="1.5" vectorEffect="non-scaling-stroke" />
        <rect x={left} y="4" width={Math.max(1, right - left)} height="56" fill="#64748b" fillOpacity="0.13" stroke="#64748b" strokeOpacity="0.72" strokeWidth="1" vectorEffect="non-scaling-stroke" />
        <line x1={left} x2={left} y1="3" y2="61" stroke="#64748b" strokeWidth="1" vectorEffect="non-scaling-stroke" />
        <line x1={right} x2={right} y1="3" y2="61" stroke="#64748b" strokeWidth="1" vectorEffect="non-scaling-stroke" />
      </svg>
      <div className="shad-history-navigator-legend">
        {sessions && <span><i className="sessions" /> {graphName(sessions)}</span>}
        {other && <span><i className="traffic" /> {graphName(other)}</span>}
        <small>{iranTime(start)} – {iranTime(end)} Iran</small>
      </div>
      <div className="shad-history-navigator-slider">
        <span>{iranTime(selectedStart)}</span>
        <input
          type="range"
          min={minEnd}
          max={maxEnd}
          step={120_000}
          value={clampEnd(draftEnd)}
          disabled={maxEnd <= minEnd}
          aria-label="Move the selected chart window across the 90-day history"
          onChange={(event) => setDraftEnd(Number(event.target.value))}
          onPointerUp={commit}
          onKeyUp={commit}
          onBlur={commit}
        />
        <span>{iranTime(clampEnd(draftEnd))}</span>
      </div>
      <div className="shad-history-navigator-foot">
        Selected interval: {duration >= 86_400_000
          ? (duration / 86_400_000).toFixed(0) + "-day"
          : duration >= 3_600_000
            ? (duration / 3_600_000).toFixed(duration % 3_600_000 ? 1 : 0) + "-hour"
            : Math.max(1, Math.round(duration / 60_000)) + "-minute"} window
        {" · "}Use the slider to move this exact interval through retained history.
      </div>
    </section>
  );
}
