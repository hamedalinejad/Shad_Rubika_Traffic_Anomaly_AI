import { isMonitoredSeries, shadSignals } from "./monitoredSeries";
import type { FormulaMeta, Audit, AIStatus, AIItem, FormulaItem, WalkMetrics } from "./api/contracts";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AlertCircle, RefreshCw, Search, Waves, ChevronLeft, ChevronRight, Clock3, BrainCircuit, Play, Square, LoaderCircle, CheckCircle2, XCircle } from "lucide-react";
import { fetchJson, errorMessage, fetchAiForecastCurves, fetchAiStatus, fetchFormulaV3ShadowCurves, fetchSourceDashboard, fetchSourceDashboardOverview, startAiTraining, stopAiTraining, startAiWorker, stopAiWorker, startAiWalkForwardReplay, stopAiWalkForwardReplay } from "./api/client";
import { FormulaV3AnalysisChart } from "./FormulaV3AnalysisChart";
import { actualChartTimestamp } from "./sampling";
import { ModelEvidence, guards } from "./ModelEvidence";
import { TelemetryLineChart } from "./TelemetryLineChart";
import { HistoryNavigator, type HistoryOverview } from "./HistoryNavigator";
import "./QueryAnalytics.css";

type DcnPoint = {
  timestamp_ms: number;
  model_interval_closed?: boolean;
  baseline_slot_timestamp_ms?: number;
  baseline_slot_offset_ms?: number;
  value: number;
  grid_status?: string;
  source_lag_seconds?: number | null;
};

type BaselinePoint = {
  timestamp_ms: number;
  value: number;
  low_value?: number | null;
  high_value?: number | null;
  inner_low_value?: number | null;
  inner_high_value?: number | null;
  sigma?: number | null;
  cycle_count?: number | null;
  band_type?: "robust_3sigma" | "legacy_p10_p90";
  slot_timestamp_ms: number;
  slot_offset_ms: number;
};

export type FormulaV3Point = {
  timestamp_ms: number;
  baseline_slot_timestamp_ms?: number;
  expected: number | null;
  lower_50: number | null;
  upper_50: number | null;
  lower_80: number | null;
  upper_80: number | null;
  z: number | null;
  spike_score?: number | null;
  spike_detected?: boolean;
  spike_direction?: string;
  spike_step_log1p?: number | null;
  spike_reference_step_log1p?: number | null;
  spike_deviation_log1p?: number | null;
  spike_scale_log1p?: number | null;
  base?: number | null;
  level?: number | null;
  sigma?: number | null;
  residual?: number | null;
  clean_residual?: number | null;
  expected_log1p?: number | null;
  value_log1p?: number | null;
  m50?: number | null;
  m80?: number | null;
  benchmark_last_week?: number | null;
  actual?: number | null;
  anchor_timestamp_ms?: number | null;
  reference_count?: number | null;
  level_sample_count?: number | null;
  calibration_sample_count?: number | null;
  status: string;
};

export type AIModelPoint = FormulaV3Point & {
  model_key?: "lightgbm" | "catboost";
  forecast_origin_ms?: number;
  forecast_horizon_steps?: number;
  river_correction_log?: number;
  river_applied?: boolean;
  source_kind?: string;
};

export type FormulaV3BuildMetrics = {
  ready_slots?: number;
  observed_slots?: number;
  ready_coverage_ratio?: number | null;
  compute_seconds?: number | null;
  total_build_seconds?: number | null;
  window_start?: string | null;
  window_end?: string | null;
  artifact_ready_outside_live_window?: boolean;
};

type DcnSeries = {
  max_sample_gap_seconds?: number | null;
  series_id: string | null;
  graph_name?: string | null;
  display_name?: string | null;
  itemid: string | null;
  label: string;
  enabled: boolean;
  status: string;
  reason?: string | null;
  source?: string;
  source_audit?: Audit | null;
  display_mode?: string;
  unit?: string;
  semantic?: string;
  points: DcnPoint[];
  baseline_points?: BaselinePoint[];
  baseline_status?: string;
  baseline_id?: string | null;
  baseline_reason?: string | null;
  baseline_display_source?: "core_active" | "formula_v3_candidate";
  formula_v3_points?: FormulaV3Point[];
  ai_model_points?: Record<string, AIModelPoint[]>;
  ai_future_horizon_points?: number;
  ai_future_points_by_model?: Record<string, number>;
  ai_source_latest_timestamp_ms?: number | null;
  ai_source_latest_slot_timestamp_ms?: number | null;
  ai_generated_at_ms?: number | null;
  ai_worker_latest_timestamp_ms?: number | null;
  ai_worker_lag_ms?: number | null;
  ai_worker_lag_slots?: number | null;
  ai_worker_status_timestamp_ms?: number | null;
  ai_live_preview_used?: boolean;
  ai_live_preview_reason?: string | null;
  ai_live_preview_generated_at_ms?: number | null;
  ai_walkforward_metrics?: WalkMetrics;
  ai_walkforward_summary?: Record<string, number>;
  ai_forecast_status?: string;
  ai_status?: string;
  formula_v3_historical_points?: FormulaV3Point[];
  formula_v3_historical_source?: string | null;
  formula_v3_historical_run_id?: string | null;
  formula_v3_historical_build_metrics?: FormulaV3BuildMetrics | null;
  formula_v3_frozen_points?: FormulaV3Point[];
  formula_v3_frozen_meta?: FormulaMeta | null;
  formula_v3_status?: string;
  formula_v3_source?: string | null;
  formula_v3_reason?: string | null;
  formula_v3_run_id?: string | null;
  formula_v3_meta?: FormulaMeta | null;
  formula_v3_live_meta?: FormulaMeta | null;
  formula_v3_build_metrics?: FormulaV3BuildMetrics | null;
};

type DcnPanel = {
  panel_id: number;
  title: string;
  viz_type?: string;
  series: DcnSeries[];
};

export type DcnPayload = {
  status: string;
  error?: string;
  dashboard_title?: string;
  dashboard_name?: string;
  panel_count: number;
  raw_query_count: number;
  unique_series_count: number;
  registry_series_count: number;
  ready_series_count: number;
  point_limit_per_series: number;
  graph_names?: Record<string, string>;
  time_window?: {
    from_ms?: number;
    to_ms?: number;
    duration_ms?: number;
    follow_latest?: boolean;
    anchor_timestamp_ms?: number | null;
    latest_data_timestamp_ms?: number | null;
    latest_data_by_series?: Record<string, number | null>;
    latest_data_errors?: Record<string, string>;
    previous_data_timestamp_ms?: number | null;
    previous_data_by_series?: Record<string, number | null>;
    previous_data_errors?: Record<string, string>;
  } | null;
  panels: DcnPanel[];
};

const LINE_COLORS = [
  "#2563eb", "#0891b2", "#059669", "#d97706", "#7c3aed", "#db2777",
  "#0f766e", "#ea580c", "#4f46e5", "#65a30d", "#0284c7", "#c026d3",
  "#a16207", "#475569", "#dc2626", "#0d9488",
];

/** Exact canonical graph name (never a stripped legacy series ID). */
function graphNameOf(series: { graph_name?: string | null; display_name?: string | null; label?: string | null; series_id?: string | null }): string {
  return String(series.graph_name || series.display_name || series.label || series.series_id || "");
}

function seriesAnchorId(series: Pick<DcnSeries, "graph_name" | "series_id">): string | undefined {
  const name = series.graph_name || series.series_id;
  return name ? `analysis-${name}` : undefined;
}

function numberLabel(value: number): string {
  return Number(value).toLocaleString("en-US", { maximumFractionDigits: 1 });
}

function metricLabel(value: number, unit?: string): string {
  const magnitude = Math.abs(value);
  if (unit === "bps") {
    const divisor = magnitude >= 1e12 ? 1e12 : magnitude >= 1e9 ? 1e9 : magnitude >= 1e6 ? 1e6 : magnitude >= 1e3 ? 1e3 : 1;
    const suffix = divisor === 1e12 ? "Tb/s" : divisor === 1e9 ? "Gb/s" : divisor === 1e6 ? "Mb/s" : divisor === 1e3 ? "kb/s" : "b/s";
    return Number(value / divisor).toLocaleString("en-US", { maximumFractionDigits: 2 }) + " " + suffix;
  }
  if (unit === "count") {
    const divisor = magnitude >= 1e6 ? 1e6 : magnitude >= 1e3 ? 1e3 : 1;
    const suffix = divisor === 1e6 ? "M sessions" : divisor === 1e3 ? "K sessions" : "sessions";
    return Number(value / divisor).toLocaleString("en-US", { maximumFractionDigits: 2 }) + " " + suffix;
  }
  if (unit === "short") {
    return new Intl.NumberFormat("en-US", { notation: "compact", maximumFractionDigits: 2 }).format(value);
  }
  return numberLabel(value);
}

function timeLabel(value: number): string {
  const date = new Date(value);
  if (!Number.isFinite(date.getTime())) return "—";
  return new Intl.DateTimeFormat("en-GB", {
    timeZone: "Asia/Tehran",
    day: "2-digit",
    month: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    hourCycle: "h23",
  }).format(date);
}

function positiveTimestamp(value: unknown): number | null {
  const timestamp = Number(value);
  return Number.isSafeInteger(timestamp) && timestamp > 0 ? timestamp : null;
}

type BandVisibility = { outer: boolean; inner: boolean; median: boolean };
type BaselineThresholds = { abovePercent: number | null; belowPercent: number | null };
type ThresholdInput = { above: string; below: string };

const DEFAULT_BANDS: BandVisibility = { outer: true, inner: true, median: true };
const EMPTY_THRESHOLD_INPUT: ThresholdInput = { above: "", below: "" };

function parseThresholdPercent(value: string): number | null {
  if (!value.trim()) return null;
  const parsed = Number(value);
  return Number.isFinite(parsed) && parsed >= 0 ? parsed : null;
}

function percentLabel(value: number): string {
  return Number(value.toFixed(2)).toLocaleString("en-US", { maximumFractionDigits: 2 }) + "%";
}

function itemLabelForChart(series: DcnSeries[]): string {
  const frozen = series.some((item) => item.baseline_id === "Frozen Formula v3 test reference");
  if (frozen) return "Live telemetry with Frozen Formula v3 test reference overlay";
  const candidate = series.some((item) => item.baseline_display_source === "formula_v3_candidate");
  return candidate
    ? "Live telemetry with Formula v3 Expected candidate overlay"
    : "Live telemetry with Core active Baseline overlay";
}

function Chart({
  series,
  bands = { outer: false, inner: false, median: false },
  thresholds = { abovePercent: null, belowPercent: null },
  onNavigateWindow,
  canNavigateLater = false,
  windowFromMs,
  windowToMs,
}: {
  series: DcnSeries[];
  bands?: BandVisibility;
  thresholds?: BaselineThresholds;
  onNavigateWindow?: (direction: -1 | 1) => void;
  canNavigateLater?: boolean;
  windowFromMs?: number | null;
  windowToMs?: number | null;
}) {
  const drawable = series.filter((item) =>
    item.points.some((point) => Number.isFinite(point.timestamp_ms) && Number.isFinite(point.value)) ||
    ((bands.outer || bands.inner || bands.median || thresholds.abovePercent !== null || thresholds.belowPercent !== null) &&
      (item.baseline_points || []).some((point) => Number.isFinite(point.timestamp_ms) && Number.isFinite(point.value))),
  );
  if (!drawable.length) {
    const reasons = [...new Set(series.map((item) => item.reason || item.baseline_reason).filter(Boolean))];
    return <div className="dcn-empty-chart"><div><strong>No live samples or READY Baseline slots in this window</strong><div>{reasons[0] || "The source is registered, but neither live samples nor a usable active Baseline slot is available."}</div></div></div>;
  }
  const chartSeries = drawable.map((item, index) => {
    const native = new Map<number,number>();
    if (item.max_sample_gap_seconds) for (const p of item.points) {
      if (p.model_interval_closed === false || !Number.isFinite(p.value)) continue;
      const slot = actualChartTimestamp(p);
      native.set(slot, Math.max(native.get(slot) ?? 0, p.timestamp_ms));
    }
    const baselineTime = (point:BaselinePoint) => {
      if (!isMonitoredSeries(item.series_id)) return point.timestamp_ms;
      const slot = actualChartTimestamp({timestamp_ms:point.timestamp_ms,baseline_slot_timestamp_ms:point.slot_timestamp_ms});
      return native.get(slot) ?? slot;
    };
    return {
    key: item.series_id || item.itemid || item.label,
    label: item.label,
    color: LINE_COLORS[index % LINE_COLORS.length],
    unit: item.unit,
    semantic: item.semantic,
    maxGapSeconds: item.max_sample_gap_seconds,
    points: item.points
      .filter((point) => Number.isFinite(point.timestamp_ms) && Number.isFinite(point.value))
      .map((point) => ({
        timestamp_ms: !item.max_sample_gap_seconds && isMonitoredSeries(item.series_id) ? actualChartTimestamp(point) : point.timestamp_ms,
        sourceTime: point.timestamp_ms, value: point.value,
      })),
    baseline: (item.baseline_points || [])
      .filter((point) => Number.isFinite(point.timestamp_ms) && Number.isFinite(point.value))
      .map((point) => ({
        timestamp_ms: baselineTime(point),
        value: point.value,
        low: point.low_value,
        high: point.high_value,
        innerLow: point.inner_low_value,
        innerHigh: point.inner_high_value,
      })),
    };
  });
  return <TelemetryLineChart
    series={chartSeries}
    bands={bands}
    thresholds={thresholds}
    label={itemLabelForChart(drawable)}
    onNavigateWindow={onNavigateWindow}
    canNavigateLater={canNavigateLater}
    windowFromMs={windowFromMs}
    windowToMs={windowToMs}
  />;
}

type FormulaV3ValidationMetrics = {
  evaluatedSamples: number;
  mae: number | null;
  rmse: number | null;
  wapePercent: number | null;
  biasPercent: number | null;
  coverage50Percent: number | null;
  coverage80Percent: number | null;
  coverage50Samples: number;
  coverage80Samples: number;
  coverage50Hits: number;
  coverage80Hits: number;
  comparisonSamples: number;
  benchmarkWapePercent: number | null;
  formulaWapeOnBenchmarkPercent: number | null;
  wapeImprovementPercent: number | null;
  fromTimestamp: number | null;
  toTimestamp: number | null;
};

function formulaV3ValidationMetrics(
  series: DcnSeries,
  modelPoints: FormulaV3Point[] = series.formula_v3_points || [],
  includeFrozenTest = false,
): FormulaV3ValidationMetrics {
  const liveByTime = new Map<number, number>();
  for (const point of series.points || []) {
    if (Number.isFinite(point.timestamp_ms) && Number.isFinite(point.value)) {
      liveByTime.set(point.timestamp_ms, point.value);
    }
  }

  const matched = modelPoints
    .filter((point) =>
      (point.status === "READY" || (includeFrozenTest && point.status === "FROZEN_TEST")) &&
      Number.isFinite(point.timestamp_ms) &&
      typeof point.expected === "number" &&
      Number.isFinite(point.expected) &&
      liveByTime.has(point.timestamp_ms)
    )
    .map((point) => ({
      timestamp: point.timestamp_ms,
      actual: liveByTime.get(point.timestamp_ms)!,
      expected: point.expected as number,
      lower50: point.lower_50,
      upper50: point.upper_50,
      lower80: point.lower_80,
      upper80: point.upper_80,
      benchmarkLastWeek: point.benchmark_last_week,
    }))
    .sort((a, b) => a.timestamp - b.timestamp);

  let absoluteErrorSum = 0;
  let squaredErrorSum = 0;
  let signedErrorSum = 0;
  let actualMagnitudeSum = 0;
  let coverage50Hits = 0;
  let coverage80Hits = 0;
  let coverage50Samples = 0;
  let coverage80Samples = 0;
  let benchmarkErrorSum = 0;
  let formulaErrorOnBenchmarkSum = 0;
  let benchmarkActualMagnitudeSum = 0;
  let comparisonSamples = 0;

  for (const point of matched) {
    const error = point.expected - point.actual;
    absoluteErrorSum += Math.abs(error);
    squaredErrorSum += error * error;
    signedErrorSum += error;
    actualMagnitudeSum += Math.abs(point.actual);
    if (typeof point.benchmarkLastWeek === "number" && Number.isFinite(point.benchmarkLastWeek)) {
      benchmarkErrorSum += Math.abs(point.benchmarkLastWeek - point.actual);
      formulaErrorOnBenchmarkSum += Math.abs(point.expected - point.actual);
      benchmarkActualMagnitudeSum += Math.abs(point.actual);
      comparisonSamples += 1;
    }

    if (
      typeof point.lower50 === "number" && Number.isFinite(point.lower50) &&
      typeof point.upper50 === "number" && Number.isFinite(point.upper50) &&
      point.lower50 <= point.upper50
    ) {
      coverage50Samples += 1;
      if (point.actual >= point.lower50 && point.actual <= point.upper50) coverage50Hits += 1;
    }
    if (
      typeof point.lower80 === "number" && Number.isFinite(point.lower80) &&
      typeof point.upper80 === "number" && Number.isFinite(point.upper80) &&
      point.lower80 <= point.upper80
    ) {
      coverage80Samples += 1;
      if (point.actual >= point.lower80 && point.actual <= point.upper80) coverage80Hits += 1;
    }
  }

  const evaluatedSamples = matched.length;
  const denominatorAvailable = actualMagnitudeSum > 1e-12;
  const benchmarkDenominatorAvailable = benchmarkActualMagnitudeSum > 1e-12;
  const benchmarkWapePercent = benchmarkDenominatorAvailable
    ? benchmarkErrorSum / benchmarkActualMagnitudeSum * 100
    : null;
  const formulaWapeOnBenchmarkPercent = benchmarkDenominatorAvailable
    ? formulaErrorOnBenchmarkSum / benchmarkActualMagnitudeSum * 100
    : null;
  const wapeImprovementPercent = benchmarkWapePercent !== null && benchmarkWapePercent > 1e-12
    && formulaWapeOnBenchmarkPercent !== null
    ? (benchmarkWapePercent - formulaWapeOnBenchmarkPercent) / benchmarkWapePercent * 100
    : null;
  return {
    evaluatedSamples,
    mae: evaluatedSamples ? absoluteErrorSum / evaluatedSamples : null,
    rmse: evaluatedSamples ? Math.sqrt(squaredErrorSum / evaluatedSamples) : null,
    wapePercent: denominatorAvailable ? absoluteErrorSum / actualMagnitudeSum * 100 : null,
    biasPercent: denominatorAvailable ? signedErrorSum / actualMagnitudeSum * 100 : null,
    coverage50Percent: coverage50Samples ? coverage50Hits / coverage50Samples * 100 : null,
    coverage80Percent: coverage80Samples ? coverage80Hits / coverage80Samples * 100 : null,
    coverage50Samples,
    coverage80Samples,
    coverage50Hits,
    coverage80Hits,
    comparisonSamples,
    benchmarkWapePercent,
    formulaWapeOnBenchmarkPercent,
    wapeImprovementPercent,
    fromTimestamp: evaluatedSamples ? matched[0].timestamp : null,
    toTimestamp: evaluatedSamples ? matched[evaluatedSamples - 1].timestamp : null,
  };
}

function percentMetric(value: number | null): string {
  return value === null || !Number.isFinite(value) ? "—" : value.toFixed(1) + "%";
}

function medianNumber(values: number[]): number | null {
  const sorted = values.filter(Number.isFinite).sort((a, b) => a - b);
  if (!sorted.length) return null;
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
}

function statusText(series: DcnSeries): string {
  if (series.status === "ready") return "data available";
  if (series.status === "no_data") return "waiting for data";
  if (series.status === "unregistered") return "not registered";
  if (series.status === "disabled") return "disabled";
  return series.status.replace(/_/g, " ");
}

function PanelCard({
  panel,
  search,
  onNavigateWindow,
  canNavigateLater,
  windowFromMs,
  windowToMs,
}: {
  panel: DcnPanel;
  search: string;
  onNavigateWindow?: (direction: -1 | 1) => void;
  canNavigateLater?: boolean;
  windowFromMs?: number | null;
  windowToMs?: number | null;
}) {
  const visible = panel.series.filter((item) => {
    const q = search.trim().toLowerCase();
    return !q || [panel.title, item.graph_name, item.display_name, item.label, item.series_id, item.itemid].some((value) => String(value || "").toLowerCase().includes(q));
  });
  if (!visible.length) return null;
  const ready = visible.filter((item) => item.status === "ready").length;
  return (
    <section className="dcn-panel-card">
      <div className="dcn-panel-heading">
        <div>
          <h2>{panel.title}</h2>
          <p>GRAFANA PANEL {panel.panel_id} · {panel.viz_type || "TIMESERIES"}</p>
        </div>
        <span className="dcn-panel-count">{ready}/{visible.length} with data</span>
      </div>
      {["stat", "gauge"].includes(String(panel.viz_type || "").toLowerCase()) ? (
        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit,minmax(150px,1fr))", gap: 10, padding: "12px 0" }}>
          {visible.map((item, index) => {
            const ordered = item.points
              .filter((point) => Number.isFinite(point.timestamp_ms) && Number.isFinite(point.value))
              .sort((a, b) => a.timestamp_ms - b.timestamp_ms);
            const latest = ordered.length ? ordered[ordered.length - 1] : null;
            const maximum = ordered.length ? ordered.reduce((best, point) => point.value > best.value ? point : best, ordered[0]) : null;
            const selected = item.display_mode === "max" ? maximum : latest;
            return (
              <div key={(item.series_id || item.itemid || item.label) + "-" + index} style={{ border: "1px solid var(--line)", borderRadius: 10, padding: 12, minWidth: 0, background: "var(--surface-soft)" }}>
                <span style={{ display: "block", color: "var(--muted)", fontSize: 9, fontWeight: 800, overflowWrap: "anywhere" }}>{item.label}</span>
                <strong style={{ display: "block", marginTop: 8, fontSize: 23, color: selected ? "var(--ink)" : "var(--muted)", fontVariantNumeric: "tabular-nums" }}>{selected ? metricLabel(selected.value, item.unit) : "—"}</strong>
                <small style={{ display: "block", marginTop: 5, color: "var(--muted)", fontSize: 9 }}>{selected ? (item.display_mode === "max" ? "Maximum of loaded samples · " : "Latest stored · ") + timeLabel(selected.timestamp_ms) : statusText(item)}</small>
              </div>
            );
          })}
        </div>
      ) : <Chart
        series={visible}
        bands={{ outer: false, inner: false, median: false }}
        onNavigateWindow={onNavigateWindow}
        canNavigateLater={canNavigateLater}
        windowFromMs={windowFromMs}
        windowToMs={windowToMs}
      />}
      <div className="dcn-legend">
        {visible.map((item, index) => (
          <div className="dcn-legend-item" key={(item.series_id || "unregistered") + "-" + item.itemid + "-" + index} title={item.reason || item.series_id || ""}>
            <i className="dcn-legend-dot" style={{ background: item.status === "ready" ? LINE_COLORS[index % LINE_COLORS.length] : "#94a3b8" }} />
            <span>{item.label}</span>
            <span style={{ color: item.status === "ready" ? "var(--green)" : "var(--muted)" }}>· {statusText(item)}</span>
          </div>
        ))}
      </div>
      {visible.some((item) => item.status !== "ready") && (
        <div className="dcn-panel-alert">
          {visible.filter((item) => item.status !== "ready").length} signal(s) have no plotted samples or need attention. They are still listed above.
        </div>
      )}
    </section>
  );
}

type QueryAnalyticsProps = {
  panels: DcnPanel[];
  search: string;
  aiStatus?: AIStatus | null;
  historical?: boolean;
  chartRangeKey?: string;
  requestedWindowHours?: number;
  onRequestWindowHours?: (hours: number) => void;
  onNavigateWindow?: (direction: -1 | 1) => void;
  onReturnToLive?: () => void;
  windowFromMs?: number | null;
  windowToMs?: number | null;
};

/** One independent live chart per unique collected series; repeated panel references are deduplicated. */
function QueryAnalytics({
  panels,
  search,
  aiStatus,
  historical = false,
  chartRangeKey = "default",
  requestedWindowHours,
  onRequestWindowHours,
  onNavigateWindow,
  onReturnToLive,
  windowFromMs,
  windowToMs,
}: QueryAnalyticsProps) {
  const uniqueCards = new Map<string, { key: string; panel: DcnPanel; series: DcnSeries; panelTitles: string[] }>();
  for (const panel of panels) {
    panel.series.forEach((series, index) => {
      const identity = series.series_id
        ? `series:${series.series_id}`
        : series.itemid
          ? `item:${series.itemid}`
          : `query:${panel.panel_id}:${index}:${series.label}`;
      const existing = uniqueCards.get(identity);
      if (existing) {
        if (!existing.panelTitles.includes(panel.title)) existing.panelTitles.push(panel.title);
        return;
      }
      uniqueCards.set(identity, {
        key: identity,
        panel,
        series,
        panelTitles: [panel.title],
      });
    });
  }
  const queryCards = [...uniqueCards.values()]
    .filter(({ panelTitles, series }) => {
      const term = search.trim().toLowerCase();
      return !term || [...panelTitles, series.graph_name, series.display_name, series.label, series.series_id, series.itemid]
        .some((value) => String(value || "").toLowerCase().includes(term));
    })
    .map((card, index) => ({ ...card, queryIndex: index + 1 }));
  const ready = queryCards.filter(({ series }) => series.status === "ready").length;
  const withNoData = queryCards.filter(({ series }) => series.status === "no_data").length;
  const unavailable = queryCards.length - ready - withNoData;
  const [bandVisibilityBySeries, setBandVisibilityBySeries] = useState<Record<string, BandVisibility>>({});
  const [baselineSourceBySeries, setBaselineSourceBySeries] = useState<Record<string, "core_active" | "formula_v3_candidate" | "formula_v3_frozen_reference">>({});
  const [thresholdInputBySeries, setThresholdInputBySeries] = useState<Record<string, ThresholdInput>>({});
  const activeBaselineCount = new Set(queryCards
    .filter(({ series }) => series.series_id && String(series.baseline_status || "").startsWith("active"))
    .map(({ series }) => series.series_id)).size;
  const formulaV3MatchedCount = queryCards.filter(({ series }) => series.formula_v3_status === "shadow_ready").length;
  const formulaV3PartialCount = queryCards.filter(({ series }) => series.formula_v3_status === "shadow_partial_ready").length;
  const validationBySeries = queryCards.map(({ key, series }) => {
    const strictPoints = series.formula_v3_points || [];
    const frozenPoints = series.formula_v3_frozen_points || [];
    // Never auto-select a frozen/saved reference when the current live model
    // is warming up. If current Formula V3 points exist, keep the operational
    // source selected even when none are READY; the readiness state must remain
    // visible instead of silently substituting an older calculation.
    const hasCurrentLivePoints = strictPoints.length > 0;
    const selectedSource = baselineSourceBySeries[key] ||
      (hasCurrentLivePoints ? "formula_v3_candidate" : "core_active");
    const frozenSelected = selectedSource === "formula_v3_frozen_reference";
    return {
      series,
      metrics: formulaV3ValidationMetrics(
        series,
        frozenSelected ? frozenPoints : strictPoints,
        frozenSelected,
      ),
    };
  });
  const validatedSeries = validationBySeries.filter(({ metrics }) => metrics.evaluatedSamples > 0);
  const wapeSeries = validatedSeries
    .map(({ metrics }) => metrics.wapePercent)
    .filter((value): value is number => value !== null);
  const medianSeriesWape = medianNumber(wapeSeries);
  const medianWapeImprovement = medianNumber(
    validatedSeries
      .map(({ metrics }) => metrics.wapeImprovementPercent)
      .filter((value): value is number => value !== null),
  );
  const comparisonSeriesCount = validatedSeries.filter(({ metrics }) => metrics.wapeImprovementPercent !== null).length;
  const pooledCoverage80Samples = validatedSeries.reduce((sum, item) => sum + item.metrics.coverage80Samples, 0);
  const pooledCoverage80Hits = validatedSeries.reduce((sum, item) => sum + item.metrics.coverage80Hits, 0);
  const pooledCoverage50Samples = validatedSeries.reduce((sum, item) => sum + item.metrics.coverage50Samples, 0);
  const pooledCoverage50Hits = validatedSeries.reduce((sum, item) => sum + item.metrics.coverage50Hits, 0);
  const totalValidationSamples = validatedSeries.reduce((sum, item) => sum + item.metrics.evaluatedSamples, 0);
  const coverage80Overall = pooledCoverage80Samples
    ? pooledCoverage80Hits / pooledCoverage80Samples * 100
    : null;
  const coverage50Overall = pooledCoverage50Samples
    ? pooledCoverage50Hits / pooledCoverage50Samples * 100
    : null;

  return (
    <section className="query-analytics" id="signal-analysis" aria-label="Individual live query analytics">
      <div className="query-analytics-heading">
        <div>
          <span className="query-analytics-kicker">SIGNAL-LEVEL OBSERVABILITY</span>
          <h2>Query-Level Live Analytics</h2>
          <p>Each collected signal has an independent chart. Repeated references to the same series across panels are displayed only once.</p>
        </div>
        <div className="query-analytics-total"><strong>{queryCards.length}</strong><span>UNIQUE LIVE SERIES</span></div>
      </div>
      <section className="formula-v3-executive" aria-label="Formula v3 executive validation summary">
        <div className="formula-v3-executive-heading">
          <div>
            <span>MANAGEMENT VIEW · MODEL EVIDENCE</span>
            <h3>Formula v3 · Live Accuracy &amp; Validation</h3>
            <p>Per-Series comparison of current observations with the selected rolling READY model or the clearly labelled Frozen V3 test reference. Both are read-only and do not replace Core's active Baseline.</p>
          </div>
          <div className="formula-v3-executive-source">FORMULA V3 · READ ONLY</div>
        </div>
        <div className="formula-v3-executive-grid">
          <div><span>FORMULA V3 · MEDIAN WAPE</span><strong>{percentMetric(medianSeriesWape)}</strong><small>Lower is better · {wapeSeries.length} signals with valid denominator</small></div>
          <div><span>WAPE REDUCTION VS LAST WEEK</span><strong>{percentMetric(medianWapeImprovement)}</strong><small>Positive is better · median across {comparisonSeriesCount} comparable signals</small></div>
          <div><span>OBSERVED INSIDE 80% BAND</span><strong>{percentMetric(coverage80Overall)}</strong><small>Target 80% · {pooledCoverage80Samples.toLocaleString("en-US")} valid intervals</small></div>
          <div><span>OBSERVED INSIDE 50% BAND</span><strong>{percentMetric(coverage50Overall)}</strong><small>Target 50% · {pooledCoverage50Samples.toLocaleString("en-US")} valid intervals</small></div>
          <div><span>VALIDATED SAMPLES</span><strong>{totalValidationSamples.toLocaleString("en-US")}</strong><small>Across {validatedSeries.length} of {queryCards.length} visible signals</small></div>
        </div>
        <div className="formula-v3-executive-foot">
          Current dashboard window · every timestamp in the selected historical range is evaluated against the same Collector V4 Hot/Cold history.
          Comparator · same signal and same 2-minute slot one week earlier; only exact prior-week pairs are scored.
          Positive reduction means lower error than this reference; negative means higher error. Frozen V3 metrics use a fixed historical Level/calibration anchor and are test-only, not rolling operational acceptance. This snapshot does not prove a global minimum error.
        </div>
      </section>
      <div className="query-analytics-summary">
        <div><i className="query-dot query-dot-ready" /><strong>{ready}</strong><span>With data</span></div>
        <div><i className="query-dot query-dot-empty" /><strong>{withNoData}</strong><span>Waiting for data</span></div>
        <div><i className="query-dot query-dot-muted" /><strong>{unavailable}</strong><span>Disabled / Needs attention</span></div>
        <div><i className="query-dot query-dot-baseline" /><strong>{activeBaselineCount}</strong><span>Series with active Baseline</span></div>
        <div><i className="query-dot query-dot-ready" /><strong>{formulaV3MatchedCount}</strong><span>Formula V3 fully READY</span></div>
        <div><i className="query-dot query-dot-empty" /><strong>{formulaV3PartialCount}</strong><span>Formula V3 partially READY</span></div>
        <small>Latest data auto-refreshes every 30 seconds; historical windows stay fixed · Formula V3 evaluates all selected timestamps (up to 10,000 per series)</small>
      </div>
      {queryCards.length ? (
        <div className="query-analytics-grid">
          {queryCards.map(({ key, panel, series, queryIndex }) => {
            const ordered = series.points
              .filter((point) => Number.isFinite(point.timestamp_ms) && Number.isFinite(point.value))
              .sort((a, b) => a.timestamp_ms - b.timestamp_ms);
            const latest = ordered.length ? ordered[ordered.length - 1] : null;
            const first = ordered.length ? ordered[0] : null;
            const delta = latest && first ? latest.value - first.value : null;
            const status = series.status === "ready" ? "ready" : series.status === "no_data" ? "waiting" : "attention";
            const formulaCandidatePoints = (series.formula_v3_points || [])
              .filter((point) => point.status === "READY" && Number.isFinite(point.timestamp_ms) && Number.isFinite(point.expected))
              .map((point): BaselinePoint => ({
                timestamp_ms: point.timestamp_ms,
                slot_timestamp_ms: point.baseline_slot_timestamp_ms ?? point.timestamp_ms,
                slot_offset_ms: 0,
                value: Number(point.expected),
                low_value: point.lower_80,
                high_value: point.upper_80,
                inner_low_value: point.lower_50,
                inner_high_value: point.upper_50,
                band_type: "robust_3sigma",
              }));
            const formulaCandidateAvailable = formulaCandidatePoints.length > 0;
            const formulaV3FrozenPoints = (series.formula_v3_frozen_points || [])
              .filter((point) => point.status === "FROZEN_TEST" && Number.isFinite(point.timestamp_ms) && Number.isFinite(point.expected))
              .map((point): BaselinePoint => ({
                timestamp_ms: point.timestamp_ms,
                slot_timestamp_ms: point.baseline_slot_timestamp_ms ?? point.timestamp_ms,
                slot_offset_ms: 0,
                value: Number(point.expected),
                low_value: point.lower_80,
                high_value: point.upper_80,
                inner_low_value: point.lower_50,
                inner_high_value: point.upper_50,
                band_type: "robust_3sigma",
              }));
            const formulaV3FrozenAvailable = formulaV3FrozenPoints.length > 0;
            const defaultBaselineSource = series.formula_v3_points?.length ? "formula_v3_candidate" : "core_active";
            const baselineSource = baselineSourceBySeries[key] || defaultBaselineSource;
            const displaySeries: DcnSeries = baselineSource === "formula_v3_candidate"
              ? { ...series, baseline_points: formulaCandidatePoints, baseline_display_source: "formula_v3_candidate", baseline_id: series.formula_v3_run_id || "Formula v3 candidate" }
              : baselineSource === "formula_v3_frozen_reference"
                ? { ...series, baseline_points: formulaV3FrozenPoints, baseline_display_source: "formula_v3_candidate", baseline_id: "Frozen Formula v3 test reference" }
                : { ...series, baseline_display_source: "core_active" };
            const hasInnerQuantiles = (displaySeries.baseline_points || []).some(
              (point) => Number.isFinite(point.inner_low_value) && Number.isFinite(point.inner_high_value),
            );
            const thresholdInput = thresholdInputBySeries[key] || EMPTY_THRESHOLD_INPUT;
            const thresholdValues: BaselineThresholds = {
              abovePercent: parseThresholdPercent(thresholdInput.above),
              belowPercent: parseThresholdPercent(thresholdInput.below),
            };
            const hasThresholdInput = thresholdValues.abovePercent !== null || thresholdValues.belowPercent !== null;
            const hasBaselineMedian = (displaySeries.baseline_points || []).some(
              (point) => Number.isFinite(point.timestamp_ms) && Number.isFinite(point.value),
            );
            const updateThresholdInput = (field: keyof ThresholdInput, value: string) => {
              setThresholdInputBySeries((state) => ({
                ...state,
                [key]: { ...(state[key] || EMPTY_THRESHOLD_INPUT), [field]: value },
              }));
            };
            return (
              <article className="query-chart-card" key={key} id={seriesAnchorId(series)}>
                <div className="query-chart-card-head">
                  <div className="query-chart-title-wrap">
                    <span className="query-chart-index">QUERY {String(queryIndex).padStart(2, "0")} · PANEL {panel.panel_id}</span>
                    <h3>{graphNameOf(series) || "Unnamed query"}</h3>
                    <p>{panel.title}</p>
                  </div>
                  <span className={`query-status query-status-${status}`}>{status === "ready" ? (historical ? "HISTORICAL DATA" : "LIVE DATA") : status === "waiting" ? "NO SAMPLES" : statusText(series).toUpperCase()}</span>
                </div>
                <div className="query-chart-metrics">
                  <div><span>{historical ? "WINDOW END VALUE" : "LATEST VALUE"}</span><strong>{latest ? metricLabel(latest.value, series.unit) : "—"}</strong></div>
                  <div><span>COLLECTED POINTS</span><strong>{ordered.length.toLocaleString("en-US")}</strong></div>
                  <div><span>CHANGE IN WINDOW</span><strong className={delta === null ? "" : delta > 0 ? "query-positive" : delta < 0 ? "query-negative" : ""}>{delta === null ? "—" : (delta > 0 ? "+" : "") + metricLabel(delta, series.unit)}</strong></div>
                </div>
                <div className="query-band-controls query-band-controls-card" role="group" aria-label={"Baseline source and visibility controls for " + series.label}>
                  <span className="query-band-controls-label">Source</span>
                  <button type="button" className={baselineSource === "formula_v3_candidate" ? "is-active" : ""} aria-pressed={baselineSource === "formula_v3_candidate"} disabled={!formulaCandidateAvailable && !(series.formula_v3_points || []).length}
                    title={formulaCandidateAvailable ? "Select strict rolling live Formula v3 READY expected values and calibrated bands" : (series.formula_v3_points || []).length ? "Live model points exist but none are READY; selecting this source will show the readiness reason, not an expected curve" : "No live Formula v3 points are available"}
                    onClick={() => setBaselineSourceBySeries((state) => ({ ...state, [key]: "formula_v3_candidate" }))}>{series.formula_v3_source === "historical_artifact" ? "Saved Formula v3" : "Formula v3 Live"}</button>
                  <button type="button" className={baselineSource === "formula_v3_frozen_reference" ? "is-active" : ""} aria-pressed={baselineSource === "formula_v3_frozen_reference"} disabled={!formulaV3FrozenAvailable}
                    title={formulaV3FrozenAvailable ? "Test the saved historical V3 reference against current live telemetry; frozen Level and calibration, not operational READY" : (series.formula_v3_frozen_meta?.reason || "No saved READY V3 anchor is available for this Series")}
                    onClick={() => setBaselineSourceBySeries((state) => ({ ...state, [key]: "formula_v3_frozen_reference" }))}>Frozen V3 test</button>
                  <button type="button" className={baselineSource === "core_active" ? "is-active" : ""} aria-pressed={baselineSource === "core_active"}
                    onClick={() => setBaselineSourceBySeries((state) => ({ ...state, [key]: "core_active" }))}>Core Active</button>
                  {!formulaV3FrozenAvailable && (
                    <small className="query-threshold-help" style={{ flexBasis: "100%" }}>
                      Frozen V3 test unavailable · {series.formula_v3_frozen_meta?.reason || "No saved READY V3 anchor is available. The live model is recomputed directly from Collector V4."}
                    </small>
                  )}
                  {baselineSource === "formula_v3_candidate" && !formulaCandidateAvailable && (series.formula_v3_points || []).length > 0 && (
                    <small className="query-threshold-help" style={{ flexBasis: "100%" }}>
                      Formula v3 Live is selected, but the live window has no READY samples yet. Select Frozen V3 test to compare current telemetry against a clearly labelled, fixed historical reference.
                    </small>
                  )}
                  {baselineSource === "formula_v3_frozen_reference" && (
                    <small className="query-threshold-help" style={{ flexBasis: "100%" }}>
                      TEST ONLY · Weekly Base/Sigma come from the saved artifact; Level and m50/m80 are frozen at its last READY row. This does not change Core, active baselines or alerts.
                    </small>
                  )}
                  <span className="query-band-controls-label">Layers</span>
                  {(["outer", "inner", "median"] as const).map((layer) => {
                    const current = bandVisibilityBySeries[key] || DEFAULT_BANDS;
                    const labels = baselineSource === "formula_v3_candidate" || baselineSource === "formula_v3_frozen_reference"
                      ? { outer: "80% band", inner: "50% band", median: "Expected" }
                      : { outer: "P10–P90", inner: "P25–P75", median: "Median" };
                    const swatches = { outer: "query-band-outer", inner: "query-band-inner", median: "query-band-median" };
                    return (
                      <button key={layer} type="button" className={current[layer] ? "is-active" : ""} aria-pressed={current[layer]}
                        onClick={() => setBandVisibilityBySeries((state) => ({
                          ...state,
                          [key]: { ...(state[key] || DEFAULT_BANDS), [layer]: !(state[key] || DEFAULT_BANDS)[layer] },
                        }))}>
                        <i className={"query-band-swatch " + swatches[layer]} /> {labels[layer]}
                      </button>
                    );
                  })}
                  <button type="button" className="query-band-reset" onClick={() => setBandVisibilityBySeries((state) => ({ ...state, [key]: DEFAULT_BANDS }))}>Reset</button>
                </div>
                <div className="query-threshold-controls" role="group" aria-label={"Dynamic Baseline threshold controls for " + series.label}>
                  <label className="query-threshold-field query-threshold-above">
                    <span><i /> + ABOVE BASELINE</span>
                    <div>
                      <input type="number" min="0" step="any" inputMode="decimal" value={thresholdInput.above}
                        aria-label={"Percent above Baseline for " + series.label}
                        placeholder="Off"
                        onChange={(event) => updateThresholdInput("above", event.target.value)} />
                      <small>%</small>
                    </div>
                  </label>
                  <label className="query-threshold-field query-threshold-below">
                    <span><i /> − BELOW BASELINE</span>
                    <div>
                      <input type="number" min="0" step="any" inputMode="decimal" value={thresholdInput.below}
                        aria-label={"Percent below Baseline for " + series.label}
                        placeholder="Off"
                        onChange={(event) => updateThresholdInput("below", event.target.value)} />
                      <small>%</small>
                    </div>
                  </label>
                  <small className="query-threshold-help">Enter a percentage; leave a field empty to hide its line. Limits follow the selected Baseline source at each timestamp.</small>
                </div>
                <div className="query-chart-plot">
                  <Chart
                    key={key + ":" + chartRangeKey}
                    series={[displaySeries]}
                    bands={bandVisibilityBySeries[key] || DEFAULT_BANDS}
                    thresholds={thresholdValues}
                    onNavigateWindow={onNavigateWindow}
                    canNavigateLater={historical}
                    windowFromMs={windowFromMs}
                    windowToMs={windowToMs}
                  />
                </div>
                <section aria-label={"Formula v3 shadow analysis for " + series.label} style={{ borderTop: "1px solid var(--line)", paddingTop: 12, marginTop: 12, display: "grid", gap: 8 }}>
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                    <strong style={{ fontSize: 11, letterSpacing: ".06em" }}>EXPERIMENTAL MODEL · FORMULA V3</strong>
                    <span className={"query-status " + (baselineSource === "formula_v3_frozen_reference" ? "query-status-waiting" : series.formula_v3_status === "shadow_ready" ? "query-status-ready" : "query-status-waiting")}>
                      {baselineSource === "formula_v3_frozen_reference"
                        ? "FROZEN TEST · NOT OPERATIONAL"
                        : series.formula_v3_source === "collector_v4_sqlite_recomputed" || series.formula_v3_source === "collector_v4_sqlite" || series.formula_v3_source === "collector_v4_revision_cache"
                        ? series.formula_v3_status === "shadow_ready"
                          ? historical ? "HISTORICAL · FULLY READY" : (series.formula_v3_historical_points || []).some((point) => point.status === "READY") ? "LIVE FULLY READY · SAVED BUILD AVAILABLE" : "LIVE FULLY READY"
                          : series.formula_v3_status === "shadow_partial_ready"
                            ? historical ? "HISTORICAL · PARTIAL READY" : "LIVE · PARTIAL READY"
                            : historical ? "HISTORICAL WARMUP" : (series.formula_v3_historical_points || []).some((point) => point.status === "READY") ? "LIVE WARMUP · SAVED BUILD READY" : "LIVE WARMUP"
                        : series.formula_v3_status === "shadow_ready" ? "ARTIFACT · FULLY READY"
                          : series.formula_v3_status === "shadow_partial_ready" ? "ARTIFACT · PARTIAL READY"
                          : series.formula_v3_status === "shadow_warmup"
                            ? (series.formula_v3_historical_points || []).some((point) => point.status === "READY") ? "ARTIFACT READY · OUTSIDE LIVE WINDOW" : "ARTIFACT WARMUP"
                            : series.formula_v3_status === "shadow_no_overlap"
                              ? (series.formula_v3_historical_points || []).some((point) => point.status === "READY") ? "SAVED ARTIFACT READY · NO LIVE OVERLAP" : "NO TIME OVERLAP"
                              : "PREVIEW NOT AVAILABLE"}
                    </span>
                  </div>
                  {!historical && series.ai_live_preview_used && <div role="status" dir="rtl">پیش‌نمایش موقت مدل‌های درختی از آخرین داده؛ برای یادگیری River استفاده نمی‌شود.</div>}
                  {!historical && !series.ai_live_preview_used && series.ai_live_preview_reason &&
                    recoveryMessages[series.ai_live_preview_reason] && <div className="ai-operations-issues" role="status" dir="rtl">
                      {recoveryMessages[series.ai_live_preview_reason]}
                    </div>}
                  <FormulaV3AnalysisChart
                    historical={historical}
                    series={series}
                    aiModelMetrics={{
                      lightgbm: (aiStatus?.dual_comparison?.metrics || []).find((metric) => metric.series_id === series.series_id && metric.model_key === "lightgbm"),
                      catboost: (aiStatus?.dual_comparison?.metrics || []).find((metric) => metric.series_id === series.series_id && metric.model_key === "catboost"),
                    }}
                    aiWalkforwardMetrics={series.ai_walkforward_metrics}
                    aiWalkforwardSummary={series.ai_walkforward_summary}
                    mode={baselineSource === "formula_v3_frozen_reference" ? "frozen" : "live"}
                    requestedWindowHours={requestedWindowHours}
                    chartRangeKey={chartRangeKey}
                    onRequestWindowHours={onRequestWindowHours}
                    onNavigateWindow={onNavigateWindow}
                    onReturnToLive={onReturnToLive}
                    windowFromMs={windowFromMs}
                    windowToMs={windowToMs}
                  />
                  <small style={{ color: "var(--muted)", fontSize: 9 }}>Read-only comparison · model points are calculated for the selected historical window from Collector V4. Formula v3 does not change active Baseline, alerts, Core decisions or Collector behavior.</small>
                </section>
                {hasThresholdInput && !hasBaselineMedian && (
                  <p className="query-threshold-notice">Threshold values are saved for this query, but no active READY Baseline median points are available to draw the lines.</p>
                )}
                {displaySeries.baseline_points?.length && !hasInnerQuantiles && baselineSource === "core_active" && (
                  <p className="query-baseline-notice">
                    P25–P75 values are not stored in this Core active Baseline version.
                  </p>
                )}
                <div className="query-baseline-legend">
                  <span><i className="query-legend-live" /> OBSERVED TELEMETRY</span>
                  <span><i className="query-legend-baseline" /> {baselineSource === "formula_v3_candidate" ? "FORMULA V3 EXPECTED" : "CORE BASELINE MEDIAN"}</span>
                  <span><i className="query-legend-outer-band" /> {baselineSource === "formula_v3_candidate" ? "CALIBRATED 80% BAND" : "ROBUST ENVELOPE · ±3σ / P10–P90"}</span>
                  <span><i className="query-legend-inner-band" /> {baselineSource === "formula_v3_candidate" ? "CALIBRATED 50% BAND" : "INNER BAND · P25–P75"}</span>
                  {thresholdValues.abovePercent !== null && <span><i className="query-legend-threshold-upper" /> +{percentLabel(thresholdValues.abovePercent)} ABOVE</span>}
                  {thresholdValues.belowPercent !== null && <span><i className="query-legend-threshold-lower" /> −{percentLabel(thresholdValues.belowPercent)} BELOW</span>}
                  <small>{baselineSource === "formula_v3_candidate"
                    ? `FORMULA V3 · LIVE COLLECTOR RECOMPUTE · MODEL r${String(series.formula_v3_live_meta?.diagnostics?.cache_model_revision ?? "—")}`
                    : series.baseline_status === "active"
                    ? `CORE BASELINE · VERSION ${series.baseline_id || "ACTIVE"}`
                    : series.baseline_status === "active_no_ready_slots"
                      ? "CORE BASELINE · NO READY SLOTS IN THIS WINDOW"
                      : series.baseline_status === "unavailable"
                        ? "CORE BASELINE · NOT ACTIVATED"
                        : "CORE BASELINE · " + String(series.baseline_status || "UNKNOWN").replace(/_/g, " ").toUpperCase()}</small>
                </div>
                <div className="query-chart-foot">
                  <span>SOURCE · COLLECTOR V4 HOT/COLD SQLITE</span>
                  <span>{latest ? `${historical ? "WINDOW END" : "LATEST"} · ${timeLabel(latest.timestamp_ms)} IRAN` : series.reason || statusText(series)}</span>
                </div>
                {series.source_audit && (
                  <small className="query-source-audit">
                    {series.max_sample_gap_seconds ? <>
                      {series.points.length.toLocaleString("en-US")} native samples · {Number(series.source_audit.native_gap_count ?? 0)} intervals over {series.max_sample_gap_seconds}s
                    </> : <>
                    {"COLLECTOR V4 HOT/COLD RANGE AUDIT"} · {Number(series.source_audit.rows_included || 0).toLocaleString("en-US")} usable rows · {Number(series.source_audit.observed_two_minute_slots || 0).toLocaleString("en-US")} unique 2-min slots / {Number(series.source_audit.expected_two_minute_slots || 0).toLocaleString("en-US")} expected · {Number(series.source_audit.dashboard_same_slot_rows_collapsed || 0).toLocaleString("en-US")} same-slot duplicates collapsed · {typeof series.source_audit.slot_coverage_ratio === "number" ? (series.source_audit.slot_coverage_ratio * 100).toFixed(2) + "% coverage between first/last rows" : "coverage unavailable"}
                    {typeof series.source_audit.requested_window_slot_coverage_ratio === "number" && (
                      <> · selected-window coverage {(series.source_audit.requested_window_slot_coverage_ratio * 100).toFixed(2)}% ({Number(series.source_audit.requested_window_observed_two_minute_slots || 0).toLocaleString("en-US")}/{Number(series.source_audit.requested_window_expected_two_minute_slots || 0).toLocaleString("en-US")} slots) · missing {Number(series.source_audit.requested_window_missing_two_minute_slots || 0).toLocaleString("en-US")}</>
                    )}
                    · grid offset P95 {typeof series.source_audit.timestamp_offset_ms?.p95 === "number" ? series.source_audit.timestamp_offset_ms.p95.toLocaleString("en-US") + " ms" : "—"}
                    {typeof series.source_audit.source_cadence?.median_seconds === "number" && (
                      <> · canonical cadence P50/P95 {Number(series.source_audit.source_cadence.median_seconds).toFixed(1)}/{Number(series.source_audit.source_cadence.p95 ?? 0).toFixed(1)} s</>
                    )}
                    </>}
                    {typeof series.source_audit.ingest_lag_seconds_at_collection?.p95 === "number" && (
                      <> · ingest lag at collection P95 {Number(series.source_audit.ingest_lag_seconds_at_collection.p95).toFixed(1)} s</>
                    )}
                    · source epoch timestamps displayed in Asia/Tehran (no epoch timezone rewrite)
                    {Number.isSafeInteger(series.source_audit.source_timestamp_min_ms) && Number.isSafeInteger(series.source_audit.source_timestamp_max_ms) && (
                      <> · eligible timestamp span {timeLabel(Number(series.source_audit.source_timestamp_min_ms))} — {timeLabel(Number(series.source_audit.source_timestamp_max_ms))} IRAN</>
                    )}
                    {series.source_audit.rows_excluded_by_reason && Object.entries(series.source_audit.rows_excluded_by_reason as Record<string, unknown>).some(([, count]) => Number(count) > 0) && (
                      <> · excluded {Object.entries(series.source_audit.rows_excluded_by_reason as Record<string, unknown>)
                        .filter(([, count]) => Number(count) > 0)
                        .map(([reason, count]) => reason + " " + Number(count).toLocaleString("en-US"))
                        .join(", ")}</>
                    )}
                  </small>
                )}
              </article>
            );
          })}
        </div>
      ) : (
        <div className="query-analytics-empty">No queries match the current filter.</div>
      )}
    </section>
  );
}



type FoundationHealthItem = {status:string;graph_name?:string;origin?:number;training?:boolean;training_failed?:boolean;error?:string;error_stage?:string;
  sampling?:string|null;observed_bins?:number;context_bins?:number;training_windows_available?:boolean;checkpoint?:string;
  info?:{trained?:number;selected?:string;validation_targets_by_step?:number[]};
  last_gap?:{first_missing_ms:number;slots:number;reason:string;receipt_window_ms?:number|null}};
const gapReasons: Record<string,string> = {
  origin_not_published: "مبدأ در بررسی بعدی موجود بود؛ پیش‌بینی ثبت نشد",
  origin_missing_in_snapshot: "مبدأ در دادهٔ خوانده‌شده نبود",
  receipt_unknown: "زمان دریافت کامل نیست",
  no_receipt_window: "هدف هم‌زمان با مبدأ یا پیش از آن دریافت شد",
};
const recoveryMessages: Record<string,string> = {
  recovering_history: "در حال بازیابی داده‌های زمان توقف؛ صدور باند جدید و یادگیری River برای این گراف موقتاً متوقف است.",
  source_stale: "دادهٔ تازه نرسیده است. باند آیندهٔ مدل‌های درختی تا دریافت دادهٔ معتبر نمایش داده نمی‌شود.",
  waiting_for_contiguous_source: "در ۶۱ نمونهٔ اخیر شکاف وجود دارد. Worker برای تکمیل تاریخچه دوباره تلاش می‌کند.",
  insufficient_history: "برای پیش‌بینی به ۶۱ نمونهٔ متوالی نیاز است.",
  last_61_source_slots_are_not_contiguous: "به دلیل شکاف در ۶۱ نمونهٔ اخیر، پیش‌نمایش در دسترس نیست.",
  insufficient_history_for_61_point_live_features: "تاریخچه برای محاسبهٔ باند آینده کافی نیست.",
};
const missingReasons: Record<string,string> = {
  late_forecast: "صدور پس از دریافت یا هم‌زمان با آن",
  unknown_issue_time: "زمان صدور ثبت نشده",
  missing_receipt: "زمان دریافت نامشخص",
  wrong_horizon: "فقط پیش‌بینی چندگامی موجود است",
  not_published: "منتشر نشده",
  source_gap: "وقفه در دادهٔ مبدأ",
  no_adjacent_observation: "در گام قبلی نمونه‌ای ثبت نشده است",
};
function FoundationHealth({signalIds, graphNames}: {signalIds: string[]; graphNames: Record<string,string>}) {
  const [signals,setSignals] = useState<Record<string,Record<string,FoundationHealthItem>>>({});
  const [unavailable,setUnavailable] = useState(false);
  useEffect(()=>{
    const controller = new AbortController();
    const {signal} = controller;
    let busy = false;
    const refresh = async () => {
      if (document.hidden || busy || signal.aborted) return;
      busy = true;
      try {
        const data = await fetchJson<typeof signals>("/api/ai/foundation?summary=1&sid=*", signal);
        if (!signal.aborted) { setSignals(data); setUnavailable(false); }
      } catch {
        if (!signal.aborted) { setUnavailable(true); setSignals({}); }
      } finally { busy = false; }
    };
    void refresh();
    const id = window.setInterval(refresh, 30000);
    document.addEventListener("visibilitychange", refresh);
    return ()=>{ controller.abort(); window.clearInterval(id); document.removeEventListener("visibilitychange", refresh); };
  },[]);
  return <section className="ai-operations-card" aria-label="Foundation worker">
    <strong>FOUNDATION · LIVE</strong>
    {!Object.keys(signals).length && <small>{unavailable?"API unavailable":"Checking…"}</small>}
    <div style={{display:"grid",gridTemplateColumns:"repeat(auto-fit,minmax(195px,1fr))",gap:10,marginBlock:8}}>
    {signalIds.flatMap(signal=>Object.keys(signals[signal] ?? {}).map(model=>{
      const info=signals[signal]?.[model];
      return <div key={signal+model} style={{borderInlineStart:"3px solid "+(model==="toto"?"#e44e96":"#16a34a"),paddingInline:9,overflowWrap:"anywhere"}}>
        <strong>{graphNames[signal] || info?.graph_name || signal} · {model.toUpperCase()}</strong>
        <div>{info?.status ?? (signals[signal]?"API unavailable":"Checking…")}</div>
        {info?.sampling && <div dir="rtl">
          <div>{info.observed_bins} بازهٔ دارای مشاهده از {info.context_bins} بازهٔ ورودی</div>
          <div>{info.checkpoint==="base" || info.info?.selected==="base" ? "مدل پایه" :
            info.info?.selected==="trained" ? "نسخهٔ آموزش‌دیدهٔ جدید" : "نسخهٔ قبلی حفظ شد"}</div>
          {!info.training_windows_available && <small>در انتظار دادهٔ کافی برای آموزش و اعتبارسنجی</small>}
          {info.info?.validation_targets_by_step && <small>تعداد اهداف واقعی اعتبارسنجی از گام ۱ تا ۱۰:{" "}
            <bdi dir="ltr">{info.info.validation_targets_by_step.join(" · ")}</bdi></small>}
        </div>}
        {info?.error && <div className="ai-operations-issues" dir="auto">{info.error_stage} · {info.error}</div>}
        {info?.last_gap && <small dir="rtl">آخرین وقفه در این اجرا: {info.last_gap.slots} گام · {new Date(info.last_gap.first_missing_ms).toLocaleString("fa-IR",{timeZone:"Asia/Tehran"})}
          {" · "}{gapReasons[info.last_gap.reason] ?? info.last_gap.reason}
          {info.last_gap.receipt_window_ms != null && <> · فاصلهٔ دریافت مبدأ و اولین هدف: <bdi>{(info.last_gap.receipt_window_ms/1000).toFixed(1)}</bdi> ثانیه</>}</small>}
        {info && <div dir="rtl">آموزش مستقل · {info.training ? "در حال اجرا" : info.training_failed ? "ناموفق؛ در انتظار تلاش مجدد" : "در حال اجرا نیست"}
          {info.info?.trained ? ` · آخرین آموزش: ${new Date(info.info.trained).toLocaleString("fa-IR",{timeZone:"Asia/Tehran"})}` : ""}</div>}
        {!!info?.origin && <small>Last input · {new Date(info.origin).toLocaleString("en-GB",{timeZone:"Asia/Tehran"})} Tehran</small>}
      </div>;
    }))}
    </div>
    <small>Enable each overlay on the live charts. These models run in a separate worker.</small>
  </section>;
}

type SeriesMeta = { graph_name?: string | null; semantic?: string | null; unit?: string | null };

function AIModelCenter({ signalIds, status, graphNames, seriesMeta, onRefresh, eventTime, setEventTime }: {
  signalIds: string[]; status: AIStatus | null; graphNames: Record<string,string>;
  seriesMeta: Record<string, SeriesMeta>; onRefresh: () => Promise<void>; eventTime:boolean; setEventTime:(v:boolean)=>void
}) {
  const [days, setDays] = useState("100");
  const [paired,setPaired]=useState(false);
  const [busy, setBusy] = useState("");
  const [actionError, setActionError] = useState("");
  const [actionMessage, setActionMessage] = useState("");
  const training = status?.training_control || {};
  const worker = status?.worker_control || {};
  const walkforward = status?.walkforward_control || {};
  const latestReplay = walkforward.reports?.[eventTime?"event_time":"receipt_time"];
  const replayReport = signalIds.some(sid=>latestReplay?.series?.[sid]) ? latestReplay : undefined;
  const walkforwardProgress = walkforward?.progress || {};
  const progress = training?.progress || {};
  const report = status?.dual_training_report || {};
  const seriesReports = Array.isArray(report?.series) ? report.series.filter(r=>signalIds.includes(r.series_id)) : [];
  const liveMetrics = status?.dual_comparison?.metrics || [];
  const workerSeries = worker?.worker?.series || status?.dual_worker?.series || {};
  const candidateStates = status?.dual_comparison?.candidate_state || [];
  const modelArtifacts = status?.model_artifacts || {};
  const autoTraining = worker?.auto_training || worker?.worker?.auto_training || {};
  const autoTrainingProgress = worker?.auto_training_progress || {};
  const batchTraining = worker?.worker?.batch_training || {};
  const liveHealth = status?.live_health || {};
  const liveSignals = liveHealth?.signals || {};
  const healthIssues: string[] = Array.isArray(liveHealth?.problems) ? liveHealth.problems.filter(issue=>!Object.keys(liveSignals).some(sid=>!signalIds.includes(sid) && issue.startsWith(`${sid}:`))) : [];
  const signalName = (sid:string) => graphNames[sid] || sid;
  const isTrafficSeries = (sid:string) => {
    const meta = seriesMeta[sid];
    if (meta?.semantic) return String(meta.semantic).toLowerCase().includes("traffic");
    if (meta?.unit === "bps") return true;
    return /traffic|bandwidth/i.test(signalName(sid));
  };
  const episodes=status?.dual_worker?.episodes??{};
  const signalEvidence = signalIds.map(sid=>({sid,signal:liveSignals[sid]??{}}));
  const treeEvidence = signalIds.flatMap(sid=>Object.keys(liveSignals[sid]?.models??{}).map(model=>({
    sid,model,metrics:liveSignals[sid]?.models?.[model]??{}
  })));
  const percentOrDash = (value: number | null | undefined) =>
    value == null || !Number.isFinite(Number(value)) ? "—" : `${Number(value).toFixed(1)}%`;
  const durationOrDash = (value: unknown) => {
    if (value == null || !Number.isFinite(Number(value))) return "—";
    const seconds = Math.max(0, Math.round(Number(value) / 1000));
    return seconds < 60 ? `${seconds}s` : `${Math.floor(seconds / 60)}m ${seconds % 60}s`;
  };
  const isTraining = Boolean(training.running);
  const isWorker = Boolean(worker.running);
  const isWalkforward = Boolean(walkforward.running);
  const isBusy = Boolean(busy);
  const isCurrentModelGeneration = liveHealth.model_generation_ready===true;
  const canStartWorker = report?.status === "ready_for_shadow" && isCurrentModelGeneration && !isTraining && !isWorker;
  const runAction = async (key: string, action: () => Promise<unknown>, success: string) => {
    setBusy(key); setActionError(""); setActionMessage("");
    try {
      await action();
      setActionMessage(success);
      await onRefresh();
    } catch (reason) {
      setActionError(errorMessage(reason));
    } finally {
      setBusy("");
    }
  };
  const offlineMetric = (sid: string, model: string) => {
    const series = seriesReports.find((item) => item.series_id === sid);
    const value = series?.models?.[model]?.metrics?.mean_pinball_loss;
    return Number.isFinite(Number(value)) ? Number(value).toFixed(5) : "—";
  };
  const metricItem = (sid: string, model: string) =>
    liveMetrics.find((metric) => metric.series_id === sid && metric.model_key === model);
  const liveMetric = (sid: string, model: string) => {
    const item = metricItem(sid, model);
    return item && Number.isFinite(Number(item.mean_pinball_loss)) ? Number(item.mean_pinball_loss).toFixed(5) : "—";
  };
  const livePercent = (sid: string, model: string, field: string) => {
    const value = Number(metricItem(sid, model)?.[field as keyof NonNullable<ReturnType<typeof metricItem>>]);
    return Number.isFinite(value) ? `${value.toFixed(1)}%` : "—";
  };
  const candidateState = (sid: string, model: string) =>
    candidateStates.find((row) => row.series_id === sid && row.model_key === model) || {};
  const riverCount = (sid: string, model: string) => {
    const item = candidateState(sid, model);
    return Number(item?.river_updates || 0).toLocaleString("en-US");
  };
  const modelMeta = (sid: string, model: string) =>
    seriesReports.find((item) => item.series_id === sid)?.models?.[model] || {};
  const riverCard = (sid: string, model: string) => workerSeries[sid]?.river_model_cards?.[model] || {};
  const formatBytes = (value: unknown) => {
    const bytes = Number(value);
    if (!Number.isFinite(bytes) || bytes <= 0) return "—";
    return bytes >= 1024 * 1024 ? `${(bytes / (1024 * 1024)).toFixed(1)} MB` : `${Math.max(1, Math.round(bytes / 1024))} KB`;
  };
  const formatIranTime = (value: unknown) => {
    const timestamp = Number(value);
    return Number.isFinite(timestamp) && timestamp > 0
      ? new Date(timestamp).toLocaleString("en-GB", { timeZone: "Asia/Tehran", day: "2-digit", month: "short", hour: "2-digit", minute: "2-digit" }) + " IRAN"
      : "—";
  };
  const autoProgressPct = Math.max(0, Math.min(100, Number(autoTrainingProgress?.percent || 0)));
  const retrainDueAt = Number(batchTraining?.retrain_due_at_ms || 0);
  const pct = Math.max(0, Math.min(100, Number(progress.percent || 0)));
  const progressAge = Number.isFinite(Number(training.progress_age_seconds)) ? Number(training.progress_age_seconds) : null;
  const elapsedSeconds = Number.isFinite(Number(training.elapsed_seconds)) ? Number(training.elapsed_seconds) : null;
  const durationLabel = (seconds: number | null) => seconds === null ? "—" : seconds >= 3600
    ? `${Math.floor(seconds / 3600)}h ${Math.floor((seconds % 3600) / 60)}m`
    : seconds >= 60 ? `${Math.floor(seconds / 60)}m ${seconds % 60}s` : `${seconds}s`;
  const trainingState = isTraining ? (training.status === "stalled" ? "NO RECENT PROGRESS" : "TRAINING") : training.status === "completed" ? "TRAINING COMPLETE" : training.status === "failed" ? "TRAINING FAILED" : training.status === "stopped" || training.status === "interrupted" ? "TRAINING STOPPED" : "READY";
  return (
    <section className="ai-model-center" id="model-center" aria-label="AI model training and management">
      <p dir="rtl">آموزش دستی و بازپخش برای سری‌های همین صفحه است. Worker و توقف کارهای در حال اجرا مشترک‌اند.</p>
      <div className="ai-center-heading">
        <div className="ai-center-title"><BrainCircuit size={19} /><div><strong>AI MODEL CENTER</strong><small>LightGBM · CatBoost · Toto · Chronos · River</small></div></div>
        <span className={`ai-state-pill ${liveHealth.overall==="healthy" ? "is-running" : ""}`}>
          {status ? `TREE WORKER · ${String(liveHealth.overall??"waiting").toUpperCase()}` : "CHECKING WORKER"}
        </span>
      </div>
      <div className="ai-live-matrix" dir="rtl">
        <div><strong>آخرین وضعیت مدل‌ها · آمار باند رخداد در ۲۴ ساعت منتهی به آخرین مشاهده</strong>
          <label><input type="checkbox" checked={paired} onChange={e=>setPaired(e.target.checked)}/> فقط زمان‌های مشترک مدل‌های فعال در هر نمودار</label></div>
        {signalIds.map(sid=>{
          const item=episodes[sid], point=item?.latest, state=workerSeries[sid];
          const guard=state?.live_behavior?.guard;
          const traffic=isTrafficSeries(sid);
          return <div key={sid}>
            <ModelEvidence title={`${signalName(sid)} · ${formatIranTime(point?.t)} · ${item?.observed_slots??0} مشاهده`}
              bands={point?.bands} value={point?.value} scores={(paired?item?.day?.paired:item?.day?.models)??{}}
              format={v=>traffic?`${(v/1e9).toFixed(2)} Gb/s`:Math.round(v).toLocaleString("en-US")}
              eligibility={state?.impulse_diagnostics?.river_eligibility} unavailable={item?.unavailable}
              errors={state?.model_errors} stale={!isWorker || !liveHealth.heartbeat_ok || liveSignals[sid]?.source_state!=="fresh"}/>
            {guard && <small>محافظ در آخرین چرخه: {guards[guard.guard_state]??guard.guard_state} · {guard.guard_age_slots*2} دقیقه
              {" · "}اطمینان هفتگی گام بعد {percentOrDash(100*guard.weekly_confidence)} · صف تأیید {state?.impulse_diagnostics?.deferred_slots??0}</small>}
            {guard?.protected_current && <div role="status" className="ai-operations-issues">
              <strong>{guard.reference_expired ? "حفاظت طولانی؛ مرجع پیش از تغییر منقضی شده" : "یادگیری این نمونه تحت حفاظت است"}</strong>
              <div>{guard.event_reference_available === false
                ? "مرجع رخداد برای گام بعد نامطمئن است؛ حدود هشدار صادر نمی‌شود. وضعیت پیش‌بینی هر مدل جداگانه نمایش داده می‌شود."
                : "مرجع رخداد برای گام بعد در دسترس است."}</div>
              {guard.reference_expired && <small>تأییدهای اخیر سطح تاریخی: {guard.historical_support} · حداقل لازم: {guard.confirmation_required}</small>}
              {guard.event_reference_reason==="incompatible_weekly_prefix" && <small>هفته‌های سازگار با سطح قبل از تغییر برای تعیین مرجع رخداد کافی نیستند.</small>}
              {guard.guard_deviation_pct != null && <small>اختلاف مشاهده با مرجع فعلی: <bdi>{guard.guard_deviation_pct.toFixed(1)}%</bdi></small>}
              {guard.raw_guard_difference_pct != null && <small>اختلاف مشاهده با ورودی مدل: <bdi>{guard.raw_guard_difference_pct.toFixed(1)}%</bdi></small>}
            </div>}
            {item?.error && <span role="alert">خواندن وضعیت باندها ناموفق بود: {item.error}</span>}
          </div>;
        })}
        <small>WAPE از پیش‌بینی‌های یک‌گامی ثبت‌شده پیش از دریافت مشاهده محاسبه می‌شود، حتی اگر مرجع رخداد نامطمئن باشد. پوشش فقط روی باندهای معتبر سنجیده می‌شود. مبنای مقایسه، آخرین مقدار واقعی در زمان صدور است. برای دیدن تعداد نمونه و خطای هر دو روش، نتیجهٔ مقایسه را باز کنید. در حالت مشترک، زمان‌های مشترک برای هر شاخص جدا انتخاب می‌شوند.</small>
      </div>
      <section className="ai-operations-card ai-continuity" dir="rtl" aria-label="پیوستگی پیش‌بینی و یادگیری">
        <div className="ai-operations-heading">
          <strong>پیوستگی پیش‌بینی و یادگیری</strong>
          <small dir="ltr">PID {worker.worker?.pid ?? "—"} · {worker.worker?.worker_session_id?.slice(0,8) ?? "—"} · {worker.worker?.stop_reason ?? formatIranTime(worker.worker?.started_ms)}</small>
        </div>
        {!liveHealth.heartbeat_ok && <div className="ai-operations-issues">ارتباط زنده تأیید نشده است؛ مقادیر مربوط به آخرین چرخهٔ ثبت‌شده‌اند.</div>}
        {!signalIds.length && <small>در انتظار اطلاعات منبع و مدل‌ها…</small>}
        <div className="ai-continuity-grid">
          {signalIds.map(sid=>{
            const state = workerSeries[sid];
            const diag = state?.impulse_diagnostics;
            const clock = state?.live_behavior?.clock;
            const weekly = seriesReports.find(r=>r.series_id===sid)?.training_diagnostics?.feature_matrix?.weekly_missing;
            return <article key={sid}>
              <strong>{signalName(sid)}</strong>
              {state?.status && recoveryMessages[state.status] && <div role="status">{recoveryMessages[state.status]}</div>}
              {!!state?.missing_recent_slots && <small>تعداد نمونه‌های غایب در پنجرهٔ اخیر: {state.missing_recent_slots} · آخرین شکاف: <bdi>{formatIranTime(state.latest_missing_slot_ms)}</bdi></small>}
              {state?.live_behavior?.guard?.protected_current && <small>تغییر سطح هنوز تأیید نشده است. این نمونه فعلاً وارد یادگیری نمی‌شود.</small>}
              {Object.values(diag?.river_eligibility ?? {}).includes("no_forecast") &&
                <small>برای بعضی مدل‌ها پیش‌بینی معتبر قبلی موجود نیست. یادگیری با رسیدن نتیجهٔ یک پیش‌بینی معتبر و تأیید نمونه ادامه می‌یابد.</small>}
              <small>آخرین ورودی: <bdi>{formatIranTime(state?.latest_timestamp_ms)}</bdi> · زمان مورد انتظار: <bdi>{formatIranTime(clock?.due_ms)}</bdi></small>
              <small>بررسی منبع: <bdi>{formatIranTime(clock?.checked_ms)}</bdi> · <bdi>{clock?.state?.replace(/_/g," ") ?? state?.status ?? "—"}</bdi></small>
              <table>
                <thead><tr><th>مدل</th><th>یک‌گام برای ورودی اخیر</th><th>River</th></tr></thead>
                <tbody>{Object.keys(liveSignals[sid]?.models??{}).map(key=>{
                  const reason=diag?.missing_forecast_reason?.[key];
                  const outcome=diag?.one_step?.[key];
                  return <tr key={key}>
                    <th dir="ltr">{key}</th>
                    <td className={reason?"ai-step-warning":""}>{outcome==="settled"?"تسویه شد":<bdi>{missingReasons[reason??outcome??""] ?? (reason??outcome??"—").replace(/_/g," ")}</bdi>}</td>
                    <td dir="ltr">{diag?.river_eligibility?.[key]?.replace(/_/g," ")??"—"}</td>
                  </tr>;
                })}</tbody>
              </table>
              {weekly && <small>وقفه‌های هفتگی در آموزش · ابتدای تاریخچه: {weekly.warmup} · زمان فاقد داده: {weekly.absent_source} · ناموجود با وجود داده: {weekly.unavailable_with_source} · فقدان پس از دورهٔ اولیه: <bdi>{percentOrDash(weekly.missing_after_warmup_pct)}</bdi></small>}
            </article>;
          })}
        </div>
      </section>
      <FoundationHealth signalIds={signalIds} graphNames={graphNames} />
      <div className="ai-operations-grid" aria-label="Live AI operations and total performance">
        <article className="ai-operations-card" aria-label="Live AI system health">
          <div className="ai-operations-heading"><strong>SHARED WORKER HEALTH</strong><span className={`ai-health-indicator ai-health-${String(liveHealth.overall || "waiting")}`}>{String(liveHealth.overall || "NO STATUS").replace(/_/g, " ").toUpperCase()}</span></div>
          <small>Verified against the latest status response · refreshes every 5 seconds</small>
          <div className="ai-operations-kpis">
            <div><span>Watcher / Worker</span><b>{liveHealth.heartbeat_ok ? "HEARTBEAT OK" : liveHealth.worker_running ? "WATCHER STALE" : "STOPPED"}</b></div>
            <div><span>Tree model artifacts</span><b>{treeEvidence.filter(({metrics})=>metrics.artifact_ready).length} / {treeEvidence.length} READY</b></div>
            <div><span>Last completed cycle</span><b>{formatIranTime(liveHealth.last_cycle_ms)}</b></div>
            <div><span>Source check</span><b>{String(liveHealth.watch_status || "not reported").replace(/_/g, " ")}</b></div>
            <div><span>Learning / retraining</span><b>{String(liveHealth.training_status || "not reported").replace(/_/g, " ")}</b></div>
            <div><span>Heartbeat age</span><b>{durationOrDash(worker.heartbeat_age_ms)}</b></div>
          </div>
          <div className="ai-operations-signals">
            {signalEvidence.map(({ sid, signal }) => (
              <div className="ai-operations-signal" key={`health-${sid}`}>
                <strong>{signalName(sid)} <span className={`ai-health-indicator ai-health-${signal.source_state === "fresh" ? "healthy" : "degraded"}`}>{String(signal.source_error ? "source error" : signal.arrival || signal.source_state || "waiting").replace(/_/g," ").toUpperCase()}</span></strong>
                {signal.source_error && <div className="ai-operations-issues" dir="auto">{signal.source_error}</div>}
                <small>Features: {signal.feature_count ?? "—"}</small>
                <small>Source {formatIranTime(signal.latest_source_ms)} · age {durationOrDash(signal.source_age_ms)} · {String(signal.cycle_status || "waiting").replace(/_/g, " ")}</small>
                <small>Forecast {Number(signal.forecast_horizon_points || 0)} / 10 · next {formatIranTime(signal.next_forecast_ms)}</small>
                <small>River updates in last cycle {Number(signal.last_cycle_river_updates || 0)} · impulses skipped {Number(signal.last_cycle_impulses_skipped || 0)} · drift {signal.drift_detected ? "DETECTED" : "not flagged"}</small>
              </div>
            ))}
          </div>
          {healthIssues.length > 0 ? <div className="ai-operations-issues" role="status">{healthIssues.map((issue, i) => <div key={`${i}-${issue}`}>{issue}</div>)}</div> : <small>No active fault reported by the available checks. This does not certify prediction accuracy.</small>}
        </article>
        <article className="ai-operations-card" aria-label="Tree model performance">
          <div className="ai-operations-heading"><strong>TREE MODEL PERFORMANCE</strong><span className="ai-health-indicator">SETTLED · 7 DAYS</span></div>
          {treeEvidence.map(({ sid, model, metrics }) => <div className="ai-operations-performance-row" key={`performance-${sid}-${model}`}>
            <strong>{signalName(sid)} · {String(model).toUpperCase()} · {metrics.settled_samples_7d??0} samples</strong>
            <div><span>±5% hit rate</span><b>{Number(metrics.settled_samples_7d || 0) > 0 ? percentOrDash(metrics.success_rate_5pct) : "—"}</b></div>
            <div><span>WAPE</span><b>{Number(metrics.settled_samples_7d || 0) > 0 ? percentOrDash(metrics.wape_pct) : "—"}</b></div>
            <div><span>80% coverage</span><b>{Number(metrics.settled_samples_7d || 0) > 0 ? percentOrDash(metrics.coverage_80_pct) : "—"}</b></div>
            <div><span>80% band width (log1p)</span><b>{Number(metrics.settled_samples_7d || 0) > 0 && metrics.mean_width_80_log1p != null ? Number(metrics.mean_width_80_log1p).toFixed(5) : "—"}</b></div>
            <div><span>River updates</span><b>{Number(metrics.river_updates || 0).toLocaleString("en-US")}</b></div>
          </div>)}
          <small>Hit rate is forecast tolerance, not anomaly precision/recall. No anomaly F1 is claimed without labeled incidents. Band coverage should be near its nominal level, with width evaluated separately.</small>
        </article>
      </div>
      <div className="ai-center-controls">
        <label className="ai-days-control">Training / replay history
          <select value={days} onChange={(event) => setDays(event.target.value)} disabled={isTraining || isWalkforward || isBusy}>
            {[30, 60, 90, 100, 120, 180, 270, 365].map((value) => <option key={value} value={value}>{value} days</option>)}
          </select>
        </label>
        <div className="ai-action-buttons">
          {!isTraining ? (
            <button className="ai-action primary" disabled={isBusy || isWorker || isWalkforward} onClick={() => void runAction("train", () => startAiTraining(Number(days), signalIds), `Training started: ${signalIds.join(", ")}`)}>
              {busy === "train" ? <LoaderCircle className="ai-spin" size={15} /> : <Play size={15} />} Train configured tree models
            </button>
          ) : (
            <button className="ai-action danger" disabled={isBusy} onClick={() => void runAction("stop-train", stopAiTraining, "Training stop requested.")}>
              {busy === "stop-train" ? <LoaderCircle className="ai-spin" size={15} /> : <Square size={14} />} Stop training
            </button>
          )}
          {!isWorker ? (
            <button className="ai-action secondary" disabled={!canStartWorker || isBusy} title={!isCurrentModelGeneration ? "A compatible trained generation is required" : isTraining ? "Wait for training to finish" : "Start both live candidate forecasts and River residual learning"} onClick={() => void runAction("worker", () => startAiWorker(Number(days), 10), "Live 10-step forecasts and River residual learning started.")}>
              {busy === "worker" ? <LoaderCircle className="ai-spin" size={15} /> : <Play size={15} />} Start live forecasting
            </button>
          ) : (
            <button className="ai-action danger" disabled={isBusy} onClick={() => void runAction("stop-worker", stopAiWorker, "Worker stop requested.")}>
              {busy === "stop-worker" ? <LoaderCircle className="ai-spin" size={15} /> : <Square size={14} />} Stop worker
            </button>
          )}
        </div>
      </div>
      <div className="ai-training-progress">
        <div className="ai-progress-label"><span>{trainingState} · {progress.message || (isTraining ? "Preparing training…" : "No training job running")}</span><b>{isTraining ? `${pct}%` : progress.status === "completed" ? "100%" : "—"}</b></div>
        <div className="ai-progress-track"><div className="ai-progress-value" style={{ width: `${isTraining || progress.status === "completed" ? pct : 0}%` }} /></div>
        <small>{progress.current_series || "Training job"}{progress.current_model ? ` · ${progress.current_model}` : ""} {progress.days ? `· ${progress.days}-day history` : ""} · Elapsed {durationLabel(elapsedSeconds)} · Last update {durationLabel(progressAge)} ago</small>
        {training.status === "interrupted" && <div role="alert" dir="rtl" className="ai-training-warning">
          فرایند آموزش پیش از ثبت پایان کار متوقف شده است. {isCurrentModelGeneration ?
            `نسل سازگار در دسترس: ${String(report.model_generation_id ?? "—").slice(0,12)}` :
            "نسل سازگار آماده نیست."} برای بررسی آخرین مرحله، گزارش آموزش را ببینید.
        </div>}
        {training.status === "stalled" && <small className="ai-training-warning">No progress file update for at least 90 seconds. Check the live process log below before stopping the job.</small>}
        {Number.isFinite(Number(progress.current_iteration)) && Number(progress.total_iterations) > 1 && <small>Model iterations: {Number(progress.current_iteration).toLocaleString("en-US")} / {Number(progress.total_iterations).toLocaleString("en-US")}</small>}
      </div>
      <section className="ai-learning-status" aria-label="Walk-forward historical replay control">
        <div className="ai-learning-heading">
          <div>
            <strong>HISTORICAL WALK-FORWARD REPLAY</strong>
            <small dir="rtl">بازپخش یک‌گام LightGBM، CatBoost و River · پیش‌بینی‌های ثبت‌شدهٔ Toto و Chronos جداگانه بررسی می‌شوند.</small>
          </div>
          <span className={`ai-learning-pill ${isWalkforward ? "is-running" : walkforward.status === "failed" ? "is-error" : ""}`}>
            {isWalkforward ? `${walkforward.event_time?"EVENT-TIME":"RECEIPT-TIME"} · ${walkforward.status==="stalled"?"STALLED":"RUNNING"}` :
              String(replayReport?.status || "not_started").replace(/_/g, " ").toUpperCase()}
          </span>
        </div>
        <div className="ai-center-controls">
          <label className="ai-days-control" dir="rtl">مبنای بازپخش و نمایش نمودار
            <select value={eventTime?"event":"receipt"} disabled={isWalkforward || isBusy}
              onChange={e=>setEventTime(e.target.value==="event")}>
              <option value="receipt">زمان دریافت واقعی</option>
              <option value="event">شبیه‌سازی تاریخچهٔ واردشده</option>
            </select>
          </label>
          <div className="ai-action-buttons">
            {!isWalkforward ? (
              <button className="ai-action primary" disabled={isBusy || isTraining}
                title={isTraining ? "Wait for batch training to finish" : "Build causal one-step historical predictions for the selected history window"}
                 onClick={() => void runAction("walkforward", () => startAiWalkForwardReplay(Number(days),eventTime,signalIds), `Historical walk-forward replay started for ${days} days.`)}>
                {busy === "walkforward" ? <LoaderCircle className="ai-spin" size={15} /> : <Play size={15} />} Build historical accuracy
              </button>
            ) : (
              <button className="ai-action danger" disabled={isBusy}
                onClick={() => void runAction("stop-walkforward", stopAiWalkForwardReplay, "Walk-forward stop requested. Completed segments remain saved.")}>
                {busy === "stop-walkforward" ? <LoaderCircle className="ai-spin" size={15} /> : <Square size={14} />} Stop replay
              </button>
            )}
          </div>
        </div>
        <div className="ai-training-progress">
          <div className="ai-progress-label">
            <span>Last job · {walkforward.event_time?"Event-time":"Receipt-time"} · {walkforwardProgress.message || "No replay job recorded."}</span>
            <b>{isWalkforward ? `${Math.max(0, Math.min(100, Number(walkforwardProgress.percent || 0))).toFixed(0)}%` : walkforwardProgress.status === "completed" ? "100%" : "—"}</b>
          </div>
          <div className="ai-progress-track">
            <div className="ai-progress-value" style={{ width: `${isWalkforward || walkforwardProgress.status === "completed" ? Math.max(0, Math.min(100, Number(walkforwardProgress.percent || 0))) : 0}%` }} />
          </div>
          <small>
            {walkforwardProgress.current_series || "Preparing replay"}
            {walkforwardProgress.current_model ? ` · ${walkforwardProgress.current_model}` : ""}
            {walkforwardProgress.completed_segments !== undefined ? ` · ${Number(walkforwardProgress.completed_segments).toLocaleString("en-US")}/${Number(walkforwardProgress.total_segments || 0).toLocaleString("en-US")} daily segments` : ""}
            {walkforwardProgress.predicted_points !== undefined ? ` · ${Number(walkforwardProgress.predicted_points).toLocaleString("en-US")} replay points` : ""}
            {walkforward.elapsed_seconds !== undefined ? ` · Elapsed ${durationLabel(Number(walkforward.elapsed_seconds))}` : ""}
          </small>
          {walkforward.status === "stalled" && <small className="ai-training-warning">No progress update for at least 5 minutes. Check the replay log before stopping.</small>}
          {walkforwardProgress.error && <div className="ai-action-feedback is-error">{walkforwardProgress.error}</div>}
          {walkforward.log_tail && <details className="ai-log-details"><summary>Walk-forward replay log · latest output</summary><pre>{walkforward.log_tail}</pre></details>}
        </div>
        <small className="ai-learning-note" dir="rtl">
          {eventTime ? "شبیه‌سازی فرض می‌کند همهٔ داده‌های واردشده به ترتیب زمان مشاهده در دسترس بوده‌اند. این نتیجه عملکرد زنده نیست." :
            "پس از بخش اولیه، دریافت باید به ترتیب و حداکثر شش دقیقه بعد از هر اسلات باشد. دادهٔ واردشده با تأخیر ممکن است برای این حالت کافی نباشد."}
          {" "}هر روش بانک جدا دارد. بازپخش ۱۰۰ روزه با ۶۰ روز سابقهٔ اولیه آغاز می‌شود. برای ساخت ویژگی هر هدف، ۶۱ مشاهدهٔ قبلی متوالی لازم است.
        </small>
        {!replayReport && !isWalkforward && <small dir="rtl">برای این روش و نسخهٔ مدل، گزارش نهایی موجود نیست. بازپخش را جداگانه با دکمهٔ Build historical accuracy آغاز کنید.</small>}
        {replayReport?.series && <div className="ai-live-matrix" dir="rtl">
          <strong>آخرین گزارش · {replayReport.event_time?"شبیه‌سازی تاریخچه":"زمان دریافت واقعی"}</strong>
          {Object.entries(replayReport.series).filter(([id])=>signalIds.includes(id)).map(([sid,r])=><div key={sid}>
            <small>{r.training_window_days ?? replayReport.training_window_days} روز · {formatIranTime(r.completed_at_ms ?? replayReport.completed_at_ms)}</small>
            <bdi>{signalName(sid)}</bdi> · ورودی {r.source_rows} · پذیرفته‌شده {r.rows} · ویژگی کامل {r.feature_rows}
            {" · "}هدف بازپخش {r.predicted_points_in_this_run??0}
            {!eventTime && r.rejected_receipts && <small>دیررس {r.rejected_receipts.late} · نامشخص {r.rejected_receipts.unknown} · هم‌زمان یا خارج از ترتیب {r.rejected_receipts.unordered}</small>}
            {r.warm_until_ms && <small>پایان دورهٔ اولیه · {formatIranTime(r.warm_until_ms)}</small>}
            {r.first_prediction_ms && <small>هدف‌های این اجرا از {formatIranTime(r.first_prediction_ms)} تا {formatIranTime(r.last_prediction_ms)} · استفادهٔ مجدد از {r.segments_reused} بخش از {r.segments} بخش</small>}
            {r.reason && <span role="status">سابقهٔ معتبر کافی نیست · <bdi>{r.reason}</bdi></span>}
            {r.paired_comparison && <details><summary>مقایسهٔ WAPE روی زمان‌های مشترک</summary>
              {Object.entries(r.paired_comparison).map(([period,row])=><p key={period} dir="ltr">
                {period} · {row.n} / {row.eligible} · {Object.keys(row.wape_pct).length ? Object.entries(row.wape_pct).map(([k,v])=>`${k}: ${percentOrDash(v)}`).join(" · ") : "WAPE unavailable"}
              </p>)}
            </details>}
          </div>)}
        </div>}
      </section>
      <section className="ai-learning-status" aria-label="Online learning and retraining status">
        <div className="ai-learning-heading">
          <div><strong>MODEL LEARNING STATUS</strong><small>Batch model refresh and River online residual learning are tracked separately.</small></div>
          <span className={`ai-learning-pill ${autoTraining.status === "running" ? "is-running" : autoTraining.status === "failed" ? "is-error" : ""}`}>
            {autoTraining.status === "running" ? "AUTO RETRAINING" : autoTraining.status === "failed" ? "RETRAIN FAILED" : isWorker ? "WORKER RUNNING" : "WORKER STOPPED"}
          </span>
        </div>
        <div className="ai-learning-summary-grid">
          <div><span>LAST BATCH TRAINING</span><strong>{formatIranTime(batchTraining?.trained_at_ms || report?.trained_at_ms)}</strong></div>
          <div><span>NEXT SCHEDULED REFRESH</span><strong>{formatIranTime(retrainDueAt)}</strong></div>
          <div><span>RETRAIN POLICY</span><strong>{batchTraining.retrain_interval_hours ? `${batchTraining.retrain_interval_hours}h · adaptive / drift` : "—"}</strong>
            {liveHealth.schedule_driver && <small>{signalName(liveHealth.schedule_driver.signal)} · {liveHealth.schedule_driver.model}</small>}</div>
          <div><span>RIVER LEARNING RULE</span><strong>Eligible settled one-step forecasts only</strong></div>
        </div>
        <small className="ai-learning-note">Worker heartbeat: {formatIranTime(worker.heartbeat_timestamp_ms)} · Last completed cycle: {formatIranTime(worker.last_cycle_timestamp_ms)} · Source watcher: {String(worker.source_watch_status || "not_reported").replace(/_/g, " ")}{worker.last_source_check_error ? ` · Last check error: ${worker.last_source_check_error}` : ""}</small>
        {worker.watcher_stale && <div className="ai-training-warning">The worker process exists but its source-watch heartbeat is stale. Live forecasts may stop advancing; inspect the worker log and restart it.</div>}
        {autoTraining.status === "running" && <div className="ai-auto-retrain-progress">
          <div><span>{autoTraining.message || "Refreshing batch models"} · {autoTraining.reason || "scheduled"}</span><b>{autoProgressPct}%</b></div>
          <div className="ai-progress-track"><div className="ai-progress-value" style={{ width: `${autoProgressPct}%` }} /></div>
          <small>{autoTrainingProgress?.current_series || "Automatic training"} {autoTrainingProgress?.current_model ? `· ${autoTrainingProgress.current_model}` : ""} {autoTrainingProgress?.message ? `· ${autoTrainingProgress.message}` : ""}</small>
        </div>}
        {autoTraining.status === "failed" && <div className="ai-action-feedback is-error">{autoTraining.error || "Automatic retraining failed. Existing model files are retained if publication did not complete."}</div>}
        {autoTraining.status === "failed" && Number(autoTraining.retry_after_ms) > 0 && <small className="ai-learning-note">Automatic retry after: {formatIranTime(autoTraining.retry_after_ms)}. The previous complete model generation remains active.</small>}
        <div className="ai-learning-signal-grid">
          {signalIds.map(sid => {
            const item = workerSeries[sid] || {};
            const label = signalName(sid);
            return <div className="ai-learning-signal-card" key={sid}>
              <strong>{label}</strong>
              <div><span>Source status</span><b>{String(item.status || "waiting").replace(/_/g, " ").toUpperCase()}</b></div>
              <div><span>Settled candidate forecasts this cycle</span><b>{Number(item.candidate_forecasts_settled || 0).toLocaleString("en-US")}</b></div>
              <div><span>River updates this cycle</span><b>{Number(item.river_updates_this_cycle || 0).toLocaleString("en-US")}</b></div>
              <div><span>Impulse samples skipped</span><b>{Number(item.impulse_samples_excluded || 0).toLocaleString("en-US")}</b></div>
              <small>Latest source: {formatIranTime(item.latest_timestamp_ms)} · Horizon: {Number(item.forecast_horizon_points || 0)} / 10</small>
            </div>;
          })}
        </div>
        <div className="ai-learning-model-table-wrap">
          <table className="ai-model-table ai-learning-model-table">
            <thead><tr><th>Signal</th><th>Model</th><th>River updates · this cycle</th><th>River updates · current generation</th><th>Live settled samples · 7D</th><th>Last settled forecast</th></tr></thead>
            <tbody>{signalIds.flatMap((sid) => Object.keys(liveSignals[sid]?.models ?? {}).map((model) => {
              const metric = metricItem(sid, model);
              const cycleUpdates = Number(workerSeries[sid]?.river_updates_by_model_this_cycle?.[model] || 0);
              const label = signalName(sid);
              return <tr key={`learning-${sid}-${model}`}><td>{label}</td><td>{model === "lightgbm" ? "LightGBM" : "CatBoost"}</td><td>{cycleUpdates.toLocaleString("en-US")}</td><td>{riverCount(sid, model)}</td><td>{Number(metric?.n || 0).toLocaleString("en-US")}</td><td>{formatIranTime(metric?.last_settled_at_ms)}</td></tr>;
            }))}</tbody>
          </table>
        </div>
        <div className="ai-data-card-heading">
          <div><strong>MODEL DATA CARDS</strong><small>Artifact identity, training evidence, validation and live adaptation for each signal/model pair.</small></div>
          <span>Generation · {String(report?.model_generation_id || "legacy").slice(0, 12)}</span>
        </div>
        {seriesReports.map(s=>{
          const comparison=s.holdout_comparison;
          return comparison && <div key={s.series_id} dir="rtl" className="ai-learning-note">
            <bdi>{signalName(s.series_id)}</bdi> · منتخب اعتبارسنجی: <bdi>{s.winner_by_selection_pinball}</bdi>
            {" · "}کمترین خطای Holdout: <bdi>{comparison.leaders.join(" = ")}</bdi>
            {" · "}اختلاف خطای Pinball مدل منتخب با بهترین نتیجه: {comparison.selected_excess_loss.toPrecision(4)}
            {" · "}این مقایسه فقط برای ارزیابی است.
          </div>;
        })}
        <div className="ai-data-card-grid">
          {signalIds.flatMap((sid) => Object.keys(liveSignals[sid]?.models ?? {}).map((model) => {
            const meta = modelMeta(sid, model);
            const river = riverCard(sid, model);
            const artifact = modelArtifacts?.[sid]?.[model as "lightgbm" | "catboost"] || {};
            const riverArtifact = modelArtifacts?.[sid]?.river?.[model] || {};
            const adaptation = workerSeries[sid]?.adaptation || {};
            const active = workerSeries[sid]?.active_model === model;
            const upperSid = signalName(sid);
            return <article className="ai-data-card" key={`data-card-${sid}-${model}`}>
              <div className="ai-data-card-top">
                <div><strong>{upperSid} · {model === "lightgbm" ? "LIGHTGBM" : "CATBOOST"}</strong><small>{active ? "Selected live candidate" : "Shadow candidate"}</small></div>
                <span className={`ai-learning-pill ${artifact.exists ? "" : "is-error"}`}>{artifact.exists ? "ARTIFACT FOUND" : "ARTIFACT MISSING"}</span>
              </div>
              <div className="ai-data-card-metrics">
                <div><span>Train / validation / calibration / holdout</span><b>{[meta.training_rows, meta.validation_rows, meta.calibration_rows, meta.holdout_rows].map((v) => Number(v || 0).toLocaleString("en-US")).join(" / ")}</b></div>
                <div><span>Source / feature rows</span><b>{`${Number(meta.source_rows || 0).toLocaleString("en-US")} / ${Number(meta.feature_rows || 0).toLocaleString("en-US")}`}</b></div>
                {meta.skipped_gap_targets != null && <div><span>Eligible observed targets after warm-up / skipped for gaps</span><b>{percentOrDash(meta.feature_coverage_pct)} / {meta.skipped_gap_targets.toLocaleString("en-US")}</b></div>}
                {meta.decision && <div><span>Batch decision / fresh validation targets</span><b>{meta.decision} · {meta.promotion_comparison?.fresh_targets ?? "—"}
                  {meta.promotion_comparison?.reason==="insufficient_fresh_targets" && " / 60 · awaiting more data"}</b></div>}
                <div><span>Offline holdout pinball</span><b>{offlineMetric(sid, model)}</b></div>
                {meta.calibration_scope && <div><span>WAN calibration · eligible targets</span>
                  <b>{meta.calibration_scope.replaceAll("_"," ")} · {meta.metrics?.calibration_eligible_n ?? "—"}</b></div>}
                {Object.entries(meta.holdout_by_horizon_steps ?? {}).map(([step, score]) =>
                  <div key={step}><span>Holdout · {Number(step)*2} min · n={score.n} · WAPE / persistence</span>
                    <b>{percentOrDash(score.wape_pct)} / {percentOrDash(score.persistence_wape_pct)} · C80 {percentOrDash(score.coverage_80*100)}</b></div>)}
                <div><span>Validation selection pinball</span><b>{Number.isFinite(Number(meta.selection_mean_pinball_loss)) ? Number(meta.selection_mean_pinball_loss).toFixed(5) : "—"}</b></div>
                <div><span>Live 7-day pinball / WAPE</span><b>{`${liveMetric(sid, model)} / ${livePercent(sid, model, "wape_pct")}`}</b></div>
                <div><span>Training cutoff</span><b>{formatIranTime(meta.training_cutoff_timestamp_ms)}</b></div>
                <div><span>Holdout range</span><b>{`${formatIranTime(meta.holdout_start_timestamp_ms)} – ${formatIranTime(meta.holdout_end_timestamp_ms)}`}</b></div>
                <div><span>Batch model / feature version</span><b>{`${meta.model_version || report?.model_version || "—"} / ${meta.feature_version || report?.series?.find((x) => x.series_id === sid)?.feature_version || "—"}`}</b></div>
                <div><span>Artifact size / modified</span><b>{`${formatBytes(artifact.size_bytes)} / ${formatIranTime(artifact.modified_at_ms)}`}</b></div>
                <div><span>River persisted / acknowledged updates</span><b>{`${Number(river.updates_persisted ?? riverCount(sid, model)).toLocaleString("en-US")} / ${Number(river.sqlite_acknowledged_updates ?? riverCount(sid, model)).toLocaleString("en-US")}`}</b></div>
                <div><span>River last learned target</span><b>{formatIranTime(river.last_update_target_timestamp_ms ?? candidateState(sid, model).river_last_update_timestamp_ms)}</b></div>
                <div><span>River state file</span><b>{(river.file_exists ?? riverArtifact.exists) ? `${formatBytes(river.file_size_bytes ?? riverArtifact.size_bytes)} · ${formatIranTime(river.file_modified_at_ms ?? riverArtifact.modified_at_ms)}` : "Not created yet"}</b></div>
                <div><span>Series drift monitor</span><b>{adaptation.updated_at_ms ? adaptation.drift_detected ? `DRIFT · ${Number(adaptation.drift_streak || 0)} streak` : `Stable · ${Number(adaptation.drift_streak || 0)} streak` : "Not measured yet"}</b></div>
              </div>
              <small className="ai-data-card-path">{String(meta.model_file || artifact.relative_path || "Model artifact path unavailable")}</small>
            </article>;
          }))}
        </div>
        <small className="ai-learning-note" dir="rtl">پس از راه‌اندازی مجدد، سیستم برای بازیابی مشاهدات جاافتاده تلاش می‌کند. River می‌تواند از نمونه‌های معتبر بازیابی‌شده یاد بگیرد. این یادگیری پیش‌بینی زنده یا رخداد ثبت‌شده برای زمان توقف ایجاد نمی‌کند.</small>
      </section>
      {(actionError || actionMessage || progress.error) && <div className={`ai-action-feedback ${actionError || progress.status === "failed" ? "is-error" : "is-ok"}`} role="status">{actionError || progress.error || actionMessage}</div>}
      {training.log_tail && <details className="ai-log-details"><summary>Training process log · latest output</summary><pre>{training.log_tail}</pre></details>}
      <div className="ai-model-table-wrap">
        <table className="ai-model-table">
          <thead><tr><th>Signal</th><th>Model</th><th>Offline Pinball</th><th>Live 7D Pinball</th><th>WAPE</th><th>Within ±5%</th><th>Within ±10%</th><th>River updates</th><th>Active</th></tr></thead>
          <tbody>{signalIds.flatMap((sid) => Object.keys(liveSignals[sid]?.models ?? {}).map((model) => (
            <tr key={`${sid}-${model}`}><td>{signalName(sid)}</td><td>{model === "lightgbm" ? "LightGBM" : "CatBoost"}</td><td>{offlineMetric(sid, model)}</td><td>{liveMetric(sid, model)}</td><td>{livePercent(sid, model, "wape_pct")}</td><td>{livePercent(sid, model, "success_rate_5pct")}</td><td>{livePercent(sid, model, "success_rate_10pct")}</td><td>{riverCount(sid, model)}</td><td>{workerSeries[sid]?.active_model === model ? <span className="ai-active-tag">ACTIVE</span> : "—"}</td></tr>
          )))}</tbody>
        </table>
      </div>
      <div className="ai-center-footnote"><span><CheckCircle2 size={13} /> Collector V4 is read-only</span><span><XCircle size={13} /> Formula V3 remains unchanged</span><span>Future horizon: 10 points · 20 minutes</span><span>Source check: every 10 seconds · recalculates only when new data arrives</span></div>
    </section>
  );
}

export function SourceDashboardPage({ dashboardType, wanSeries, wanSeriesId }: { dashboardType: "dcn" | "mci-wan" | "keyhan-users" | "shad-rubika" | "network-wan"; wanSeries?:string; wanSeriesId?:string }) {
  const wan = dashboardType === "network-wan";
  const monitored = wan || dashboardType === "shad-rubika";
  const source = wan ? "network-wan" : "shad-rubika";
  const [data, setData] = useState<DcnPayload | null>(null);
  const dataRef = useRef<DcnPayload | null>(null);
  const [limit, setLimit] = useState("180");
  const [rangeHours, setRangeHours] = useState("24");
  const [eventTime,setEventTime]=useState(false);
  const [rangeEndMs, setRangeEndMs] = useState<number | null>(null);
  const [historyOverview, setHistoryOverview] = useState<HistoryOverview | null>(null);
  const [historyOverviewError, setHistoryOverviewError] = useState("");
  const [search, setSearch] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [lastUpdatedAt, setLastUpdatedAt] = useState<number | null>(null);
  const [aiStatus, setAiStatus] = useState<AIStatus | null>(null);
  const [aiStatusError, setAiStatusError] = useState("");
  const graphNames = useMemo(() => {
    const names: Record<string, string> = {};
    for (const [sid, name] of Object.entries(aiStatus?.graph_names || {})) {
      if (name) names[sid] = String(name);
    }
    for (const panel of data?.panels || []) {
      for (const item of panel.series || []) {
        const sid = item.series_id ? String(item.series_id) : "";
        if (sid && item.graph_name) names[sid] = String(item.graph_name);
      }
    }
    for (const [sid, name] of Object.entries(data?.graph_names || {})) {
      if (name) names[sid] = String(name);
    }
    return names;
  }, [aiStatus, data]);
  const seriesMeta = useMemo(() => {
    const meta: Record<string, SeriesMeta> = {};
    for (const panel of data?.panels || []) {
      for (const item of panel.series || []) {
        const sid = item.series_id ? String(item.series_id) : "";
        if (sid) meta[sid] = { graph_name: item.graph_name, semantic: item.semantic, unit: item.unit };
      }
    }
    return meta;
  }, [data]);
  const signalIds = useMemo(() => {
    // Must stay referentially stable across data refreshes: refresh() and the
    // load effect depend on this list, and a new array per data response would
    // create an immediate fetch loop.
    if (!wan) return shadSignals;
    if (wanSeriesId) return [wanSeriesId];
    return wanSeries ? [wanSeries] : [];
  }, [wan, wanSeriesId, wanSeries]);
  const monitoredGraphNames = useMemo(
    () => [...new Set(signalIds.map((sid) => graphNames[sid] || sid).filter(Boolean))],
    [signalIds, graphNames],
  );
  const requestSequence = useRef(0);
  const refreshInFlight = useRef(false);
  const refreshPending = useRef(false);
  const refreshPendingIncludeShadow = useRef(false);
  const refreshCallback = useRef<((options?: { includeShadow?: boolean }) => Promise<void>) | null>(null);
  const formulaV3ItemsRef = useRef<Record<string, FormulaItem>>({});
  const aiItemsRef = useRef<Record<string, AIItem>>({});
  const componentMounted = useRef(true);

  const latestAvailableEndMs =
    positiveTimestamp(data?.time_window?.latest_data_timestamp_ms) ??
    positiveTimestamp(historyOverview?.latest_data_timestamp_ms) ??
    positiveTimestamp(historyOverview?.window_end_ms) ??
    Date.now();
  const effectiveRangeEndMs = rangeEndMs ??
    positiveTimestamp(data?.time_window?.to_ms) ??
    latestAvailableEndMs;

  const requestShadWindowHours = useCallback((hours: number) => {
    if (!Number.isFinite(hours)) return;
    const boundedHours = Math.max(0.25, Math.min(168, hours));
    setRangeHours(String(boundedHours));
  }, []);

  const navigateShadWindow = useCallback((direction: -1 | 1) => {
    const durationMs = Number(rangeHours) * 60 * 60 * 1000;
    if (!Number.isFinite(durationMs) || durationMs <= 0) return;
    const currentEnd = rangeEndMs ?? effectiveRangeEndMs;
    const currentStart = currentEnd - durationMs;
    let nextEnd: number;

    if (direction < 0) {
      const overviewPreviousTimestamp = (historyOverview?.series || [])
        .flatMap((item) => item.points || [])
        .reduce<number | null>((best, point) => {
          const timestamp = Number(point.timestamp_ms);
          return Number.isSafeInteger(timestamp) && timestamp > 0 && timestamp < currentStart &&
            (best === null || timestamp > best) ? timestamp : best;
        }, null);
      const previousDataTimestamp =
        positiveTimestamp(data?.time_window?.previous_data_timestamp_ms) ?? overviewPreviousTimestamp;
      const previousWindowStart = currentStart - durationMs;
      // If the immediately preceding full window contains any eligible data,
      // end exactly at currentStart. Do not anchor to its last 2-minute sample:
      // doing so would make two nominal 6-hour windows overlap almost entirely.
      // If the whole adjacent window is empty, jump to the last real sample
      // before it so the selected window lands on retained history.
      nextEnd = previousDataTimestamp !== null && previousDataTimestamp >= previousWindowStart
        ? currentStart
        : previousDataTimestamp ?? currentStart;
      if (historyOverview) {
        nextEnd = Math.max(nextEnd, historyOverview.window_start_ms + durationMs);
      }
      setRangeEndMs(nextEnd);
      return;
    }

    nextEnd = currentEnd + durationMs;
    if (nextEnd >= latestAvailableEndMs - 30_000) {
      setRangeEndMs(null);
    } else {
      setRangeEndMs(nextEnd);
    }
  }, [rangeHours, rangeEndMs, effectiveRangeEndMs, latestAvailableEndMs, historyOverview, data]);

  const chartRangeKey = monitored
    ? `${rangeHours}:${rangeEndMs ?? "latest"}`
    : "live";

  useEffect(() => {
    dataRef.current = data;
  }, [data]);

  useEffect(() => {
    componentMounted.current = true;
    return () => {
      componentMounted.current = false;
      refreshPending.current = false;
      refreshPendingIncludeShadow.current = false;
    };
  }, []);

  useEffect(() => {
    if (!monitored) {
      setHistoryOverview(null);
      setHistoryOverviewError("");
      return;
    }
    let active = true;
    fetchSourceDashboardOverview(90, source, wanSeries).then((payload) => {
      if (!active) return;
      if (payload?.status === "ok" && Array.isArray(payload.series)) {
        setHistoryOverview(payload as HistoryOverview);
        setHistoryOverviewError("");
      } else {
        setHistoryOverviewError(String(payload?.error || "The 90-day history overview is unavailable."));
      }
    }).catch((reason) => {
      if (active) setHistoryOverviewError(errorMessage(reason));
    });
    return () => { active = false; };
  }, [monitored,source,wanSeries]);
  const refresh = useCallback(async (options: { includeShadow?: boolean } = {}) => {
    const includeShadow = options.includeShadow !== false;
    // Coalesce overlapping refreshes. If an explicit refresh is queued behind
    // a background poll, preserve the request to update the Formula V3 snapshot.
    const requestId = ++requestSequence.current;
    if (refreshInFlight.current) {
      refreshPending.current = true;
      refreshPendingIncludeShadow.current = refreshPendingIncludeShadow.current || includeShadow;
      return;
    }
    refreshInFlight.current = true;
    setLoading(true);
    try {
      const rangeDurationMs = Number(rangeHours) * 60 * 60 * 1000;
      const rangeToMs = rangeEndMs ?? Date.now();
      const rangeFromMs = rangeToMs - rangeDurationMs;
      const result = await fetchSourceDashboard(
        source,
        Number(limit),
        rangeEndMs !== null ? rangeFromMs : undefined,
        rangeEndMs !== null ? rangeToMs : undefined,
        { seriesId:wanSeries, followLatest:rangeEndMs === null, windowHours:Number(rangeHours) },
      );
      if (requestId !== requestSequence.current) return;
      if (result.status !== "ok") throw new Error(result.error || "Source dashboard data is unavailable.");

      const seriesTimestamps: Record<string, number[]> = {};
      for (const panel of (result.panels || []) as DcnPanel[]) {
        for (const series of panel.series || []) {
          const sid = String(series.series_id || "").trim();
          if (!sid || !series.points?.length || seriesTimestamps[sid]) continue;
          seriesTimestamps[sid] = [...new Set(series.points
            .filter(point=>point.model_interval_closed !== false)
            .map((point) => series.max_sample_gap_seconds ? actualChartTimestamp(point) : Number(point.timestamp_ms))
            .filter((timestamp) => Number.isSafeInteger(timestamp) && timestamp > 0))]
            .sort((a, b) => a - b);
        }
      }

      const baselineItems: Record<string, {points?: BaselinePoint[]; status: string; baseline_id?: string; reason?: string}> = {};
      let aiItems: Record<string, AIItem> = includeShadow ? {} : aiItemsRef.current;
      if (includeShadow) aiItemsRef.current = {};
      // A full Formula V3 refresh must never carry points from a previous
      // window when the new source window has no eligible samples (or the
      // source read failed before timestamps could be collected). Background
      // polls that intentionally skip Formula V3 may retain the last snapshot,
      // Formula V3 points are aligned to the requested raw timestamps; AI model
      // curves additionally include settled history and the rolling future horizon.
      let formulaV3Items: Record<string, FormulaItem> = includeShadow ? {} : formulaV3ItemsRef.current;
      if (includeShadow) formulaV3ItemsRef.current = {};
      if (Object.keys(seriesTimestamps).length) {
        if (includeShadow) {
          const shadowEntries = Object.entries(seriesTimestamps)
            .filter(([id]) => signalIds.includes(id) || isMonitoredSeries(id));
          if (shadowEntries.length) {
            try {
              const shadowResult = await fetchFormulaV3ShadowCurves(Object.fromEntries(shadowEntries));
              formulaV3Items = shadowResult?.items || {};
            } catch (reason) {
              formulaV3Items = Object.fromEntries(shadowEntries.map(([seriesId]) => [
                seriesId,
                { status: "shadow_unavailable", reason: errorMessage(reason), points: [] },
              ]));
            }
            formulaV3ItemsRef.current = formulaV3Items;
            try {
              const aiResult = await fetchAiForecastCurves(Object.fromEntries(shadowEntries), rangeEndMs === null,eventTime);
              aiItems = aiResult?.items || {};
            } catch (reason) {
              aiItems = Object.fromEntries(shadowEntries.map(([seriesId]) => [
                seriesId,
                { status: "ai_unavailable", reason: errorMessage(reason), points: [] },
              ]));
            }
            if (requestId !== requestSequence.current) return;
            aiItemsRef.current = aiItems;
          }
        }
      }
      if (requestId !== requestSequence.current) return;
      const panelsWithBaselines = (result.panels || []).map((panel: DcnPanel) => ({
        ...panel,
        series: (panel.series || []).map((series) => {
          const baseline = series.series_id ? baselineItems[series.series_id] : null;
          const formulaV3 = series.series_id ? formulaV3Items[series.series_id] : null;
          const ai = series.series_id ? aiItems[series.series_id] : null;
          const currentTimestamps = new Set(seriesTimestamps[series.series_id ?? ""] ?? []);
          const sid2 = series.series_id || "";
          const isFormulaV3Series = isMonitoredSeries(sid2);
          const formulaV3Points = includeShadow
            ? formulaV3?.points || []
            : (formulaV3?.points || []).filter((point) => currentTimestamps.has(Number(point.timestamp_ms)));
          const hasPreviousShadowPoints = Array.isArray(formulaV3?.points) && formulaV3.points.length > 0;
          const shadowWindowIncomplete = !includeShadow && isFormulaV3Series &&
            hasPreviousShadowPoints && formulaV3Points.length < currentTimestamps.size;
          return {
            ...series,
            baseline_points: baseline?.points || [],
            baseline_status: baseline?.status || "unavailable",
            baseline_id: baseline?.baseline_id || null,
            baseline_reason: baseline?.reason || (baseline ? null : "active Baseline data could not be loaded"),
            formula_v3_points: formulaV3Points,
            ai_model_points: ai?.models || {},
            ai_future_horizon_points: Number(ai?.future_horizon_points || 0),
            ai_future_points_by_model: ai?.future_points_by_model || {},
            ai_source_latest_timestamp_ms: ai?.source_latest_timestamp_ms ?? null,
            ai_source_latest_slot_timestamp_ms: ai?.source_latest_slot_timestamp_ms ?? null,
            ai_generated_at_ms: ai?.generated_at_ms ?? null,
            ai_worker_latest_timestamp_ms: ai?.worker_latest_timestamp_ms ?? null,
            ai_worker_lag_ms: ai?.worker_lag_ms ?? null,
            ai_worker_lag_slots: ai?.worker_lag_slots ?? null,
            ai_worker_status_timestamp_ms: ai?.worker_status_timestamp_ms ?? null,
            ai_live_preview_used: ai?.live_preview_used === true,
            ai_live_preview_reason: ai?.live_preview_reason ?? null,
            ai_live_preview_generated_at_ms: ai?.live_preview_generated_at_ms ?? null,
            ai_walkforward_metrics: ai?.walkforward_metrics || {},
            ai_walkforward_summary: ai?.walkforward_summary || {},
            ai_forecast_status: ai?.status || "ai_not_ready",
            ai_status: ai?.status || "ai_not_ready",
            formula_v3_historical_points: formulaV3?.historical_artifact_points || [],
            formula_v3_historical_source: formulaV3?.historical_artifact_source || null,
            formula_v3_historical_run_id: formulaV3?.historical_artifact_id || null,
            formula_v3_historical_build_metrics: formulaV3?.historical_build_metrics || null,
            formula_v3_frozen_points: formulaV3?.frozen_reference_points || [],
            formula_v3_frozen_meta: formulaV3?.frozen_reference_meta || null,
            formula_v3_status: shadowWindowIncomplete
              ? (formulaV3Points.length ? "shadow_partial_ready" : "shadow_warmup")
              : formulaV3?.status || "shadow_unavailable",
            formula_v3_source: formulaV3?.source || null,
            formula_v3_reason: shadowWindowIncomplete
              ? "Background polling kept the last completed Formula V3 snapshot. Click Refresh to calculate predictions for the newest raw samples."
              : formulaV3?.reason || null,
            formula_v3_run_id: formulaV3?.baseline_id || formulaV3?.historical_artifact_id || null,
            formula_v3_meta: formulaV3?.formula_v3 || null,
            formula_v3_live_meta: formulaV3?.live_formula_v3 || formulaV3?.formula_v3 || null,
            formula_v3_build_metrics: formulaV3?.build_metrics || null,
          };
        }),
      }));
      setData({ ...result, panels: panelsWithBaselines } as DcnPayload);
      const responseLatestTimestamp = Number(result.time_window?.latest_data_timestamp_ms);
      if (Number.isSafeInteger(responseLatestTimestamp) && responseLatestTimestamp > 0) {
        setHistoryOverview((previous) => previous
          ? { ...previous, latest_data_timestamp_ms: responseLatestTimestamp }
          : previous);
      }
      setLastUpdatedAt(Date.now());
      setError("");
    } catch (reason) {
      if (requestId === requestSequence.current) setError(errorMessage(reason));
    } finally {
      refreshInFlight.current = false;
      if (requestId === requestSequence.current) setLoading(false);
      if (refreshPending.current) {
        const pendingIncludeShadow = refreshPendingIncludeShadow.current;
        refreshPending.current = false;
        refreshPendingIncludeShadow.current = false;
        if (componentMounted.current && refreshCallback.current) {
          void refreshCallback.current({ includeShadow: pendingIncludeShadow });
        }
      }
    }
  }, [source, signalIds, wanSeries, limit, rangeHours, rangeEndMs,eventTime]);

  useEffect(() => {
    refreshCallback.current = refresh;
  }, [refresh]);

  const hasTransientV4ReadIssue = useMemo(() => {
    if (!monitored) return false;
    return (data?.panels || []).some((panel) => (panel.series || []).some((series) =>
      isMonitoredSeries(series.series_id) &&
      series.status === "source_unavailable" &&
      /PermissionError|access is denied|sharing violation|unable to open database file/i.test(String(series.reason || ""))
    ));
  }, [monitored, data?.panels]);

  useEffect(() => {
    if (!hasTransientV4ReadIssue) return;
    // Startup-time Windows/SQLite sharing contention should not leave the
    // operator staring at an empty Sessions panel until the normal 2-minute poll.
    const timer = window.setTimeout(() => {
      void refresh({ includeShadow: true });
    }, 8_000);
    return () => window.clearTimeout(timer);
  }, [hasTransientV4ReadIssue, lastUpdatedAt, refresh]);

  useEffect(() => {
    if (!monitored) return;
    const controller = new AbortController();
    let busy = false;
    const loadAiStatus = async () => {
      if (busy || document.hidden) return;
      busy = true;
      try {
        const result = await fetchAiStatus(controller.signal);
        if (!controller.signal.aborted) {
          setAiStatus(result);
          setAiStatusError("");
        }
      } catch (reason) {
        if (!controller.signal.aborted) setAiStatusError(errorMessage(reason));
      } finally { busy = false; }
    };
    void loadAiStatus();
    const aiStatusInterval = window.setInterval(() => {
      if (document.visibilityState === "visible") loadAiStatus();
    }, 15_000);
    return () => { controller.abort(); window.clearInterval(aiStatusInterval); };
  }, [monitored]);

  useEffect(() => {
    if (!monitored) return;
    let active = true;
    const controller = new AbortController();
    let inFlight = false;
    const refreshOnlyAiCurves = async () => {
      const current = dataRef.current;
      if (!current || inFlight || refreshInFlight.current || document.hidden) return;
      const sequence = requestSequence.current;
      const seriesTimestamps: Record<string, number[]> = {};
      for (const panel of current.panels || []) {
        for (const series of panel.series || []) {
          const sid = String(series.series_id || "").trim();
          if (!sid || seriesTimestamps[sid]) continue;
          seriesTimestamps[sid] = Array.from(new Set<number>((series.points || [])
            .filter(point=>point.model_interval_closed !== false)
            .map((point) => series.max_sample_gap_seconds ? actualChartTimestamp(point) : Number(point.timestamp_ms))
            .filter((timestamp) => Number.isSafeInteger(timestamp) && timestamp > 0)))
            .sort((a: number, b: number) => a - b);
        }
      }
      if (!Object.keys(seriesTimestamps).length) return;
      inFlight = true;
      try {
        const result = await fetchAiForecastCurves(seriesTimestamps, rangeEndMs === null,eventTime,controller.signal);
        if (!active || sequence !== requestSequence.current) return;
        const items = result?.items || {};
        for (const [key, incoming] of Object.entries(items)) {
          const old = aiItemsRef.current[key];
          if (Number(old?.generated_at_ms ?? 0) <= Number(incoming.generated_at_ms ?? 0))
            aiItemsRef.current[key] = incoming;
        }
        setData((previous) => {
          if (!previous) return previous;
          return {
            ...previous,
            panels: previous.panels.map((panel) => ({
              ...panel,
              series: panel.series.map((series) => {
                const sid = String(series.series_id || "");
                const item = items[sid];
                if (!item) return series;
                const incomingSource = Number(item.source_latest_slot_timestamp_ms ?? item.source_latest_timestamp_ms ?? 0);
                const currentSource = Number(series.ai_source_latest_slot_timestamp_ms ?? series.ai_source_latest_timestamp_ms ?? 0);
                const incomingGenerated = Number(item.generated_at_ms || 0);
                const currentGenerated = Number(series.ai_generated_at_ms || 0);
                // An older overlapping request must never roll a fresh model curve backwards.
                if (incomingSource > 0 && currentSource > 0 &&
                    (incomingSource < currentSource ||
                     (incomingSource === currentSource && incomingGenerated > 0 &&
                      currentGenerated > 0 && incomingGenerated < currentGenerated))) return series;
                return {
                  ...series,
                  ai_model_points: item.models || {},
                  ai_future_horizon_points: Number(item.future_horizon_points || 0),
                  ai_future_points_by_model: item.future_points_by_model || {},
                  ai_source_latest_timestamp_ms: item.source_latest_timestamp_ms ?? null,
                  ai_source_latest_slot_timestamp_ms: item.source_latest_slot_timestamp_ms ?? null,
                  ai_generated_at_ms: item.generated_at_ms ?? null,
                  ai_worker_latest_timestamp_ms: item.worker_latest_timestamp_ms ?? null,
                  ai_worker_lag_ms: item.worker_lag_ms ?? null,
                  ai_worker_lag_slots: item.worker_lag_slots ?? null,
                  ai_worker_status_timestamp_ms: item.worker_status_timestamp_ms ?? null,
                  ai_live_preview_used: item.live_preview_used === true,
                  ai_live_preview_reason: item.live_preview_reason ?? null,
                  ai_live_preview_generated_at_ms: item.live_preview_generated_at_ms ?? null,
                  ai_walkforward_metrics: item.walkforward_metrics || {},
                  ai_walkforward_summary: item.walkforward_summary || {},
                  ai_forecast_status: item.status || "waiting_for_model_worker",
                };
              }),
            })),
          };
        });
      } catch {
        // Keep the last valid model overlay; the normal dashboard refresh reports API failures.
      } finally {
        inFlight = false;
      }
    };
    // Initial and historical loads already include the curves.
    let aiCurvesInterval: number | undefined;
    if (rangeEndMs === null) {
      aiCurvesInterval = window.setInterval(() => {
        if (document.visibilityState === "visible") refreshOnlyAiCurves();
      }, 20_000);
    }
    return () => { active = false; controller.abort(); window.clearInterval(aiCurvesInterval); };
  }, [monitored, rangeEndMs, rangeHours,eventTime]);

  useEffect(() => {
    void refresh({ includeShadow: true });
    // Poll the visible signals every 30 seconds. Collector writes
    // on a two-minute grid, so this detects new slots and in-place corrections
    // promptly without waiting for a full additional collection interval. The
    // Formula V3 raw-revision preflight serves cached results when unchanged.
    let dashInterval: number | undefined;
    if (!(monitored && rangeEndMs !== null)) {
      dashInterval = window.setInterval(() => {
        if (!document.hidden && !refreshInFlight.current) refresh({ includeShadow: monitored });
      }, 30_000);
    }
    return () => { requestSequence.current += 1; if (dashInterval) window.clearInterval(dashInterval); };
  }, [refresh, monitored, rangeEndMs]);

  const filteredPanels = useMemo(() => (data?.panels || []).filter((panel) =>
    !search.trim() || panel.title.toLowerCase().includes(search.trim().toLowerCase()) ||
    panel.series.some((item) => [item.graph_name, item.display_name, item.label, item.series_id, item.itemid].some((value) => String(value || "").toLowerCase().includes(search.trim().toLowerCase())))
  ), [data?.panels, search]);

  const readySignals = data?.ready_series_count || 0;
  const totalSignals = data?.unique_series_count || 0;
  const shadSlotAlignment = useMemo(() => {
    const allSeries = (data?.panels || []).flatMap((panel) => panel.series || []);
    const seriesList = allSeries.filter((item) => item.points?.length);
    if (seriesList.length < 2) return null;
    const first = seriesList[0];
    const second = seriesList[1];
    const slots = (item: DcnSeries) => new Set((item.points || [])
      .map(actualChartTimestamp)
      .filter((timestamp) => Number.isSafeInteger(timestamp) && timestamp > 0));
    const firstSlots = slots(first);
    const secondSlots = slots(second);
    let common = 0;
    for (const slot of firstSlots) if (secondSlots.has(slot)) common += 1;
    const firstLabel = graphNameOf(first);
    const secondLabel = graphNameOf(second);
    const result: Record<string, number> = { common };
    if (!firstLabel || !secondLabel || firstLabel === secondLabel) return result;
    result[firstLabel] = firstSlots.size;
    result[secondLabel] = secondSlots.size;
    result[`${firstLabel}Only`] = firstSlots.size - common;
    result[`${secondLabel}Only`] = secondSlots.size - common;
    return result;
  }, [data?.panels]);
  const shadWindowCoverage = useMemo(() => {
    const allSeries = (data?.panels || []).flatMap((panel) => panel.series || []);
    const summarize = (seriesId: string) => {
      const item = allSeries.find((candidate) => candidate.series_id === seriesId);
      if (!item) return null;
      const audit = item.source_audit || {};
      const formulaMeta = item.formula_v3_live_meta || item.formula_v3_meta || {};
      const diagnostics = formulaMeta.diagnostics || {};
      const numeric = (value: unknown) =>
        value === null || value === undefined || value === "" || !Number.isFinite(Number(value))
          ? null
          : Number(value);
      return {
        rawPoints: (item.points || []).length,
        maxGap: item.max_sample_gap_seconds,
        nativeGaps: numeric(audit.native_gap_count),
        expectedSlots: numeric(audit.requested_window_expected_two_minute_slots),
        observedSlots: numeric(audit.requested_window_observed_two_minute_slots),
        missingSlots: numeric(audit.requested_window_missing_two_minute_slots),
        readyPoints: numeric(diagnostics.ready_points),
        requestedPoints: numeric(diagnostics.requested_points),
        firstTimestamp: item.points?.length ? item.points[0].timestamp_ms : null,
        lastTimestamp: item.points?.length ? item.points[item.points.length - 1].timestamp_ms : null,
      };
    };
    const seen = new Set<string>();
    return Object.fromEntries(allSeries.flatMap(item => {
      const sid = item.series_id || "";
      const graphName = graphNameOf(item) || sid;
      if (!graphName || seen.has(graphName)) return [];
      seen.add(graphName);
      return [[graphName, summarize(sid)]];
    }));
  }, [data?.panels]);

  return (
    <div className={"dcn-dashboard" + (monitored ? " dcn-dashboard-shad-rubika" : "")}>
      <div className="phase-d-panel">
        <div className="dcn-panel-heading">
          <div>
            <div className="eyebrow">{wan ? "NETWORK ANALYTICS" : dashboardType === "mci-wan" ? "MCI WAN · SOURCE DASHBOARD REPLICA" : dashboardType === "dcn" ? "MCI DATA CENTER · SOURCE DASHBOARD REPLICA" : dashboardType === "keyhan-users" ? "KEYHAN USERS · SOURCE DASHBOARD REPLICA" : "SHAD + RUBIKA · NETWORK ANALYTICS"}</div>
            <h2 style={{ margin: "5px 0 4px" }}>{data?.dashboard_title || (wan ? wanSeries : dashboardType === "mci-wan" ? "MCI-WAN Dashboard" : dashboardType === "dcn" ? "DCN Dashboard" : dashboardType === "keyhan-users" ? "Keyhan Users Dashboard" : "Shad + Rubika Dashboard")}</h2>
            {!monitored && <p className="dcn-source-note">Panel layout and signal definitions are read from {dashboardType === "mci-wan" ? "Other-Data/grafana-mci-wan.json" : dashboardType === "dcn" ? "Other-Data/grafana-mci-dcn.json" : "Other-Data/grafana-keyhan-users.json"}. Telemetry is read from the configured collector source.</p>}
          </div>
          <Waves size={25} color="var(--blue)" />
        </div>
        <div className="dcn-toolbar">
          <div style={{ display: "flex", gap: 8, alignItems: "center", flex: 1, minWidth: 180 }}>
            <Search size={16} color="var(--muted)" />
            <input aria-label="Filter dashboard panels and signals" placeholder="Filter by panel, signal, or series ID…" value={search} onChange={(event) => setSearch(event.target.value)} />
            {search && <button type="button" onClick={()=>setSearch("")} aria-label="پاک کردن جست‌وجو">×</button>}
          </div>
          {monitored ? (
            <div className="shad-history-toolbar" role="group" aria-label="Historical chart navigation">
              <Clock3 size={15} />
              <select aria-label="Historical time window" value={rangeHours} onChange={(event) => setRangeHours(event.target.value)}>
                <option value="0.25">Last 15 minutes</option>
                <option value="1">Last 1 hour</option>
                <option value="6">Last 6 hours</option>
                <option value="12">Last 12 hours</option>
                <option value="24">Last 24 hours</option>
                <option value="48">Last 2 days</option>
                <option value="72">Last 3 days</option>
                <option value="168">Last 7 days</option>
              </select>
              <button type="button" onClick={() => navigateShadWindow(-1)} title="Move to the previous time window" aria-label="Previous time window"><ChevronLeft size={16} /> Earlier</button>
              <button type="button" onClick={() => navigateShadWindow(1)} disabled={rangeEndMs === null} title="Move to the next time window" aria-label="Next time window">Later <ChevronRight size={16} /></button>
              <button type="button" onClick={() => setRangeEndMs(null)} disabled={rangeEndMs === null} title="Return to the latest data">Latest</button>
            </div>
          ) : (
            <select aria-label="Points per signal" value={limit} onChange={(event) => setLimit(event.target.value)}>
              <option value="60">Last 60 points</option>
              <option value="180">Last 180 points</option>
              <option value="360">Last 360 points</option>
              <option value="720">Last 720 points</option>
            </select>
          )}
          <button type="button" onClick={() => void refresh({ includeShadow: true })} disabled={loading}><RefreshCw size={14} /> {loading ? "Refreshing…" : "Refresh"}</button>
        </div>
        {monitored && <section className="shad-overview" dir="rtl" aria-label="خلاصهٔ بازه">
          <div className="shad-period"><strong>{error ? "آخرین دریافت موفق" : loading ? "در حال دریافت…" : rangeEndMs===null ? "آخرین بازه" : "تاریخچه"}</strong>
            <bdi dir="ltr">{data ? `${timeLabel(positiveTimestamp(data.time_window?.from_ms) ?? effectiveRangeEndMs - Number(rangeHours)*3600000)} — ${timeLabel(positiveTimestamp(data.time_window?.to_ms) ?? effectiveRangeEndMs)}` : "—"}</bdi>
            <span>ساعت تهران · Collector V4</span>
          </div>
          {Object.entries(shadWindowCoverage ?? {}).map(([key, info]) => {
            if (!info) return null;
            return <div key={key} className="shad-coverage">
              <strong dir="ltr">{key}</strong>
              {info.maxGap ? <span>{info.rawPoints} نمونه با زمان اصلی · {info.nativeGaps??"—"} فاصلهٔ بیش از {info.maxGap} ثانیه</span>
                : <span>مشاهده <bdi dir="ltr">{info.observedSlots??"—"} / {info.expectedSlots??"—"}</bdi></span>}
              <span>آمادهٔ Formula V3 <bdi dir="ltr">{info.readyPoints??"—"} / {info.requestedPoints??"—"}</bdi></span>
              {!info.maxGap && !!info.missingSlots && <em>{info.missingSlots} نمونهٔ غایب</em>}
            </div>;
          })}
          {!wan && <div className="shad-coverage">
            <strong>هم‌زمانی نمودارها</strong>
            <span>بازه‌های دو دقیقه‌ای مشترک <bdi>{shadSlotAlignment?.common??"—"}</bdi></span>
            {Object.entries(shadSlotAlignment ?? {}).map(([key, value]) => key.endsWith("Only") && <span key={key}>{key.replace("Only", " فقط ")} {value}</span>)}
          </div>}
          <nav className="shad-jumps" aria-label="دسترسی سریع">
            {[
              ["source-plots","نمودارهای منبع"], ["signal-analysis","تحلیل و اعتبارسنجی"],
              ...signalIds.map(id=>[`analysis-${graphNames[id] || id}`, graphNames[id] || id]),
              ["model-center","مرکز مدل‌ها"],
            ].map(([id,title])=><button type="button" key={id}
              disabled={id==="source-plots" ? !filteredPanels.length : id.startsWith("analysis-") &&
                !filteredPanels.some(panel=>panel.series.some(item=>seriesAnchorId(item)===id &&
                  [panel.title,item.graph_name,item.display_name,item.label,item.series_id,item.itemid].some(v=>String(v??"").toLowerCase().includes(search.trim().toLowerCase()))))}
              onClick={()=>document.getElementById(id)?.scrollIntoView({block:"start"})}>{title}</button>)}
          </nav>
        </section>}
        {error && <p role="alert" aria-live="polite" style={{ color: "var(--red)", fontSize: 12 }}>
          <AlertCircle size={14} /> {data ? "Refresh failed. Showing the last successful snapshot. " : ""}{error}
        </p>}
        <p className="dcn-source-note" aria-live="polite">
          {lastUpdatedAt ? "Last successful refresh · " + timeLabel(lastUpdatedAt) + " IRAN" : loading ? "Loading the first source snapshot…" : "No successful source snapshot yet"}
          {loading && data ? " · Refreshing in background" : ""}
          {hasTransientV4ReadIssue ? " · Temporary Collector V4 file-access contention · retrying automatically" : ""}
        </p>
        {monitored && signalIds.map(sid => {
          const state = (aiStatus?.dual_worker ?? aiStatus?.worker)?.series?.[sid];
          const live = !error && !aiStatusError && !hasTransientV4ReadIssue &&
            aiStatus?.live_health?.heartbeat_ok && aiStatus.live_health.worker_running && state?.status === "ready";
          const metric = aiStatus?.dual_comparison?.metrics?.find(m=>m.series_id===sid && m.model_key===state?.active_model);
          const coverage = metric?.coverage_80;
          const status = error || aiStatusError || hasTransientV4ReadIssue ? "Refresh issue" :
            live ? "Live" : state?.status === "ready" ? "Heartbeat unavailable" : state?.status || "Waiting";
          return <section key={sid} className="signal-strip" dir="ltr" aria-label={`AI · ${graphNames[sid] || sid}`}>
            <div><small>{wan ? "WAN · AI" : graphNames[sid] || sid}</small>
              <b role="status"><i className={live ? "pulse-on" : ""}/>{status}</b></div>
            <div><small>Active model</small><b>{state?.active_model || "—"}</b></div>
            <div><small>Input guard</small><b>{state?.live_behavior?.guard?.guard_state?.replaceAll("_"," ") || "—"}</b></div>
            <div><small>WAPE · 7D / 2 min</small><b>{metric?.wape_pct == null ? "—" : `${metric.wape_pct.toFixed(2)}%`} <em>n={metric?.n ?? "—"}</em></b></div>
            <div><small>Coverage · target 80%</small><b>{coverage == null ? "—" : `${(coverage*100).toFixed(1)}%`}</b>
              {coverage != null && <div className="signal-meter"><span style={{width:`${coverage*100}%`}}/></div>}</div>
            <div><small>Paired targets · 7D</small><b>{metric?.selection_n ?? "—"} <em>min 200</em></b></div>
          </section>;
        })}
        <div className="dcn-summary">
          <div className="dcn-summary-card"><span>GRAFANA PANELS</span><strong>{data?.panel_count ?? "—"}</strong><small dir="ltr">{wan ? wanSeries : (monitoredGraphNames.join(" · ") || "Configured graphs")} source layout</small></div>
          <div className="dcn-summary-card"><span>UNIQUE SIGNALS</span><strong>{totalSignals || "—"}</strong><small dir="ltr">{wan ? wanSeries : (monitoredGraphNames.join(" · ") || "Configured graphs")}</small></div>
          <div className="dcn-summary-card"><span>WITH STORED DATA</span><strong>{readySignals}/{totalSignals || "—"}</strong><small>Signals with eligible telemetry</small></div>
          {monitored && (() => {
            const workerSeries = aiStatus?.dual_worker?.series || aiStatus?.worker?.series || {};
            const metrics = aiStatus?.dual_comparison?.metrics ?? [];
            return <div className="dcn-summary-card"><span>AI ENGINE · LIGHTGBM + CATBOOST + RIVER</span>
              {aiStatusError && <strong>{aiStatusError}</strong>}
              {signalIds.map(sid=>{
                const state = workerSeries[sid];
                return <div key={sid}>
                  <strong><bdi dir="ltr">{graphNames[sid] || sid}</bdi>: {state?.status ?? "waiting"} · {state?.active_model ?? "—"}</strong>
                  {metrics.filter(m=>m.series_id===sid).map(m=><small key={m.model_key}>
                    {m.model_key} · 7D Pinball {m.mean_pinball_loss == null ? "—" : Number(m.mean_pinball_loss).toFixed(5)} · n={m.n}
                  </small>)}
                </div>;
              })}
            </div>;
          })()}
        </div>
        {monitored && (
          <AIModelCenter signalIds={signalIds} status={aiStatus} graphNames={graphNames} seriesMeta={seriesMeta} eventTime={eventTime} setEventTime={setEventTime} onRefresh={async () => { const result = await fetchAiStatus(); setAiStatus(result); setAiStatusError(""); }} />
        )}
        <p className="dcn-source-note">
          Registry: {data?.registry_series_count ?? "—"} <bdi dir="ltr">{wan ? wanSeries : (monitoredGraphNames.join(" · ") || "configured")}</bdi> signals · visible panels: {filteredPanels.length}/{data?.panel_count ?? "—"} · each source signal is read once from Collector V4 Hot/Cold SQLite.
        </p>
        {monitored && historyOverview && (
          <HistoryNavigator
            overview={historyOverview}
            selectedFromMs={effectiveRangeEndMs - Number(rangeHours) * 60 * 60 * 1000}
            selectedToMs={effectiveRangeEndMs}
            onSelectWindowEnd={(timestamp) => setRangeEndMs(timestamp >= latestAvailableEndMs - 30_000 ? null : timestamp)}
          />
        )}
        {monitored && historyOverviewError && (
          <p className="dcn-source-note" role="status">90-day navigator unavailable · {historyOverviewError}</p>
        )}
      </div>
      {data && data.panels.length > 0 ? (
        <div className="dcn-panel-grid" id="source-plots">
          {filteredPanels.map((panel) => (
            <PanelCard
              key={panel.panel_id + ":" + chartRangeKey}
              panel={panel}
              search={search}
              onNavigateWindow={monitored ? navigateShadWindow : undefined}
              canNavigateLater={rangeEndMs !== null}
              windowFromMs={monitored ? positiveTimestamp(data?.time_window?.from_ms) : null}
              windowToMs={monitored ? positiveTimestamp(data?.time_window?.to_ms) : null}
            />
          ))}
          {filteredPanels.length === 0 && <div className="dcn-empty-chart">No panels or signals match this filter.</div>}
        </div>
      ) : loading ? (
        <div className="dcn-empty-chart" role="status">Loading source dashboard panels and stored telemetry…</div>
      ) : error ? (
        <div className="dcn-empty-chart" role="alert">The source dashboard could not be loaded. Check the API and source dashboard assets, then refresh.</div>
      ) : (
        <div className="dcn-empty-chart">The source dashboard contains no panels to display.</div>
      )}
      <QueryAnalytics
        panels={filteredPanels}
        search={search}
        aiStatus={aiStatus}
        historical={monitored && rangeEndMs !== null}
        chartRangeKey={chartRangeKey}
        requestedWindowHours={monitored ? Number(rangeHours) : undefined}
        onRequestWindowHours={monitored ? requestShadWindowHours : undefined}
        onNavigateWindow={monitored ? navigateShadWindow : undefined}
        onReturnToLive={monitored ? () => setRangeEndMs(null) : undefined}
        windowFromMs={monitored ? positiveTimestamp(data?.time_window?.from_ms) : null}
        windowToMs={monitored ? positiveTimestamp(data?.time_window?.to_ms) : null}
      />
    </div>
  );
}


export function DCNDashboardPage() {
  return <SourceDashboardPage dashboardType="dcn" />;
}

export function MciWanDashboardPage() {
  return <SourceDashboardPage dashboardType="mci-wan" />;
}

export function KeyhanDashboardPage() {
  return <SourceDashboardPage dashboardType="keyhan-users" />;
}
