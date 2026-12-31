import { isMonitoredSeries } from "./monitoredSeries";
import "./compare.css";
import { useReviewLayers, useEpisodeReview, useEpisodeData, referenceLabels, type Sample } from "./EpisodeReview";
import { actualChartTimestamp, axisTime, modelGapDetector, previousSamples } from "./sampling";
import { modelKeys, modelColors, modelNames, selectModels } from "./ModelEvidence";
import { fetchJson } from "./api/client";
import { useEffect, useMemo, useRef, useState, type PointerEvent as ReactPointerEvent } from "react";
import { changeLabel, MomentCard, useChartInspector, type DetailRow } from "./ChartInspector";
import {
  createChart,
  CrosshairMode,
  LineSeries,
  LineStyle,
  PriceScaleMode,
  type AutoscaleInfo,
  type IChartApi,
  type IPrimitivePaneRenderer,
  type IPrimitivePaneView,
  type ISeriesApi,
  type ISeriesPrimitive,
  type Logical,
  type MouseEventParams,
  type SeriesAttachedParameter,
  type SeriesType,
  type Time,
  type UTCTimestamp,
} from "lightweight-charts";
import type { CanvasRenderingTarget2D } from "fancy-canvas";
import "./FormulaV3AnalysisChart.css";

type ActualPoint = { timestamp_ms: number; baseline_slot_timestamp_ms?: number; value: number; model_interval_closed?: boolean };
type ModelPoint = {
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
  abs_z?: number | null;
  base?: number | null;
  level?: number | null;
  sigma?: number | null;
  residual?: number | null;
  expected_log1p?: number | null;
  value_log1p?: number | null;
  m50?: number | null;
  m80?: number | null;
  outer_band_multiplier?: number | null;
  actual?: number | null;
  model_key?: "lightgbm" | "catboost";
  forecast_origin_ms?: number;
  forecast_horizon_steps?: number;
  river_correction_log?: number;
  river_applied?: boolean;
  source_kind?: string;
  walkforward_point?: ModelPoint;
  training_cutoff_timestamp_ms?: number | null;
  retrain_timestamp_ms?: number | null;
  impulse_excluded?: boolean;
  reference_count?: number | null;
  reference_week_count?: number | null;
  level_sample_count?: number | null;
  calibration_sample_count?: number | null;
  benchmark_last_week?: number | null;
  status: string;
};
type SeriesInput = {
  max_sample_gap_seconds?: number | null;
  series_id?: string | null;
  label: string;
  unit?: string;
  semantic?: string;
  points: ActualPoint[];
  formula_v3_points?: ModelPoint[];
  ai_model_points?: Record<string, ModelPoint[]>;
  ai_future_horizon_points?: number;
  ai_future_points_by_model?: Record<string, number>;
  ai_source_latest_timestamp_ms?: number | null;
  ai_source_latest_slot_timestamp_ms?: number | null;
  ai_generated_at_ms?: number | null;
  ai_worker_latest_timestamp_ms?: number | null;
  ai_worker_lag_ms?: number | null;
  ai_worker_lag_slots?: number | null;
  ai_live_preview_used?: boolean;
  ai_live_preview_reason?: string | null;
  ai_live_preview_generated_at_ms?: number | null;
  ai_worker_status_timestamp_ms?: number | null;
  ai_walkforward_metrics?: Partial<Record<"lightgbm" | "catboost", Record<string, number>>>;
  ai_walkforward_summary?: Record<string, number>;
  ai_forecast_status?: string;
  formula_v3_historical_points?: ModelPoint[];
  formula_v3_historical_run_id?: string | null;
  formula_v3_historical_build_metrics?: BuildMeta | null;
  formula_v3_build_metrics?: BuildMeta | null;
  formula_v3_frozen_points?: ModelPoint[];
  formula_v3_frozen_meta?: Record<string, unknown> | null;
  formula_v3_status?: string;
  formula_v3_source?: string | null;
  formula_v3_reason?: string | null;
  formula_v3_run_id?: string | null;
  formula_v3_meta?: Record<string, unknown> | null;
  formula_v3_live_meta?: Record<string, unknown> | null;
};
type BuildMeta = {
  window_start?: string | null;
  window_end?: string | null;
  ready_slots?: number;
  observed_slots?: number;
  ready_coverage_ratio?: number | null;
  total_build_seconds?: number | null;
};
function withWindowWhitespace<T extends { time: UTCTimestamp }>(
  points: T[],
  fromTime: UTCTimestamp | null,
  toTime: UTCTimestamp | null,
  breakGaps=true,
  maxGapSeconds:number | ((a:number,b:number)=>boolean)=120,
): Array<T | { time: UTCTimestamp }> {
  const sorted = [...new Map(points.map(p=>[p.time,p] as const)).values()].sort((a,b)=>a.time-b.time);
  const result: Array<T | { time: UTCTimestamp }> = sorted.map((p,i)=>
    breakGaps && sorted[i+1] && (typeof maxGapSeconds==="number"
      ? sorted[i+1].time-p.time>maxGapSeconds : maxGapSeconds(p.time*1000,sorted[i+1].time*1000)) && "value" in p
      ? {...p, color:"transparent"} : p);
  const present = new Set(points.map((point) => Number(point.time)));
  if (fromTime !== null && !present.has(Number(fromTime))) result.push({ time: fromTime });
  if (toTime !== null && toTime !== fromTime && !present.has(Number(toTime))) result.push({ time: toTime });
  return result.sort((left, right) => Number(left.time) - Number(right.time));
}

export type AIModelMetric = {
  n?: number;
  mae_actual?: number | null;
  rmse_actual?: number | null;
  wape_pct?: number | null;
  bias_pct?: number | null;
  success_rate_5pct?: number | null;
  success_rate_10pct?: number | null;
  coverage_50?: number | null;
  coverage_80?: number | null;
  mean_pinball_loss?: number | null;
  river_updates?: number;
  impulse_excluded?: number;
  last_settled_at_ms?: number | null;
};
type Props = {
  series: SeriesInput;
  aiModelMetrics?: Partial<Record<"lightgbm" | "catboost", AIModelMetric>>;
  aiWalkforwardMetrics?: Partial<Record<"lightgbm" | "catboost", Record<string, number>>>;
  aiWalkforwardSummary?: Record<string, number>;
  mode?: "live" | "frozen";
  requestedWindowHours?: number;
  chartRangeKey?: string;
  onRequestWindowHours?: (hours: number) => void;
  onNavigateWindow?: (direction: -1 | 1) => void;
  onReturnToLive?: () => void;
  windowFromMs?: number | null;
  windowToMs?: number | null;
  historical?: boolean;
};
type BandPoint = {
  time: UTCTimestamp;
  timestamp_ms: number;
  lower50: number | null;
  upper50: number | null;
  lower80: number | null;
  upper80: number | null;
};
type RenderPoint = { x: number; lower50: number; upper50: number; lower80: number; upper80: number };
type SegmentStats = {
  label: string;
  from: number;
  to: number;
  count: number;
  coverage50: number | null;
  coverage80: number | null;
  bias: number | null;
  medianZ: number | null;
};

const numberFormat = new Intl.NumberFormat("en-US", { maximumFractionDigits: 2 });
const compactFormat = new Intl.NumberFormat("en-US", { notation: "compact", maximumFractionDigits: 2 });

function formatNumber(value: number | null | undefined): string {
  return typeof value === "number" && Number.isFinite(value) ? numberFormat.format(value) : "—";
}
function formatMetric(value: number | null | undefined, unit?: string): string {
  if (typeof value !== "number" || !Number.isFinite(value)) return "—";
  const magnitude = Math.abs(value);
  if (unit === "bps") {
    const divisor = magnitude >= 1e12 ? 1e12 : magnitude >= 1e9 ? 1e9 : magnitude >= 1e6 ? 1e6 : magnitude >= 1e3 ? 1e3 : 1;
    const suffix = divisor === 1e12 ? "Tb/s" : divisor === 1e9 ? "Gb/s" : divisor === 1e6 ? "Mb/s" : divisor === 1e3 ? "kb/s" : "b/s";
    return numberFormat.format(value / divisor) + " " + suffix;
  }
  if (unit === "count") {
    const divisor = magnitude >= 1e6 ? 1e6 : magnitude >= 1e3 ? 1e3 : 1;
    const suffix = divisor === 1e6 ? "M sessions" : divisor === 1e3 ? "K sessions" : "sessions";
    return numberFormat.format(value / divisor) + " " + suffix;
  }
  return compactFormat.format(value);
}
function formatPercent(value: number | null): string {
  return value === null || !Number.isFinite(value) ? "—" : value.toFixed(1) + "%";
}
function formatTime(timestamp: number): string {
  if (!Number.isFinite(timestamp)) return "—";
  return new Intl.DateTimeFormat("en-GB", {
    timeZone: "Asia/Tehran",
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
    hourCycle: "h23",
  }).format(new Date(timestamp));
}
const families = [
  { id: "toto", label: "Toto 2.0 · 22M", color: "#e44e96" },
  { id: "chronos", label: "Chronos-3 Mini", color: "#16a34a" }
];
type FoundationData = Record<string, {
  status: string; origin?: number; points: number[][]; publication_error?:string;
  info?: { trained?: number; selected?: string; candidate_loss?: number; previous_loss?: number };
}>;
function toChartTime(timestampMs: number): UTCTimestamp {
  return Math.floor(timestampMs / 1000) as UTCTimestamp;
}
function finite(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

// A new training generation can supply a replay for an already scored target.
// Give that target's original live interval priority across generation changes.
function treeCurve(points:ModelPoint[]|undefined,key:"lightgbm"|"catboost",rows:Sample[],source:string) {
  if (source==="replay") return (points??[]).flatMap(p=>p.source_kind==="walkforward_replay" ? [p] :
    p.walkforward_point ? [p.walkforward_point] : []);
  if (source==="issued") points=points?.filter(p=>p.source_kind==="live_candidate" &&
    (p.status==="FORECAST_PENDING" || (p.forecast_horizon_steps ?? 1)>1));
  const values=new Map((points??[]).filter(p=>Number.isFinite(p.timestamp_ms)).map(p=>[p.timestamp_ms,p]));
  for (const row of rows) {
    const b=row.bands[key];
    if (!b?.published) continue;
    const previous=values.get(row.t);
    const matches=previous?.source_kind==="live_candidate" && previous.forecast_origin_ms===row.t-120000 &&
      [previous.expected,previous.lower_80,previous.upper_80].every((v,i)=>finite(v) && Math.abs(v-[b.mid,b.lo,b.hi][i])<=Math.max(1,Math.abs(v))*1e-8);
    values.set(row.t,{...(matches ? previous : {}),timestamp_ms:row.t,expected:b.mid,
      lower_50:b.l,upper_50:b.u,lower_80:b.lo,upper_80:b.hi,actual:row.value,
      z:matches ? previous?.z??null : null,forecast_origin_ms:row.t-120000,forecast_horizon_steps:1,
      source_kind:matches ? "live_candidate":"issued_archive",model_key:key,status:"READY"});
  }
  return [...values.values()].sort((a,b)=>a.timestamp_ms-b.timestamp_ms);
}

/**
 * Native WAN observations arrive irregularly inside 2-minute slots. Model
 * targets are stored at slot ends; move historical predictions and bands to
 * the real latest sample timestamp of that slot so they sit on the observed
 * line. Future pending forecasts keep their slot time because no sample exists.
 */
function remapNativeModelPoints(points: ModelPoint[], slotTime: Map<number, number> | null): ModelPoint[] {
  if (!slotTime?.size) return points;
  const remapped = new Map<number, ModelPoint>();
  for (const point of points) {
    if (!Number.isFinite(point.timestamp_ms)) continue;
    let timestamp = point.timestamp_ms;
    if (point.status !== "FORECAST_PENDING" && slotTime.has(timestamp)) {
      timestamp = slotTime.get(timestamp) as number;
    }
    const mapped: ModelPoint = { ...point, timestamp_ms: timestamp };
    if (mapped.walkforward_point) {
      mapped.walkforward_point = { ...mapped.walkforward_point, timestamp_ms: timestamp };
    }
    remapped.set(timestamp, mapped);
  }
  return [...remapped.values()].sort((a, b) => a.timestamp_ms - b.timestamp_ms);
}

function riverDeltaLabel(point: ModelPoint | undefined): string {
  if (!point) return "—";
  if (point.river_applied === false && String(point.source_kind || "").includes("replay")) {
    return "offline replay";
  }
  if (point.river_applied === false) return "not trained";
  return formatNumber(point.river_correction_log);
}

const IMPULSE_DISPLAY_ALPHA = 0.45;
const IMPULSE_DISPLAY_PEAK_THRESHOLD = 5;
const IMPULSE_DISPLAY_MAX_GAP_MS = 180_000;

/**
 * Display-only smoothing for the Sessions impulse line.
 * Raw model scores and detector event flags remain available for tooltips
 * and audit; the original up/down event flags drive visible event markers.
 */
type ImpulseDisplayPoint =
  | { time: UTCTimestamp; value: number }
  | { time: UTCTimestamp };

function smoothImpulseForDisplay(
  rows: Array<{ point: ModelPoint; time: UTCTimestamp }>,
): ImpulseDisplayPoint[] {
  const output: ImpulseDisplayPoint[] = [];
  let previousSmoothed: number | null = null;
  let previousTimestamp: number | null = null;

  for (const row of rows) {
    const raw = row.point.spike_score;
    if (!finite(raw)) {
      previousSmoothed = null;
      previousTimestamp = null;
      // Preserve a visual break rather than drawing a continuous line across
      // missing model timestamps or source gaps.
      output.push({ time: row.time });
      continue;
    }

    const timestamp = row.point.timestamp_ms;
    const preservePeak = row.point.spike_detected === true ||
      Math.abs(raw) >= IMPULSE_DISPLAY_PEAK_THRESHOLD;
    const continuous = previousTimestamp !== null &&
      timestamp > previousTimestamp &&
      timestamp - previousTimestamp <= IMPULSE_DISPLAY_MAX_GAP_MS;

    let displayed = raw;
    if (preservePeak) {
      // Keep every detector-confirmed event / strong score exact. Reset the
      // smoother so the peak cannot smear into following normal samples.
      previousSmoothed = null;
      previousTimestamp = timestamp;
    } else if (previousSmoothed === null || !continuous) {
      displayed = raw;
      previousSmoothed = raw;
      previousTimestamp = timestamp;
    } else {
      displayed = IMPULSE_DISPLAY_ALPHA * raw +
        (1 - IMPULSE_DISPLAY_ALPHA) * previousSmoothed;
      previousSmoothed = displayed;
      previousTimestamp = timestamp;
    }

    output.push({
      time: row.time,
      value: Math.max(-8, Math.min(8, displayed)),
    });
  }

  return output;
}
function formatDurationHours(value: number): string {
  const minutes = Math.round(value * 60);
  return minutes >= 60 && minutes % 60 === 0 ? `${minutes / 60}h` : `${minutes}m`;
}
function median(values: number[]): number | null {
  const sorted = values.filter(Number.isFinite).sort((a, b) => a - b);
  if (!sorted.length) return null;
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
}
function quantile(values: number[], q: number): number | null {
  const sorted = values.filter(Number.isFinite).sort((a, b) => a - b);
  if (!sorted.length) return null;
  const position = (sorted.length - 1) * q;
  const lower = Math.floor(position);
  const fraction = position - lower;
  return lower + 1 < sorted.length
    ? sorted[lower] + (sorted[lower + 1] - sorted[lower]) * fraction
    : sorted[lower];
}
function visibleTimeFormatter(time: Time): string {
  if (typeof time !== "number") return String(time);
  return axisTime(time);
}

class PredictionBandRenderer implements IPrimitivePaneRenderer {
  private readonly segments: RenderPoint[][];
  private readonly show50: boolean;
  private readonly show80: boolean;

  constructor(segments: RenderPoint[][], show50: boolean, show80: boolean) {
    this.segments = segments;
    this.show50 = show50;
    this.show80 = show80;
  }

  draw(): void {}

  drawBackground(target: CanvasRenderingTarget2D): void {
    target.useBitmapCoordinateSpace((scope) => {
      const context = scope.context;
      context.save();
      context.scale(scope.horizontalPixelRatio, scope.verticalPixelRatio);
      for (const segment of this.segments) {
        if (segment.length < 2) continue;
        if (this.show80) {
          const outer = new Path2D();
          outer.moveTo(segment[0].x, segment[0].upper80);
          for (let index = 1; index < segment.length; index += 1) {
            outer.lineTo(segment[index].x, segment[index].upper80);
          }
          for (let index = segment.length - 1; index >= 0; index -= 1) {
            outer.lineTo(segment[index].x, segment[index].lower80);
          }
          outer.closePath();
          context.fillStyle = "rgba(59, 130, 246, 0.13)";
          context.fill(outer);
        }
        if (this.show50) {
          const inner = new Path2D();
          inner.moveTo(segment[0].x, segment[0].upper50);
          for (let index = 1; index < segment.length; index += 1) {
            inner.lineTo(segment[index].x, segment[index].upper50);
          }
          for (let index = segment.length - 1; index >= 0; index -= 1) {
            inner.lineTo(segment[index].x, segment[index].lower50);
          }
          inner.closePath();
          context.fillStyle = "rgba(13, 148, 136, 0.20)";
          context.fill(inner);
        }
      }
      context.restore();
    });
  }
}

class PredictionBandPaneView implements IPrimitivePaneView {
  private readonly source: PredictionBandPrimitive;
  private segments: RenderPoint[][] = [];
  private currentRenderer: PredictionBandRenderer | null = null;
  private show50 = true;
  private show80 = true;
  maxGapMs: number | null = null;

  constructor(source: PredictionBandPrimitive) {
    this.source = source;
  }

  get isShowing50(): boolean { return this.show50; }
  get isShowing80(): boolean { return this.show80; }

  setVisibility(show50: boolean, show80: boolean): void {
    this.show50 = show50;
    this.show80 = show80;
    this.currentRenderer = this.segments.length
      ? new PredictionBandRenderer(this.segments, show50, show80)
      : null;
  }

  update(): void {
    const chart = this.source.chart;
    const series = this.source.series;
    if (!chart || !series) {
      this.segments = [];
      this.currentRenderer = null;
      return;
    }
    const scale = chart.timeScale();
    const points = this.source.data;
    if (!this.show50 && !this.show80) {
      this.segments = [];
      this.currentRenderer = null;
      return;
    }
    const segments: RenderPoint[][] = [];
    let current: RenderPoint[] = [];
    let previousTimestamp: number | null = null;
    const flush = () => {
      if (current.length > 1) segments.push(current);
      current = [];
    };

    for (const point of points) {
      const valid50 = finite(point.lower50) && finite(point.upper50) && point.lower50 <= point.upper50;
      const valid80 = finite(point.lower80) && finite(point.upper80) && point.lower80 <= point.upper80;
      const valid = (!this.show50 || valid50) && (!this.show80 || valid80) && (this.show50 || this.show80);
      if (!valid) {
        flush();
        previousTimestamp = point.timestamp_ms;
        continue;
      }
      if (previousTimestamp !== null && this.source.isGap(previousTimestamp, point.timestamp_ms)) flush();
      const x = scale.timeToCoordinate(point.time);
      const lower50 = finite(point.lower50) ? series.priceToCoordinate(point.lower50) : null;
      const upper50 = finite(point.upper50) ? series.priceToCoordinate(point.upper50) : null;
      const lower80 = finite(point.lower80) ? series.priceToCoordinate(point.lower80) : null;
      const upper80 = finite(point.upper80) ? series.priceToCoordinate(point.upper80) : null;
      const coordinatesReady = x !== null &&
        (!this.show50 || (lower50 !== null && upper50 !== null)) &&
        (!this.show80 || (lower80 !== null && upper80 !== null));
      if (!coordinatesReady) {
        flush();
      } else {
        current.push({
          x,
          lower50: lower50 ?? 0,
          upper50: upper50 ?? 0,
          lower80: lower80 ?? 0,
          upper80: upper80 ?? 0,
        });
      }
      previousTimestamp = point.timestamp_ms;
    }
    flush();
    this.segments = segments;
    this.currentRenderer = segments.length
      ? new PredictionBandRenderer(segments, this.show50, this.show80)
      : null;
  }

  zOrder(): "bottom" {
    return "bottom";
  }

  renderer(): IPrimitivePaneRenderer | null {
    return this.currentRenderer;
  }
}

class PredictionBandPrimitive implements ISeriesPrimitive<Time> {
  private readonly paneView: PredictionBandPaneView;
  private sourceData: BandPoint[];
  private requestUpdate: (() => void) | null = null;
  isGap = (a:number,b:number) => b-a > 120000;
  chart: IChartApi | null = null;
  series: ISeriesApi<SeriesType> | null = null;

  constructor(data: BandPoint[]) {
    this.sourceData = data;
    this.paneView = new PredictionBandPaneView(this);
  }

  get data(): BandPoint[] {
    return this.sourceData;
  }

  setData(data: BandPoint[], gap?: (a:number,b:number)=>boolean): void {
    if (gap) this.isGap = gap;
    else {
      const deltas = data.slice(1).map((p,i)=>p.timestamp_ms-data[i].timestamp_ms).filter(d=>d>0);
      const limit = Math.max(120000,(median(deltas) ?? 120000)*1.5);
      this.isGap = (a,b)=>b-a>limit;
    }
    this.sourceData = data;
    this.updateAllViews();
  }

  setVisibility(show50: boolean, show80: boolean): void {
    this.paneView.setVisibility(show50, show80);
    this.paneView.update();
    this.requestUpdate?.();
  }

  attached(param: SeriesAttachedParameter<Time>): void {
    this.chart = param.chart as IChartApi;
    this.series = param.series as ISeriesApi<SeriesType>;
    this.requestUpdate = param.requestUpdate;
    this.updateAllViews();
  }

  detached(): void {
    this.chart = null;
    this.series = null;
    this.requestUpdate = null;
  }

  updateAllViews(): void {
    this.paneView.update();
    this.requestUpdate?.();
  }

  paneViews(): readonly IPrimitivePaneView[] {
    return [this.paneView];
  }

  autoscaleInfo(startTimePoint: Logical, endTimePoint: Logical): AutoscaleInfo | null {
    const start = Math.max(0, Math.floor(Number(startTimePoint)));
    const end = Math.min(this.sourceData.length - 1, Math.ceil(Number(endTimePoint)));
    if (end < start) return null;
    let minValue = Number.POSITIVE_INFINITY;
    let maxValue = Number.NEGATIVE_INFINITY;
    for (let index = start; index <= end; index += 1) {
      const point = this.sourceData[index];
      if (this.paneView.isShowing80 && finite(point.lower80)) minValue = Math.min(minValue, point.lower80);
      if (this.paneView.isShowing80 && finite(point.upper80)) maxValue = Math.max(maxValue, point.upper80);
      if (this.paneView.isShowing50 && finite(point.lower50)) minValue = Math.min(minValue, point.lower50);
      if (this.paneView.isShowing50 && finite(point.upper50)) maxValue = Math.max(maxValue, point.upper50);
    }
    return Number.isFinite(minValue) && Number.isFinite(maxValue)
      ? { priceRange: { minValue: Math.max(0, minValue), maxValue } }
      : null;
  }
}

function buildSegmentStats(points: ModelPoint[], actualByTime: Map<number, number>): SegmentStats[] {
  const matched = points.map((point) => ({
    point,
    actual: actualByTime.get(point.timestamp_ms) ?? (finite(point.actual) ? point.actual : null),
  })).filter((item): item is { point: ModelPoint; actual: number } =>
    item.point.status === "READY" && finite(item.point.expected) && finite(item.actual));

  if (!matched.length) return [];
  return Array.from({ length: 3 }, (_, index) => {
    const startIndex = Math.floor(index * matched.length / 3);
    const endIndex = Math.floor((index + 1) * matched.length / 3);
    const rows = matched.slice(startIndex, endIndex);
    let absoluteActual = 0;
    let signedError = 0;
    let hits50 = 0;
    let valid50 = 0;
    let hits80 = 0;
    let valid80 = 0;
    const zValues: number[] = [];
    for (const row of rows) {
      const point = row.point;
      absoluteActual += Math.abs(row.actual);
      signedError += (point.expected as number) - row.actual;
      if (finite(point.lower_50) && finite(point.upper_50) && point.lower_50 <= point.upper_50) {
        valid50 += 1;
        if (row.actual >= point.lower_50 && row.actual <= point.upper_50) hits50 += 1;
      }
      if (finite(point.lower_80) && finite(point.upper_80) && point.lower_80 <= point.upper_80) {
        valid80 += 1;
        if (row.actual >= point.lower_80 && row.actual <= point.upper_80) hits80 += 1;
      }
      if (finite(point.z)) zValues.push(point.z);
    }
    return {
      label: "Window " + (index + 1),
      from: rows[0].point.timestamp_ms,
      to: rows[rows.length - 1].point.timestamp_ms,
      count: rows.length,
      coverage50: valid50 ? hits50 / valid50 * 100 : null,
      coverage80: valid80 ? hits80 / valid80 * 100 : null,
      bias: absoluteActual > 1e-12 ? signedError / absoluteActual * 100 : null,
      medianZ: median(zValues),
    };
  }).filter((segment) => segment.count > 0);
}

export function FormulaV3AnalysisChart({
  series,
  aiModelMetrics,
  aiWalkforwardMetrics,
  aiWalkforwardSummary,
  mode = "live",
  requestedWindowHours,
  chartRangeKey,
  onRequestWindowHours,
  onNavigateWindow,
  onReturnToLive,
  windowFromMs,
  windowToMs,
  historical = false,
}: Props) {
  const frozenMode = mode === "frozen";
  // Keep the chart's input arrays stable during crosshair/selection state updates.
  // Without memoization, every pointer move recreated chartInput and resetData() ran
  // again, needlessly redrawing both charts and risking a jump in the user's viewport.
  const frozenPoints = useMemo(() => (series.formula_v3_frozen_points || [])
    .filter((point) => Number.isFinite(point.timestamp_ms))
    .sort((a, b) => a.timestamp_ms - b.timestamp_ms), [series.formula_v3_frozen_points]);
  const nativeSlotTime = useMemo(() => {
    if (frozenMode || !series.max_sample_gap_seconds) return null;
    const mapping = new Map<number, number>();
    for (const point of [...(series.points ?? [])].sort((a, b) => a.timestamp_ms - b.timestamp_ms)) {
      if (!Number.isFinite(point.timestamp_ms) || point.model_interval_closed === false) continue;
      mapping.set(actualChartTimestamp(point), point.timestamp_ms);
    }
    return mapping;
  }, [frozenMode, series.max_sample_gap_seconds, series.points]);
  const livePoints = useMemo(() => {
    const bySlot=new Map<number,ModelPoint>();
    const canonical=isMonitoredSeries(series.series_id);
    for (const point of [...(series.formula_v3_points??[])].sort((a,b)=>a.timestamp_ms-b.timestamp_ms)) {
      if (!Number.isFinite(point.timestamp_ms)) continue;
      let t=canonical ? actualChartTimestamp(point) : point.timestamp_ms;
      if (nativeSlotTime && point.status !== "FORECAST_PENDING" && nativeSlotTime.has(t)) {
        t = nativeSlotTime.get(t) as number;
      }
      bySlot.set(t,{...point,timestamp_ms:t});
    }
    return [...bySlot.values()].sort((a,b)=>a.timestamp_ms-b.timestamp_ms);
  },[series.formula_v3_points,series.series_id,nativeSlotTime]);
  // Operational dashboard curves always come from the current live walk-forward
  // evaluation. Immutable Baseline Studio CSV artifacts are never substituted
  // into this chart after a model/configuration change.
  const points = useMemo(
    () => frozenMode ? frozenPoints : livePoints,
    [frozenMode, frozenPoints, livePoints],
  );
  const drawable = useMemo(() => points.filter((point) =>
    (frozenMode ? point.status === "FROZEN_TEST" : point.status === "READY") && finite(point.expected)),
    [points, frozenMode],
  );
  const diagnostics = frozenMode
    ? series.formula_v3_frozen_meta || {}
    : (series.formula_v3_live_meta?.diagnostics as Record<string, unknown> | undefined) || {};
  const monitored = isMonitoredSeries(series.series_id);
  const levelParameters = diagnostics.effective_level_parameters as Record<string, unknown> | undefined;
  const levelProfileText = levelParameters &&
    finite(levelParameters.window_hours) &&
    finite(levelParameters.exclusion_hours) &&
    finite(levelParameters.minimum_samples)
    ? `${formatDurationHours(levelParameters.window_hours)} lookback / ${formatDurationHours(levelParameters.exclusion_hours)} excluded / ${Math.round(levelParameters.minimum_samples)} accepted samples minimum`
    : "series profile metadata unavailable";


  // Collector V4 preserves the exact source timestamp, while model targets use
  // the canonical 2-minute slot. Join them on baseline_slot_timestamp_ms so
  // actual and AI points occupy the same chart coordinate without mutating raw data.
  const liveByTime = useMemo(() => {
    const values = new Map<number, number>();
    for (const point of [...(series.points??[])].sort((a,b)=>a.timestamp_ms-b.timestamp_ms)) {
      if (!Number.isFinite(point.timestamp_ms) || !Number.isFinite(point.value)) continue;
      if (point.model_interval_closed !== false)
        values.set(monitored ? actualChartTimestamp(point) : point.timestamp_ms, point.value);
    }
    return values;
  }, [series.points,monitored]);
  // Keep the full source trace independent of one-value-per-target scoring.
  const native = useMemo(() => !frozenMode && series.max_sample_gap_seconds
    ? new Map(series.points.map(p=>[p.timestamp_ms,p.value] as const)) : null,
    [frozenMode,series.max_sample_gap_seconds,series.points]);
  const sid = monitored && !frozenMode ? (series.series_id ?? null) : null;
  const timing = useMemo(()=>{
    if (!native || !series.max_sample_gap_seconds || !nativeSlotTime) return undefined;
    const times = Array.from(native.keys());
    return {
      slots: nativeSlotTime,
      bySample: new Map(Array.from(nativeSlotTime,([slot,t])=>[t,slot] as const)),
      previous: previousSamples(times,series.max_sample_gap_seconds),
      gap: modelGapDetector(times,series.max_sample_gap_seconds),
    };
  },[native,nativeSlotTime,series.max_sample_gap_seconds]);
  const episodeData=useEpisodeData(sid,!!historical,liveByTime);
  const [treeSource,setTreeSource]=useState("auto");
  const aiLightgbmPoints=useMemo(()=>remapNativeModelPoints(
    treeCurve(series.ai_model_points?.lightgbm,"lightgbm",episodeData.rows,treeSource), nativeSlotTime),
    [series.ai_model_points,episodeData.rows,treeSource,nativeSlotTime]);
  const aiCatboostPoints=useMemo(()=>remapNativeModelPoints(
    treeCurve(series.ai_model_points?.catboost,"catboost",episodeData.rows,treeSource), nativeSlotTime),
    [series.ai_model_points,episodeData.rows,treeSource,nativeSlotTime]);
  const firstAiHistoryTimestamp = useMemo(() => {
    const summaryStart = Number(series.ai_walkforward_summary?.first_timestamp_ms);
    if (Number.isFinite(summaryStart) && summaryStart > 0) return summaryStart;
    const historical = [...aiLightgbmPoints, ...aiCatboostPoints]
      .filter((point) => point.source_kind === "walkforward_replay" || point.source_kind === "holdout_replay");
    return historical.length
      ? historical.reduce((minimum, point) => Math.min(minimum, point.timestamp_ms), Number.POSITIVE_INFINITY)
      : null;
  }, [aiLightgbmPoints, aiCatboostPoints, series.ai_walkforward_summary]);
  const requestedHistoryStart = typeof windowFromMs === "number" && Number.isFinite(windowFromMs)
    ? windowFromMs
    : (series.points.length ? actualChartTimestamp(series.points[0]) : null);
  const hasUnscoredTrainingHistory = firstAiHistoryTimestamp !== null &&
    requestedHistoryStart !== null && firstAiHistoryTimestamp > requestedHistoryStart + 120_000;
  const aiLightgbmByTime = useMemo(() => new Map(aiLightgbmPoints.map((point) => [point.timestamp_ms, point] as const)), [aiLightgbmPoints]);
  const aiCatboostByTime = useMemo(() => new Map(aiCatboostPoints.map((point) => [point.timestamp_ms, point] as const)), [aiCatboostPoints]);
  // For native WAN the observed line uses raw timestamps. Move the chart-row
  // actual values to the same representative raw timestamp per slot so model
  // rows and hidden episode scoring still join on one coordinate system.
  const chartActualByTime = useMemo(() => {
    if (!nativeSlotTime) return liveByTime;
    const values = new Map<number, number>();
    for (const [slot, nativeTimestamp] of nativeSlotTime) {
      const value = liveByTime.get(slot);
      if (value !== undefined) values.set(nativeTimestamp, value);
    }
    return values;
  }, [nativeSlotTime, liveByTime]);
  const chartRows = useMemo(() => {
    const modelByTime = new Map<number, ModelPoint>();
    for (const point of points) modelByTime.set(point.timestamp_ms, point);
    const allTimes = new Set<number>(frozenMode
      ? [...points.map((point) => point.timestamp_ms), ...aiLightgbmByTime.keys(), ...aiCatboostByTime.keys()]
      : [...chartActualByTime.keys(), ...points.map((point) => point.timestamp_ms), ...aiLightgbmByTime.keys(), ...aiCatboostByTime.keys()]
    );
    return [...allTimes].sort((a, b) => a - b).map((timestamp) => {
      const point: ModelPoint = modelByTime.get(timestamp) || {
        timestamp_ms: timestamp,
        expected: null,
        lower_50: null,
        upper_50: null,
        lower_80: null,
        upper_80: null,
        z: null,
        status: "MODEL_UNAVAILABLE",
      };
      return {
        point,
        actual: chartActualByTime.get(timestamp) ??
          (finite(aiLightgbmByTime.get(timestamp)?.actual) ? aiLightgbmByTime.get(timestamp)?.actual as number :
            finite(aiCatboostByTime.get(timestamp)?.actual) ? aiCatboostByTime.get(timestamp)?.actual as number :
              finite(point.actual) ? point.actual : null),
        aiLightgbm: aiLightgbmByTime.get(timestamp) || null,
        aiCatboost: aiCatboostByTime.get(timestamp) || null,
        time: toChartTime(timestamp),
      };
    });
  }, [points, chartActualByTime, aiLightgbmByTime, aiCatboostByTime, frozenMode]);
  const latest = frozenMode
    ? (drawable.length ? drawable[drawable.length - 1] : chartRows[chartRows.length - 1]?.point)
    : (points.length ? points[points.length - 1] : chartRows.filter((row) => row.actual !== null).at(-1)?.point);
  const pointBandMultiplier = latest?.outer_band_multiplier;
  const diagnosticBandMultiplier = diagnostics.outer_band_multiplier;
  const outerBandMultiplier = finite(pointBandMultiplier)
    ? pointBandMultiplier
    : finite(diagnosticBandMultiplier) ? diagnosticBandMultiplier : 1;
  const [future,setFuture]=useState(true);
  const chartInput = useMemo(() => {
    const fromTime = typeof windowFromMs === "number" && Number.isFinite(windowFromMs)
      ? toChartTime(windowFromMs) : null;
    const toTime = typeof windowToMs === "number" && Number.isFinite(windowToMs)
      ? toChartTime(windowToMs) : null;
    const dataFirstTime = chartRows[0]?.time ?? null;
    const dataLastTime = chartRows[chartRows.length - 1]?.time ?? null;
    const firstTime = fromTime ?? dataFirstTime;
    const lastTime = toTime ?? dataLastTime;
    const gapSeconds = timing?.gap ?? 120;
    return {
      bands: chartRows.filter(({ point }) =>
        finite(point.lower_50) && finite(point.upper_50) &&
        finite(point.lower_80) && finite(point.upper_80)
      ).map(({ point, time }) => ({
        time,
        timestamp_ms: point.timestamp_ms,
        lower50: point.lower_50,
        upper50: point.upper_50,
        lower80: point.lower_80,
        upper80: point.upper_80,
      })),
      expected: withWindowWhitespace(chartRows.filter(({ point }) => finite(point.expected))
        .map(({ point, time }) => ({ time, value: point.expected as number })), fromTime, toTime, true, gapSeconds),
      observed: withWindowWhitespace(native
        ? Array.from(native, ([stamp,value])=>({time:toChartTime(stamp),value}))
        : chartRows.filter((row) => finite(row.actual)).map((row) => ({ time: row.time, value: row.actual as number })),
        fromTime, toTime, true, series.max_sample_gap_seconds || 120),
      aiLightgbmExpected: withWindowWhitespace(chartRows.filter((row) => row.aiLightgbm && row.aiLightgbm.status !== "FORECAST_PENDING" && finite(row.aiLightgbm.expected))
        .map((row) => ({ time: row.time, value: row.aiLightgbm?.expected as number })), fromTime, toTime, true, gapSeconds),
      aiLightgbmFuture: withWindowWhitespace((() => {
        return chartRows.filter(row=>row.aiLightgbm?.status==="FORECAST_PENDING" && finite(row.aiLightgbm.expected))
          .map(row=>({time:row.time,value:row.aiLightgbm?.expected as number}));
      })(), fromTime, toTime, true, gapSeconds),
      aiLightgbmLower50: withWindowWhitespace(chartRows.filter((row) => (future || row.aiLightgbm?.status!=="FORECAST_PENDING") && finite(row.aiLightgbm?.lower_50))
        .map((row) => ({ time: row.time, value: row.aiLightgbm?.lower_50 as number })), fromTime, toTime, true, gapSeconds),
      aiLightgbmUpper50: withWindowWhitespace(chartRows.filter((row) => (future || row.aiLightgbm?.status!=="FORECAST_PENDING") && finite(row.aiLightgbm?.upper_50))
        .map((row) => ({ time: row.time, value: row.aiLightgbm?.upper_50 as number })), fromTime, toTime, true, gapSeconds),
      aiLightgbmLower80: withWindowWhitespace(chartRows.filter((row) => (future || row.aiLightgbm?.status!=="FORECAST_PENDING") && finite(row.aiLightgbm?.lower_80))
        .map((row) => ({ time: row.time, value: row.aiLightgbm?.lower_80 as number })), fromTime, toTime, true, gapSeconds),
      aiLightgbmUpper80: withWindowWhitespace(chartRows.filter((row) => (future || row.aiLightgbm?.status!=="FORECAST_PENDING") && finite(row.aiLightgbm?.upper_80))
        .map((row) => ({ time: row.time, value: row.aiLightgbm?.upper_80 as number })), fromTime, toTime, true, gapSeconds),
      aiLightgbmZ: withWindowWhitespace(chartRows.filter((row) => finite(row.aiLightgbm?.z))
        .map((row) => ({ time: row.time, value: Math.max(-8, Math.min(8, row.aiLightgbm?.z as number)) })), fromTime, toTime, true, gapSeconds),
      aiCatboostExpected: withWindowWhitespace(chartRows.filter((row) => row.aiCatboost && row.aiCatboost.status !== "FORECAST_PENDING" && finite(row.aiCatboost.expected))
        .map((row) => ({ time: row.time, value: row.aiCatboost?.expected as number })), fromTime, toTime, true, gapSeconds),
      aiCatboostFuture: withWindowWhitespace((() => {
        return chartRows.filter(row=>row.aiCatboost?.status==="FORECAST_PENDING" && finite(row.aiCatboost.expected))
          .map(row=>({time:row.time,value:row.aiCatboost?.expected as number}));
      })(), fromTime, toTime, true, gapSeconds),
      aiCatboostLower50: withWindowWhitespace(chartRows.filter((row) => (future || row.aiCatboost?.status!=="FORECAST_PENDING") && finite(row.aiCatboost?.lower_50))
        .map((row) => ({ time: row.time, value: row.aiCatboost?.lower_50 as number })), fromTime, toTime, true, gapSeconds),
      aiCatboostUpper50: withWindowWhitespace(chartRows.filter((row) => (future || row.aiCatboost?.status!=="FORECAST_PENDING") && finite(row.aiCatboost?.upper_50))
        .map((row) => ({ time: row.time, value: row.aiCatboost?.upper_50 as number })), fromTime, toTime, true, gapSeconds),
      aiCatboostLower80: withWindowWhitespace(chartRows.filter((row) => (future || row.aiCatboost?.status!=="FORECAST_PENDING") && finite(row.aiCatboost?.lower_80))
        .map((row) => ({ time: row.time, value: row.aiCatboost?.lower_80 as number })), fromTime, toTime, true, gapSeconds),
      aiCatboostUpper80: withWindowWhitespace(chartRows.filter((row) => (future || row.aiCatboost?.status!=="FORECAST_PENDING") && finite(row.aiCatboost?.upper_80))
        .map((row) => ({ time: row.time, value: row.aiCatboost?.upper_80 as number })), fromTime, toTime, true, gapSeconds),
      aiCatboostZ: withWindowWhitespace(chartRows.filter((row) => finite(row.aiCatboost?.z))
        .map((row) => ({ time: row.time, value: Math.max(-8, Math.min(8, row.aiCatboost?.z as number)) })), fromTime, toTime, true, gapSeconds),
      z: withWindowWhitespace(chartRows.filter((row) => finite(row.point.z)).map(({ point, time }) => ({
        time,
        value: Math.max(-8, Math.min(8, point.z as number)),
      })), fromTime, toTime, true, gapSeconds),
      spikeScore: monitored
        ? withWindowWhitespace(smoothImpulseForDisplay(chartRows), fromTime, toTime, true, gapSeconds)
        : withWindowWhitespace([], fromTime, toTime, true, gapSeconds),
      spikeUp: withWindowWhitespace(monitored ? chartRows.filter((row) =>
        row.point.spike_detected === true && row.point.spike_direction === "UP" && finite(row.actual)
      ).map(({ actual, time }) => ({ time, value: actual as number })) : [], fromTime, toTime,false),
      spikeDown: withWindowWhitespace(monitored ? chartRows.filter((row) =>
        row.point.spike_detected === true && row.point.spike_direction === "DOWN" && finite(row.actual)
      ).map(({ actual, time }) => ({ time, value: actual as number })) : [], fromTime, toTime,false),
      zM50Upper: withWindowWhitespace(chartRows.filter((row) => finite(row.point.m50))
        .map(({ point, time }) => ({ time, value: point.m50 as number })), fromTime, toTime, true, gapSeconds),
      zM50Lower: withWindowWhitespace(chartRows.filter((row) => finite(row.point.m50))
        .map(({ point, time }) => ({ time, value: -(point.m50 as number) })), fromTime, toTime, true, gapSeconds),
      zM80Upper: withWindowWhitespace(chartRows.filter((row) => finite(row.point.m80))
        .map(({ point, time }) => ({ time, value: point.m80 as number })), fromTime, toTime, true, gapSeconds),
      zM80Lower: withWindowWhitespace(chartRows.filter((row) => finite(row.point.m80))
        .map(({ point, time }) => ({ time, value: -(point.m80 as number) })), fromTime, toTime, true, gapSeconds),
      firstTime,
      lastTime,
    };
  }, [future, chartRows, monitored, windowFromMs, windowToMs, native, timing, series.max_sample_gap_seconds]);
  const canUseLogScale = useMemo(() => {
    const chartYValues = [
      // withWindowWhitespace intentionally adds time-only points at the
      // requested window edges. Keep those points in chart series data, but
      // exclude them from Y-scale calculations because they have no value.
      ...chartInput.expected.flatMap((point) => "value" in point ? [point.value] : []),
      ...chartInput.observed.flatMap((point) => "value" in point ? [point.value] : []),
      ...chartInput.bands.flatMap(point => [point.lower50, point.upper50, point.lower80, point.upper80].filter(finite)),
      ...chartInput.aiLightgbmExpected.flatMap((point) => "value" in point ? [point.value] : []),
      ...chartInput.aiLightgbmFuture.flatMap((point) => "value" in point ? [point.value] : []),
      ...chartInput.aiLightgbmLower50.flatMap((point) => "value" in point ? [point.value] : []),
      ...chartInput.aiLightgbmUpper50.flatMap((point) => "value" in point ? [point.value] : []),
      ...chartInput.aiLightgbmLower80.flatMap((point) => "value" in point ? [point.value] : []),
      ...chartInput.aiLightgbmUpper80.flatMap((point) => "value" in point ? [point.value] : []),
      ...chartInput.aiCatboostExpected.flatMap((point) => "value" in point ? [point.value] : []),
      ...chartInput.aiCatboostFuture.flatMap((point) => "value" in point ? [point.value] : []),
      ...chartInput.aiCatboostLower50.flatMap((point) => "value" in point ? [point.value] : []),
      ...chartInput.aiCatboostUpper50.flatMap((point) => "value" in point ? [point.value] : []),
      ...chartInput.aiCatboostLower80.flatMap((point) => "value" in point ? [point.value] : []),
      ...chartInput.aiCatboostUpper80.flatMap((point) => "value" in point ? [point.value] : []),
    ];
    return chartYValues.length > 0 && chartYValues.every(value => value > 0);
  }, [chartInput]);

  const mainContainerRef = useRef<HTMLDivElement | null>(null);
  const zContainerRef = useRef<HTMLDivElement | null>(null);
  const mainChartRef = useRef<IChartApi | null>(null);
  const zChartRef = useRef<IChartApi | null>(null);
  const expectedSeriesRef = useRef<ISeriesApi<"Line"> | null>(null);
  const aiLightgbmExpectedRef = useRef<ISeriesApi<"Line"> | null>(null);
  const aiLightgbmFutureRef = useRef<ISeriesApi<"Line"> | null>(null);
  const aiLightgbmLower50Ref = useRef<ISeriesApi<"Line"> | null>(null);
  const aiLightgbmUpper50Ref = useRef<ISeriesApi<"Line"> | null>(null);
  const aiLightgbmLowerRef = useRef<ISeriesApi<"Line"> | null>(null);
  const aiLightgbmUpperRef = useRef<ISeriesApi<"Line"> | null>(null);
  const aiLightgbmZRef = useRef<ISeriesApi<"Line"> | null>(null);
  const aiCatboostExpectedRef = useRef<ISeriesApi<"Line"> | null>(null);
  const aiCatboostFutureRef = useRef<ISeriesApi<"Line"> | null>(null);
  const aiCatboostLower50Ref = useRef<ISeriesApi<"Line"> | null>(null);
  const aiCatboostUpper50Ref = useRef<ISeriesApi<"Line"> | null>(null);
  const aiCatboostLowerRef = useRef<ISeriesApi<"Line"> | null>(null);
  const aiCatboostUpperRef = useRef<ISeriesApi<"Line"> | null>(null);
  const aiCatboostZRef = useRef<ISeriesApi<"Line"> | null>(null);
  const observedSeriesRef = useRef<ISeriesApi<"Line"> | null>(null);
  const spikeUpSeriesRef = useRef<ISeriesApi<"Line"> | null>(null);
  const spikeDownSeriesRef = useRef<ISeriesApi<"Line"> | null>(null);
  const zSeriesRef = useRef<ISeriesApi<"Line"> | null>(null);
  const zSpikeSeriesRef = useRef<ISeriesApi<"Line"> | null>(null);
  const zUpperGuideRef = useRef<ISeriesApi<"Line"> | null>(null);
  const zLowerGuideRef = useRef<ISeriesApi<"Line"> | null>(null);
  const zZeroGuideRef = useRef<ISeriesApi<"Line"> | null>(null);
  const zM50UpperRef = useRef<ISeriesApi<"Line"> | null>(null);
  const zM50LowerRef = useRef<ISeriesApi<"Line"> | null>(null);
  const zM80UpperRef = useRef<ISeriesApi<"Line"> | null>(null);
  const zM80LowerRef = useRef<ISeriesApi<"Line"> | null>(null);
  const bandPrimitiveRef = useRef<PredictionBandPrimitive | null>(null);
  const dataByTimeRef = useRef<Map<number, ModelPoint>>(new Map());
  const fitModeRef = useRef(true);
  const chartDataLengthRef = useRef(0);
  const chartLastTimestampRef = useRef<number | null>(null);
  const {time:cursor, pinned, position, select, inspect, click, bind, keys, hint} = useChartInspector();
  const rowsByTime = useMemo(()=>new Map(chartRows.map(row=>[row.point.timestamp_ms,row])),[chartRows]);
  const layers=useReviewLayers();
  const [focusRequested, setFocusRequested] = useState(false);
  const eventFocus = focusRequested && monitored && !frozenMode;
  const [showImpulses, setShowImpulses] = useState(false);
  const [showObserved, setShowObserved] = useState(true);
  const [showExpected, setShowExpected] = useState(!monitored);
  const [showAiLightgbm, setShowAiLightgbm] = useState(true);
  const [showAiCatboost, setShowAiCatboost] = useState(true);
  const [showAiLightgbmLower50, setShowAiLightgbmLower50] = useState(false);
  const [showAiLightgbmUpper50, setShowAiLightgbmUpper50] = useState(false);
  const [showAiLightgbmLower80, setShowAiLightgbmLower80] = useState(true);
  const [showAiLightgbmUpper80, setShowAiLightgbmUpper80] = useState(true);
  const [showAiCatboostLower50, setShowAiCatboostLower50] = useState(false);
  const [showAiCatboostUpper50, setShowAiCatboostUpper50] = useState(false);
  const [showAiCatboostLower80, setShowAiCatboostLower80] = useState(true);
  const [showAiCatboostUpper80, setShowAiCatboostUpper80] = useState(true);
  const [show50, setShow50] = useState(false);
  const [show80, setShow80] = useState(!monitored);
  const [showZ, setShowZ] = useState(!monitored);
  const [preferLog, setLogScale] = useState(false);
  const logScale = preferLog && canUseLogScale;
  const [rangePreset, setRangePreset] = useState(() => requestedWindowHours ? String(requestedWindowHours * 3600000) : "fit");
  const windowKey = String(requestedWindowHours) + "/" + chartRangeKey;
  const [previousKey, setPreviousKey] = useState(windowKey);
  const [selectRangeMode, setSelectRangeMode] = useState(false);
  const [brush, setBrush] = useState<{ startX: number; currentX: number } | null>(null);
  const [hasPreviousRange, setHasPreviousRange] = useState(false);
  const dragStartRef = useRef<{ time: UTCTimestamp; x: number } | null>(null);
  const previousRangeRef = useRef<{ from: Time; to: Time } | null>(null);

  if (previousKey !== windowKey) {
    setPreviousKey(windowKey);
    setRangePreset(requestedWindowHours ? String(requestedWindowHours * 3600000) : "fit");
    setHasPreviousRange(false);
  }
  useEffect(() => {
    // A changed source-window key means new timestamps are about to arrive.
    // Fit the complete newly fetched interval instead of restoring an older
    // viewport over a wider or historical data request.
    if (chartRangeKey) {
      fitModeRef.current = true;
      previousRangeRef.current = null;
      select(null);
    }
  }, [requestedWindowHours, chartRangeKey, select, series.series_id]);

  useEffect(() => {
    dataByTimeRef.current = new Map(chartRows.map(({ point }) => [Number(toChartTime(point.timestamp_ms)), point]));
  }, [chartRows]);

  useEffect(() => {
    const mainNode = mainContainerRef.current;
    const zNode = zContainerRef.current;
    if (!mainNode || !zNode) return;

    const chartOptions = {
      autoSize: true,
      layout: { attributionLogo: false, background: { color: "transparent" }, textColor: "#64748b", fontSize: 11 },
      grid: {
        vertLines: { color: "rgba(148, 163, 184, 0.12)" },
        horzLines: { color: "rgba(148, 163, 184, 0.16)" },
      },
      crosshair: {
        mode: CrosshairMode.Normal,
        vertLine: { color: "#64748b", width: 1 as const, style: LineStyle.Dashed, labelBackgroundColor: "#334155" },
        horzLine: { color: "#64748b", width: 1 as const, style: LineStyle.Dashed, labelBackgroundColor: "#334155" },
      },
      rightPriceScale: {
        borderColor: "rgba(148, 163, 184, 0.25)",
        scaleMargins: { top: 0.12, bottom: 0.12 },
      },
      timeScale: {
        borderColor: "rgba(148, 163, 184, 0.25)",
        timeVisible: true,
        secondsVisible: false,
        rightOffset: 2,
        barSpacing: 7,
        fixLeftEdge: false,
        fixRightEdge: false,
        // Lightweight Charts formats axis ticks in the browser's local timezone
        // unless a tick formatter is supplied. Keep axis labels aligned with
        // the Tehran-local crosshair/diagnostic timestamps.
        tickMarkFormatter: visibleTimeFormatter,
      },
      localization: { locale: "en-GB", timeFormatter: visibleTimeFormatter },
      handleScale: {
        mouseWheel: true,
        pinch: true,
        axisPressedMouseMove: { time: true, price: true },
        axisDoubleClickReset: { time: true, price: true },
      },
      handleScroll: {
        mouseWheel: true,
        pressedMouseMove: true,
        horzTouchDrag: true,
        vertTouchDrag: false,
      },
    } as const;

    const main = createChart(mainNode, {
      ...chartOptions,
      height: 306,
      rightPriceScale: {
        ...chartOptions.rightPriceScale,
        scaleMargins: { top: 0.12, bottom: 0 },
      },
    });
    const zChart = createChart(zNode, { ...chartOptions, height: 180 });
    const expected = main.addSeries(LineSeries, {
      color: "#7c3aed",
      lineWidth: 2,
      lineStyle: LineStyle.Dashed,
      lastValueVisible: false,
      priceLineVisible: false,
      crosshairMarkerVisible: true,
      autoscaleInfoProvider: (original: () => AutoscaleInfo | null) => {
        const info = original();
        if (!info) return null;
        if (!info.priceRange) return info;
        return {
          ...info,
          priceRange: {
            ...info.priceRange,
            minValue: Math.max(0, info.priceRange.minValue),
          },
        };
      },
      priceFormat: { type: "custom", minMove: 0.000001, formatter: (price: number) => formatMetric(price, series.unit) },
    });
    const aiLightgbmExpected = main.addSeries(LineSeries, {
      color: "#0891b2", lineWidth: 2, lineStyle: LineStyle.Solid,
      lastValueVisible: false, priceLineVisible: false, crosshairMarkerVisible: true,
      priceFormat: { type: "custom", minMove: 0.000001, formatter: (price: number) => formatMetric(price, series.unit) },
    });
    const aiLightgbmFuture = main.addSeries(LineSeries, {
      color: "#0891b2", lineWidth: 3, lineStyle: LineStyle.Dashed,
      lastValueVisible: false, priceLineVisible: false, crosshairMarkerVisible: true,
      priceFormat: { type: "custom", minMove: 0.000001, formatter: (price: number) => formatMetric(price, series.unit) },
    });
    const aiLightgbmLower50 = main.addSeries(LineSeries, { color: "rgba(8,145,178,0.42)", lineWidth: 1, lineStyle: LineStyle.Dashed, lastValueVisible: false, priceLineVisible: false, crosshairMarkerVisible: false, });
    const aiLightgbmUpper50 = main.addSeries(LineSeries, { color: "rgba(8,145,178,0.42)", lineWidth: 1, lineStyle: LineStyle.Dashed, lastValueVisible: false, priceLineVisible: false, crosshairMarkerVisible: false, });
    const aiLightgbmLower = main.addSeries(LineSeries, { color: "rgba(8,145,178,0.68)", lineWidth: 1, lineStyle: LineStyle.Dotted, lastValueVisible: false, priceLineVisible: false, crosshairMarkerVisible: false, });
    const aiLightgbmUpper = main.addSeries(LineSeries, { color: "rgba(8,145,178,0.68)", lineWidth: 1, lineStyle: LineStyle.Dotted, lastValueVisible: false, priceLineVisible: false, crosshairMarkerVisible: false, });
    const aiCatboostExpected = main.addSeries(LineSeries, {
      color: "#d97706", lineWidth: 2, lineStyle: LineStyle.Solid,
      lastValueVisible: false, priceLineVisible: false, crosshairMarkerVisible: true,
      priceFormat: { type: "custom", minMove: 0.000001, formatter: (price: number) => formatMetric(price, series.unit) },
    });
    const aiCatboostFuture = main.addSeries(LineSeries, {
      color: "#d97706", lineWidth: 3, lineStyle: LineStyle.Dashed,
      lastValueVisible: false, priceLineVisible: false, crosshairMarkerVisible: true,
      priceFormat: { type: "custom", minMove: 0.000001, formatter: (price: number) => formatMetric(price, series.unit) },
    });
    const aiCatboostLower50 = main.addSeries(LineSeries, { color: "rgba(217,119,6,0.42)", lineWidth: 1, lineStyle: LineStyle.Dashed, lastValueVisible: false, priceLineVisible: false, crosshairMarkerVisible: false, });
    const aiCatboostUpper50 = main.addSeries(LineSeries, { color: "rgba(217,119,6,0.42)", lineWidth: 1, lineStyle: LineStyle.Dashed, lastValueVisible: false, priceLineVisible: false, crosshairMarkerVisible: false, });
    const aiCatboostLower = main.addSeries(LineSeries, { color: "rgba(217,119,6,0.68)", lineWidth: 1, lineStyle: LineStyle.Dotted, lastValueVisible: false, priceLineVisible: false, crosshairMarkerVisible: false, });
    const aiCatboostUpper = main.addSeries(LineSeries, { color: "rgba(217,119,6,0.68)", lineWidth: 1, lineStyle: LineStyle.Dotted, lastValueVisible: false, priceLineVisible: false, crosshairMarkerVisible: false, });
    const observed = main.addSeries(LineSeries, {
      color: "#2563eb",
      lineWidth: 3,
      lastValueVisible: true,
      priceLineVisible: true,
      crosshairMarkerVisible: true,
      autoscaleInfoProvider: (original: () => AutoscaleInfo | null) => {
        const info = original();
        if (!info) return null;
        if (!info.priceRange) return info;
        return {
          ...info,
          priceRange: {
            ...info.priceRange,
            minValue: Math.max(0, info.priceRange.minValue),
          },
        };
      },
      priceFormat: { type: "custom", minMove: 0.000001, formatter: (price: number) => formatMetric(price, series.unit) },
    });
    const spikeUp = main.addSeries(LineSeries, {
      color: "#dc2626",
      lineWidth: 1,
      lineVisible: false,
      pointMarkersVisible: true,
      pointMarkersRadius: 5,
      lastValueVisible: false,
      priceLineVisible: false,
      crosshairMarkerVisible: false,
    });
    const spikeDown = main.addSeries(LineSeries, {
      color: "#2563eb",
      lineWidth: 1,
      lineVisible: false,
      pointMarkersVisible: true,
      pointMarkersRadius: 5,
      lastValueVisible: false,
      priceLineVisible: false,
      crosshairMarkerVisible: false,
    });
    const z = zChart.addSeries(LineSeries, {
      color: "#7c3aed",
      lineWidth: 2,
      lastValueVisible: true,
      priceLineVisible: false,
      crosshairMarkerVisible: true,
      title: "Baseline Z-Score",
    });
    const aiLightgbmZ = zChart.addSeries(LineSeries, {
      color: "#0891b2", lineWidth: 2, lineStyle: LineStyle.Dashed,
      lastValueVisible: true, priceLineVisible: false, crosshairMarkerVisible: true,
      title: "LightGBM Z-Score",
    });
    const aiCatboostZ = zChart.addSeries(LineSeries, {
      color: "#d97706", lineWidth: 2, lineStyle: LineStyle.Dashed,
      lastValueVisible: true, priceLineVisible: false, crosshairMarkerVisible: true,
      title: "CatBoost Z-Score",
    });
    const zSpike = zChart.addSeries(LineSeries, {
      color: "#f59e0b",
      lineWidth: 2,
      lineStyle: LineStyle.Dotted,
      lastValueVisible: false,
      priceLineVisible: false,
      crosshairMarkerVisible: false,
    });
    const upperGuide = zChart.addSeries(LineSeries, {
      color: "#d97706",
      lineWidth: 1,
      lineStyle: LineStyle.Dashed,
      lastValueVisible: false,
      priceLineVisible: false,
      crosshairMarkerVisible: false,
    });
    const lowerGuide = zChart.addSeries(LineSeries, {
      color: "#d97706",
      lineWidth: 1,
      lineStyle: LineStyle.Dashed,
      lastValueVisible: false,
      priceLineVisible: false,
      crosshairMarkerVisible: false,
    });
    const zeroGuide = zChart.addSeries(LineSeries, {
      color: "rgba(100, 116, 139, 0.7)",
      lineWidth: 1,
      lastValueVisible: false,
      priceLineVisible: false,
      crosshairMarkerVisible: false,
    });
    const m50Upper = zChart.addSeries(LineSeries, {
      color: "#0d9488",
      lineWidth: 1,
      lineStyle: LineStyle.Dotted,
      lastValueVisible: false,
      priceLineVisible: false,
      crosshairMarkerVisible: false,
    });
    const m50Lower = zChart.addSeries(LineSeries, {
      color: "#0d9488",
      lineWidth: 1,
      lineStyle: LineStyle.Dotted,
      lastValueVisible: false,
      priceLineVisible: false,
      crosshairMarkerVisible: false,
    });
    const m80Upper = zChart.addSeries(LineSeries, {
      color: "#3b82f6",
      lineWidth: 1,
      lineStyle: LineStyle.Dashed,
      lastValueVisible: false,
      priceLineVisible: false,
      crosshairMarkerVisible: false,
    });
    const m80Lower = zChart.addSeries(LineSeries, {
      color: "#3b82f6",
      lineWidth: 1,
      lineStyle: LineStyle.Dashed,
      lastValueVisible: false,
      priceLineVisible: false,
      crosshairMarkerVisible: false,
    });
    const bandPrimitive = new PredictionBandPrimitive([]);
    expected.attachPrimitive(bandPrimitive);

    expectedSeriesRef.current = expected;
    aiLightgbmExpectedRef.current = aiLightgbmExpected;
    aiLightgbmFutureRef.current = aiLightgbmFuture;
    aiLightgbmLower50Ref.current = aiLightgbmLower50;
    aiLightgbmUpper50Ref.current = aiLightgbmUpper50;
    aiLightgbmLowerRef.current = aiLightgbmLower;
    aiLightgbmUpperRef.current = aiLightgbmUpper;
    aiLightgbmZRef.current = aiLightgbmZ;
    aiCatboostExpectedRef.current = aiCatboostExpected;
    aiCatboostFutureRef.current = aiCatboostFuture;
    aiCatboostLower50Ref.current = aiCatboostLower50;
    aiCatboostUpper50Ref.current = aiCatboostUpper50;
    aiCatboostLowerRef.current = aiCatboostLower;
    aiCatboostUpperRef.current = aiCatboostUpper;
    aiCatboostZRef.current = aiCatboostZ;
    observedSeriesRef.current = observed;
    spikeUpSeriesRef.current = spikeUp;
    spikeDownSeriesRef.current = spikeDown;
    zSeriesRef.current = z;
    zSpikeSeriesRef.current = zSpike;
    zUpperGuideRef.current = upperGuide;
    zLowerGuideRef.current = lowerGuide;
    zZeroGuideRef.current = zeroGuide;
    zM50UpperRef.current = m50Upper;
    zM50LowerRef.current = m50Lower;
    zM80UpperRef.current = m80Upper;
    zM80LowerRef.current = m80Lower;
    mainChartRef.current = main;
    zChartRef.current = zChart;
    bandPrimitiveRef.current = bandPrimitive;

    const syncRange = (source: IChartApi, target: IChartApi) => {
      const range = source.timeScale().getVisibleLogicalRange();
      const current = target.timeScale().getVisibleLogicalRange();
      if (!range) return;
      if (current && Math.abs(current.from - range.from) < 0.05 && Math.abs(current.to - range.to) < 0.05) return;
      target.timeScale().setVisibleLogicalRange(range);
    };
    const syncMainRange = () => syncRange(main, zChart);
    const syncZRange = () => syncRange(zChart, main);
    main.timeScale().subscribeVisibleLogicalRangeChange(syncMainRange);
    zChart.timeScale().subscribeVisibleLogicalRangeChange(syncZRange);

    const unbind = bind(main);
    zChart.subscribeClick(click);
    let crosshairSync = false;
    const mainCrosshair = (param: MouseEventParams<Time>) => {
      if (crosshairSync) return;
      if (typeof param.time !== "number" || !param.point) {
        inspect(null);
        zChart.clearCrosshairPosition();
        return;
      }
      const point = dataByTimeRef.current.get(Number(param.time));
      inspect(point?.timestamp_ms ?? param.time*1000);
      if (!point) {
        zChart.clearCrosshairPosition();
        return;
      }
      if (finite(point.z)) {
        crosshairSync = true;
        zChart.setCrosshairPosition(Math.max(-8, Math.min(8, point.z)), param.time as UTCTimestamp, z);
        crosshairSync = false;
      } else if (finite(point.spike_score) && zSpikeSeriesRef.current) {
        crosshairSync = true;
        zChart.setCrosshairPosition(
          Math.max(-8, Math.min(8, point.spike_score)),
          param.time as UTCTimestamp,
          zSpikeSeriesRef.current,
        );
        crosshairSync = false;
      } else {
        zChart.clearCrosshairPosition();
      }
    };
    const zCrosshair = (param: MouseEventParams<Time>) => {
      if (crosshairSync) return;
      if (typeof param.time !== "number" || !param.point) {
        inspect(null);
        main.clearCrosshairPosition();
        return;
      }
      const point = dataByTimeRef.current.get(Number(param.time));
      inspect(point?.timestamp_ms ?? param.time*1000);
      if (finite(point?.expected)) {
        crosshairSync = true;
        main.setCrosshairPosition(point.expected, param.time as UTCTimestamp, expected);
        crosshairSync = false;
      } else {
        main.clearCrosshairPosition();
      }
    };
    main.subscribeCrosshairMove(mainCrosshair);
    zChart.subscribeCrosshairMove(zCrosshair);

    return () => {
      unbind();
      zChart.unsubscribeClick(click);
      main.unsubscribeCrosshairMove(mainCrosshair);
      zChart.unsubscribeCrosshairMove(zCrosshair);
      main.timeScale().unsubscribeVisibleLogicalRangeChange(syncMainRange);
      zChart.timeScale().unsubscribeVisibleLogicalRangeChange(syncZRange);
      expected.detachPrimitive(bandPrimitive);
      main.remove();
      zChart.remove();
      mainChartRef.current = null;
      zChartRef.current = null;
      expectedSeriesRef.current = null;
      aiLightgbmExpectedRef.current = null;
      aiLightgbmFutureRef.current = null;
      aiLightgbmLower50Ref.current = null;
      aiLightgbmUpper50Ref.current = null;
      aiLightgbmLowerRef.current = null;
      aiLightgbmUpperRef.current = null;
      aiLightgbmZRef.current = null;
      aiCatboostExpectedRef.current = null;
      aiCatboostFutureRef.current = null;
      aiCatboostLower50Ref.current = null;
      aiCatboostUpper50Ref.current = null;
      aiCatboostLowerRef.current = null;
      aiCatboostUpperRef.current = null;
      aiCatboostZRef.current = null;
      observedSeriesRef.current = null;
      spikeUpSeriesRef.current = null;
      spikeDownSeriesRef.current = null;
      zSeriesRef.current = null;
      zSpikeSeriesRef.current = null;
      zUpperGuideRef.current = null;
      zLowerGuideRef.current = null;
      zZeroGuideRef.current = null;
      zM50UpperRef.current = null;
      zM50LowerRef.current = null;
      zM80UpperRef.current = null;
      zM80LowerRef.current = null;
      bandPrimitiveRef.current = null;
    };
  }, [series.unit, bind, click, inspect]);

  useEffect(() => {
    const main = mainChartRef.current;
    const zChart = zChartRef.current;
    const expected = expectedSeriesRef.current;
    const aiLightgbmExpected = aiLightgbmExpectedRef.current;
    const aiLightgbmFuture = aiLightgbmFutureRef.current;
    const aiLightgbmLower50 = aiLightgbmLower50Ref.current;
    const aiLightgbmUpper50 = aiLightgbmUpper50Ref.current;
    const aiLightgbmLower = aiLightgbmLowerRef.current;
    const aiLightgbmUpper = aiLightgbmUpperRef.current;
    const aiLightgbmZ = aiLightgbmZRef.current;
    const aiCatboostExpected = aiCatboostExpectedRef.current;
    const aiCatboostFuture = aiCatboostFutureRef.current;
    const aiCatboostLower50 = aiCatboostLower50Ref.current;
    const aiCatboostUpper50 = aiCatboostUpper50Ref.current;
    const aiCatboostLower = aiCatboostLowerRef.current;
    const aiCatboostUpper = aiCatboostUpperRef.current;
    const aiCatboostZ = aiCatboostZRef.current;
    const observed = observedSeriesRef.current;
    const spikeUp = spikeUpSeriesRef.current;
    const spikeDown = spikeDownSeriesRef.current;
    const z = zSeriesRef.current;
    const zSpike = zSpikeSeriesRef.current;
    const zUpper = zUpperGuideRef.current;
    const zLower = zLowerGuideRef.current;
    const zZero = zZeroGuideRef.current;
    const zM50Upper = zM50UpperRef.current;
    const zM50Lower = zM50LowerRef.current;
    const zM80Upper = zM80UpperRef.current;
    const zM80Lower = zM80LowerRef.current;
    const band = bandPrimitiveRef.current;
    if (!main || !zChart || !expected || !aiLightgbmExpected || !aiLightgbmFuture || !aiLightgbmLower50 || !aiLightgbmUpper50 || !aiLightgbmLower || !aiLightgbmUpper || !aiLightgbmZ ||
        !aiCatboostExpected || !aiCatboostFuture || !aiCatboostLower50 || !aiCatboostUpper50 || !aiCatboostLower || !aiCatboostUpper || !aiCatboostZ ||
        !observed || !spikeUp || !spikeDown || !z || !zSpike ||
        !zUpper || !zLower || !zZero || !zM50Upper || !zM50Lower || !zM80Upper || !zM80Lower || !band) return;

    const previousRange = main.timeScale().getVisibleRange();
    const previousLogicalRange = main.timeScale().getVisibleLogicalRange();
    const previousDataLength = chartDataLengthRef.current;
    const previousLastTimestamp = chartLastTimestampRef.current;
    const wasFollowingLatest = Boolean(previousLogicalRange && previousDataLength > 0 &&
      previousLogicalRange.to >= previousDataLength - 2.5);
    const newRightEdgePoints = previousLastTimestamp === null ? 0 :
      chartRows.filter((row) => Number(row.time) > previousLastTimestamp).length;
    expected.setData(chartInput.expected);
    aiLightgbmExpected.setData(chartInput.aiLightgbmExpected);
    aiLightgbmFuture.setData(chartInput.aiLightgbmFuture);
    aiLightgbmLower50.setData(chartInput.aiLightgbmLower50);
    aiLightgbmUpper50.setData(chartInput.aiLightgbmUpper50);
    aiLightgbmLower.setData(chartInput.aiLightgbmLower80);
    aiLightgbmUpper.setData(chartInput.aiLightgbmUpper80);
    aiLightgbmZ.setData(chartInput.aiLightgbmZ);
    aiCatboostExpected.setData(chartInput.aiCatboostExpected);
    aiCatboostFuture.setData(chartInput.aiCatboostFuture);
    aiCatboostLower50.setData(chartInput.aiCatboostLower50);
    aiCatboostUpper50.setData(chartInput.aiCatboostUpper50);
    aiCatboostLower.setData(chartInput.aiCatboostLower80);
    aiCatboostUpper.setData(chartInput.aiCatboostUpper80);
    aiCatboostZ.setData(chartInput.aiCatboostZ);
    observed.setData(chartInput.observed);
    spikeUp.setData(chartInput.spikeUp);
    spikeDown.setData(chartInput.spikeDown);
    band.setData(chartInput.bands, timing?.gap);
    z.setData(chartInput.z);
    zSpike.setData(chartInput.spikeScore);

    const guideData = chartInput.firstTime !== null && chartInput.lastTime !== null
      ? chartInput.firstTime === chartInput.lastTime
        ? [{ time: chartInput.firstTime, value: 3 }]
        : [
            { time: chartInput.firstTime, value: 3 },
            { time: chartInput.lastTime, value: 3 },
          ]
      : [];
    zUpper.setData(guideData);
    zLower.setData(guideData.map((item) => ({ time: item.time, value: -3 })));
    const guideTimes = native ? [...new Set([...chartInput.observed.map(p=>p.time),...chartRows.map(p=>p.time)])]
      .sort((a,b)=>a-b) : guideData.map(p=>p.time);
    zZero.setData(guideTimes.map(time => ({ time, value: 0 })));
    zM50Upper.setData(chartInput.zM50Upper);
    zM50Lower.setData(chartInput.zM50Lower);
    zM80Upper.setData(chartInput.zM80Upper);
    zM80Lower.setData(chartInput.zM80Lower);

    if (fitModeRef.current || !previousRange) {
      main.timeScale().fitContent();
      const range = main.timeScale().getVisibleLogicalRange();
      if (range) zChart.timeScale().setVisibleLogicalRange(range);
      fitModeRef.current = false;
    } else if (wasFollowingLatest && previousRange && previousLogicalRange && newRightEdgePoints > 0) {
      // Move the absolute time window, not the logical index. Logical indexes
      // shift when a rolling source window discards old points, causing an
      // artificial jump when live data arrives. Preserve the user's zoom span.
      const currentLastTime = chartRows.length ? Number(chartRows[chartRows.length - 1].time) : null;
      const elapsedSeconds = currentLastTime === null || previousLastTimestamp === null
        ? 0 : Math.max(0, currentLastTime - previousLastTimestamp);
      if (elapsedSeconds > 0) {
        const shifted = {
          from: (Number(previousRange.from) + elapsedSeconds) as UTCTimestamp,
          to: (Number(previousRange.to) + elapsedSeconds) as UTCTimestamp,
        };
        main.timeScale().setVisibleRange(shifted);
        zChart.timeScale().setVisibleRange(shifted);
      }
    } else {
      try {
        main.timeScale().setVisibleRange(previousRange);
      } catch {
        main.timeScale().fitContent();
      }
    }
    chartDataLengthRef.current = native ? guideTimes.length : chartRows.length;
    chartLastTimestampRef.current = chartRows.length ? Number(chartRows[chartRows.length - 1].time) : null;
  }, [chartInput, chartRows, series.unit, native, timing]);

  useEffect(() => {
    mainChartRef.current?.priceScale("right").applyOptions({
      mode: logScale ? PriceScaleMode.Logarithmic : PriceScaleMode.Normal, autoScale: true,
    });
  }, [logScale, series.unit]);

  useEffect(() => {
    expectedSeriesRef.current?.applyOptions({ visible: !eventFocus && showExpected });
    aiLightgbmExpectedRef.current?.applyOptions({ visible: !eventFocus && showAiLightgbm });
    aiLightgbmFutureRef.current?.applyOptions({ visible: future && !eventFocus && showAiLightgbm });
    aiLightgbmLower50Ref.current?.applyOptions({ visible: !eventFocus && showAiLightgbm && showAiLightgbmLower50 });
    aiLightgbmUpper50Ref.current?.applyOptions({ visible: !eventFocus && showAiLightgbm && showAiLightgbmUpper50 });
    aiLightgbmLowerRef.current?.applyOptions({ visible: !eventFocus && showAiLightgbm && showAiLightgbmLower80 });
    aiLightgbmUpperRef.current?.applyOptions({ visible: !eventFocus && showAiLightgbm && showAiLightgbmUpper80 });
    aiLightgbmZRef.current?.applyOptions({ visible: !eventFocus && showAiLightgbm });
    aiCatboostExpectedRef.current?.applyOptions({ visible: !eventFocus && showAiCatboost });
    aiCatboostFutureRef.current?.applyOptions({ visible: future && !eventFocus && showAiCatboost });
    aiCatboostLower50Ref.current?.applyOptions({ visible: !eventFocus && showAiCatboost && showAiCatboostLower50 });
    aiCatboostUpper50Ref.current?.applyOptions({ visible: !eventFocus && showAiCatboost && showAiCatboostUpper50 });
    aiCatboostLowerRef.current?.applyOptions({ visible: !eventFocus && showAiCatboost && showAiCatboostLower80 });
    aiCatboostUpperRef.current?.applyOptions({ visible: !eventFocus && showAiCatboost && showAiCatboostUpper80 });
    aiCatboostZRef.current?.applyOptions({ visible: !eventFocus && showAiCatboost });
    observedSeriesRef.current?.applyOptions({ visible: eventFocus || showObserved });
    spikeUpSeriesRef.current?.applyOptions({ visible: !eventFocus && showObserved && (showImpulses || frozenMode) });
    spikeDownSeriesRef.current?.applyOptions({ visible: !eventFocus && showObserved && (showImpulses || frozenMode) });
    zM50UpperRef.current?.applyOptions({ visible: !eventFocus && show50 });
    zM50LowerRef.current?.applyOptions({ visible: !eventFocus && show50 });
    zM80UpperRef.current?.applyOptions({ visible: !eventFocus && show80 });
    zM80LowerRef.current?.applyOptions({ visible: !eventFocus && show80 });
    bandPrimitiveRef.current?.setVisibility(!eventFocus && show50, !eventFocus && show80);
  }, [future, eventFocus, series.unit, showImpulses, frozenMode, showObserved, showExpected, showAiLightgbm, showAiCatboost,
    showAiLightgbmLower50, showAiLightgbmUpper50, showAiLightgbmLower80, showAiLightgbmUpper80,
    showAiCatboostLower50, showAiCatboostUpper50, showAiCatboostLower80, showAiCatboostUpper80,
    show50, show80]);

  const selectedRow = rowsByTime.get(cursor ?? latest?.timestamp_ms ?? NaN);
  const selected = selectedRow?.point??null;
  const selectedActual = selectedRow?.actual??null;
  // Validation and coverage diagnostics are independent of the selected crosshair
  // point. Calculate them only when the underlying chart data changes, not on
  // every pointer move / local UI state update.
  const validation = useMemo(() => {
    const matched = chartRows.filter((row) =>
      row.actual !== null &&
      (frozenMode ? row.point.status === "FROZEN_TEST" : row.point.status === "READY") &&
      finite(row.point.expected)
    );
    let absoluteErrorSum = 0;
    let squaredErrorSum = 0;
    let errorSum = 0;
    let actualSum = 0;
    let benchmarkErrorSum = 0;
    let benchmarkFormulaErrorSum = 0;
    let benchmarkActualSum = 0;
    let benchmarkSamples = 0;
    const absZValues: number[] = [];
    const m50Values: number[] = [];
    const m80Values: number[] = [];
    const sigmaValues: number[] = [];
    let outsideAbove = 0;
    let outsideBelow = 0;
    let hits50 = 0;
    let samples50 = 0;
    let hits80 = 0;
    let samples80 = 0;
    let zRecomputeChecked = 0;
    let zRecomputeMismatches = 0;
    let zBand80ParityChecked = 0;
    let zBand80ParityMismatches = 0;
    const spikeRows = chartRows.filter((row) => row.point.spike_detected === true);
    const spikeUpCount = spikeRows.filter((row) => row.point.spike_direction === "UP").length;
    const spikeDownCount = spikeRows.filter((row) => row.point.spike_direction === "DOWN").length;
    const spikeScoreMagnitudes = chartRows.map((row) => row.point.spike_score)
      .filter(finite).map((value) => Math.abs(value));
    const maxAbsSpikeScore = spikeScoreMagnitudes.length ? Math.max(...spikeScoreMagnitudes) : null;
    for (const row of matched) {
      const point = row.point;
      const actual = row.actual as number;
      const error = (point.expected as number) - actual;
      absoluteErrorSum += Math.abs(error);
      squaredErrorSum += error * error;
      errorSum += error;
      actualSum += Math.abs(actual);
      if (finite(point.benchmark_last_week)) {
        benchmarkErrorSum += Math.abs(point.benchmark_last_week - actual);
        benchmarkFormulaErrorSum += Math.abs(error);
        benchmarkActualSum += Math.abs(actual);
        benchmarkSamples += 1;
      }
      if (finite(point.z)) absZValues.push(Math.abs(point.z));
      if (finite(point.m50)) m50Values.push(point.m50);
      if (finite(point.m80)) m80Values.push(point.m80);
      if (finite(point.sigma)) sigmaValues.push(point.sigma);
      if (finite(point.lower_50) && finite(point.upper_50) && point.lower_50 <= point.upper_50) {
        samples50 += 1;
        if (actual >= point.lower_50 && actual <= point.upper_50) hits50 += 1;
      }
      if (finite(point.lower_80) && finite(point.upper_80) && point.lower_80 <= point.upper_80) {
        samples80 += 1;
        if (actual >= point.lower_80 && actual <= point.upper_80) hits80 += 1;
        else if (actual > point.upper_80) outsideAbove += 1;
        else outsideBelow += 1;
      }
      if (actual >= 0 && finite(point.expected_log1p) && finite(point.sigma) &&
          point.sigma > 0 && finite(point.z)) {
        const recomputedZ = (Math.log1p(actual) - point.expected_log1p) / point.sigma;
        const tolerance = 1e-8 * Math.max(1, Math.abs(point.z), Math.abs(recomputedZ));
        zRecomputeChecked += 1;
        if (Math.abs(recomputedZ - point.z) > tolerance) zRecomputeMismatches += 1;
      }
      if (finite(point.z) && finite(point.m80) &&
          finite(point.lower_80) && finite(point.upper_80) && point.lower_80 > 0) {
        const rawWithin80 = actual >= point.lower_80 && actual <= point.upper_80;
        const zWithin80 = Math.abs(point.z) <= point.m80 + 1e-10;
        zBand80ParityChecked += 1;
        if (rawWithin80 !== zWithin80) zBand80ParityMismatches += 1;
      }
    }
    const coverage50 = samples50 ? hits50 / samples50 * 100 : null;
    const coverage80 = samples80 ? hits80 / samples80 * 100 : null;
    const bias = actualSum > 1e-12 ? errorSum / actualSum * 100 : null;
    const mae = matched.length ? absoluteErrorSum / matched.length : null;
    const rmse = matched.length ? Math.sqrt(squaredErrorSum / matched.length) : null;
    const wape = actualSum > 1e-12 ? absoluteErrorSum / actualSum * 100 : null;
    const benchmarkWape = benchmarkActualSum > 1e-12 ? benchmarkErrorSum / benchmarkActualSum * 100 : null;
    const formulaBenchmarkWape = benchmarkActualSum > 1e-12 ? benchmarkFormulaErrorSum / benchmarkActualSum * 100 : null;
    const benchmarkImprovement = benchmarkWape !== null && benchmarkWape > 1e-12 && formulaBenchmarkWape !== null
      ? (benchmarkWape - formulaBenchmarkWape) / benchmarkWape * 100
      : null;
    return {
      matchedCount: matched.length,
      coverage50,
      coverage80,
      bias,
      mae,
      rmse,
      wape,
      benchmarkWape,
      formulaBenchmarkWape,
      benchmarkImprovement,
      benchmarkSamples,
      zRecomputeChecked,
      zRecomputeMismatches,
      zBand80ParityChecked,
      zBand80ParityMismatches,
      spikeDetectedCount: spikeRows.length,
      spikeUpCount,
      spikeDownCount,
      maxAbsSpikeScore,
      zRecomputeLabel: zRecomputeChecked ? `${zRecomputeChecked - zRecomputeMismatches}/${zRecomputeChecked} MATCH` : "—",
      zBand80ParityLabel: zBand80ParityChecked ? `${zBand80ParityChecked - zBand80ParityMismatches}/${zBand80ParityChecked} MATCH` : "—",
      zMedian: median(matched.map((row) => row.point.z).filter(finite)),
      absZ95: quantile(absZValues, 0.95),
      outsideAbove,
      outsideBelow,
      samples50,
      samples80,
      medianM50: median(m50Values),
      medianM80: median(m80Values),
      medianSigma: median(sigmaValues),
      medianAbsZ: median(absZValues),
    };
  }, [chartRows, frozenMode]);
  const {
    matchedCount, coverage50, coverage80, bias, mae, rmse, wape,
    benchmarkWape, formulaBenchmarkWape, benchmarkImprovement, benchmarkSamples,
    zRecomputeLabel, zBand80ParityLabel, zRecomputeMismatches, zBand80ParityMismatches,
    spikeDetectedCount, spikeUpCount, spikeDownCount, maxAbsSpikeScore,
    zMedian, absZ95,
    outsideAbove, outsideBelow, samples50, samples80,
    medianM50, medianM80, medianSigma, medianAbsZ,
  } = validation;
  const segments = useMemo(() => buildSegmentStats(drawable, chartActualByTime), [drawable, chartActualByTime]);
  const latestDirection = selectedActual === null || !selected
    ? (selected && selected.timestamp_ms>episodeData.end && sid ? "AWAITING ACTUAL" : "NO MATCHING OBSERVATION")
    : selected.status !== "READY" && !finite(selected.upper_80)
      ? selected.status.replace(/_/g, " ")
      : finite(selected.upper_80) && selectedActual > selected.upper_80
        ? "ABOVE OUTER BAND"
        : finite(selected.lower_80) && selectedActual < selected.lower_80
          ? "BELOW OUTER BAND"
          : finite(selected.upper_80) && finite(selected.lower_80)
            ? "WITHIN OUTER BAND"
            : "BANDS NOT READY";
  const selectedZBandStatus = selected && finite(selected.z) && finite(selected.m50) && finite(selected.m80)
    ? Math.abs(selected.z) > 3
      ? Math.abs(selected.z) <= selected.m80
        ? "BEYOND ±3σ · WITHIN OUTER BAND"
        : "BEYOND ±3σ · OUTSIDE OUTER BAND"
      : Math.abs(selected.z) <= selected.m50
        ? "WITHIN 50% CALIBRATED BAND"
        : Math.abs(selected.z) <= selected.m80
          ? "WITHIN OUTER BAND · OUTSIDE 50%"
          : "OUTSIDE OUTER BAND · INSIDE ±3σ GUARDRAIL"
    : selected && finite(selected.z)
      ? "Z AVAILABLE · CALIBRATION WARMUP"
      : "CALIBRATION UNAVAILABLE";

  const beginRangeSelection = (event: ReactPointerEvent<HTMLDivElement>) => {
    if (event.button !== 0) return;
    const chart = mainChartRef.current;
    if (!chart) return;
    const rect = event.currentTarget.getBoundingClientRect();
    const plotWidth = chart.timeScale().width();
    const x = Math.max(0, Math.min(plotWidth, event.clientX - rect.left));
    const time = chart.timeScale().coordinateToTime(x);
    if (typeof time !== "number") return;
    dragStartRef.current = { time: time as UTCTimestamp, x };
    setBrush({ startX: x, currentX: x });
    event.currentTarget.setPointerCapture(event.pointerId);
  };

  const updateRangeSelection = (event: ReactPointerEvent<HTMLDivElement>) => {
    const start = dragStartRef.current;
    if (!start) return;
    const rect = event.currentTarget.getBoundingClientRect();
    const plotWidth = mainChartRef.current?.timeScale().width() ?? rect.width;
    const currentX = Math.max(0, Math.min(plotWidth, event.clientX - rect.left));
    setBrush({ startX: start.x, currentX });
  };

  const finishRangeSelection = (event: ReactPointerEvent<HTMLDivElement>) => {
    const start = dragStartRef.current;
    const chart = mainChartRef.current;
    if (!start || !chart) {
      dragStartRef.current = null;
      setBrush(null);
      return;
    }
    const rect = event.currentTarget.getBoundingClientRect();
    const plotWidth = chart.timeScale().width();
    const x = Math.max(0, Math.min(plotWidth, event.clientX - rect.left));
    const endTime = chart.timeScale().coordinateToTime(x);
    if (typeof endTime === "number" && Math.abs(endTime - start.time) >= 120) {
      const current = chart.timeScale().getVisibleRange();
      if (current) {
        previousRangeRef.current = current;
        setHasPreviousRange(true);
      }
      const from = Math.min(start.time, endTime) as UTCTimestamp;
      const to = Math.max(start.time, endTime) as UTCTimestamp;
      if (to > from) {
        chart.timeScale().setVisibleRange({ from, to });
        setRangePreset("custom");
        fitModeRef.current = false;
      }
    }
    dragStartRef.current = null;
    setBrush(null);
    setSelectRangeMode(false);
  };

  const cancelRangeSelection = () => {
    dragStartRef.current = null;
    setBrush(null);
  };

  const toggleLogScale = () => {
    if (!canUseLogScale) return;
    const next = !logScale;
    mainChartRef.current?.priceScale("right").applyOptions({
      mode: next ? PriceScaleMode.Logarithmic : PriceScaleMode.Normal,
      autoScale: true,
    });
    setLogScale(next);
  };

  // Zoom the shared time axis around the current viewport center. Main and Z
  // charts stay synchronized through their visible-logical-range subscriptions.
  const zoomTime = (direction: 1 | -1) => {
    const main = mainChartRef.current;
    const dataLength = chartRows.length;
    if (!main || dataLength < 2) return;
    const timeScale = main.timeScale();
    const range = timeScale.getVisibleLogicalRange();
    if (!range) return;
    const previous = timeScale.getVisibleRange();
    if (previous) {
      previousRangeRef.current = previous;
      setHasPreviousRange(true);
    }
    const maxIndex = dataLength - 1;
    const currentSpan = Math.max(1, range.to - range.from);
    const nextSpan = Math.min(maxIndex, Math.max(1, currentSpan * (direction > 0 ? 0.75 : 1.33)));
    const center = (range.from + range.to) / 2;
    const from = Math.max(0, Math.min(maxIndex - nextSpan, center - nextSpan / 2));
    timeScale.setVisibleLogicalRange({ from, to: from + nextSpan });
    setRangePreset("custom");
    fitModeRef.current = false;
  };

  const panTime = (direction: -1 | 1) => {
    const main = mainChartRef.current;
    const dataLength = chartRows.length;
    if (!main || dataLength < 2) return;
    const timeScale = main.timeScale();
    const range = timeScale.getVisibleLogicalRange();
    if (!range) return;
    const maxIndex = dataLength - 1;
    const span = Math.min(maxIndex, Math.max(1, range.to - range.from));
    const atEarlierEdge = direction < 0 && range.from <= 1;
    const atLaterEdge = direction > 0 && range.to >= maxIndex - 1;
    if ((atEarlierEdge || atLaterEdge) && onNavigateWindow && monitored) {
      fitModeRef.current = true;
      onNavigateWindow(direction);
      return;
    }
    const shift = Math.max(1, span * 0.25) * direction;
    const nextFrom = Math.max(0, Math.min(maxIndex - span, range.from + shift));
    const nextTo = nextFrom + span;
    const previous = timeScale.getVisibleRange();
    if (previous) {
      previousRangeRef.current = previous;
      setHasPreviousRange(true);
    }
    timeScale.setVisibleLogicalRange({ from: nextFrom, to: nextTo });
    setRangePreset("custom");
    fitModeRef.current = false;
  };

  const fitVerticalScale = () => {
    mainChartRef.current?.priceScale("right").applyOptions({
      mode: logScale ? PriceScaleMode.Logarithmic : PriceScaleMode.Normal,
      autoScale: true,
    });
    zChartRef.current?.priceScale("right").applyOptions({ autoScale: true });
  };

  const restorePreviousRange = () => {
    const chart = mainChartRef.current;
    const previous = previousRangeRef.current;
    if (!chart || !previous) return;
    const current = chart.timeScale().getVisibleRange();
    chart.timeScale().setVisibleRange(previous);
    previousRangeRef.current = current;
    setHasPreviousRange(Boolean(current));
    setRangePreset("custom");
    fitModeRef.current = false;
  };

  const applyDuration = (durationMs: number | null) => {
    const main = mainChartRef.current;
    const zChart = zChartRef.current;
    if (!main || !zChart) return;
    const currentRange = main.timeScale().getVisibleRange();
    if (currentRange) {
      previousRangeRef.current = currentRange;
      setHasPreviousRange(true);
    }
    setRangePreset(durationMs === null ? "fit" : String(durationMs));
    fitModeRef.current = durationMs === null;
    if (durationMs === null || chartInput.firstTime === null || chartInput.lastTime === null) {
      main.timeScale().fitContent();
      const range = main.timeScale().getVisibleLogicalRange();
      if (range) zChart.timeScale().setVisibleLogicalRange(range);
      return;
    }
    const last = Number(chartInput.lastTime) as UTCTimestamp;
    const first = Number(chartInput.firstTime) as UTCTimestamp;
    const from = Math.max(Number(first), Number(last) - durationMs / 1000) as UTCTimestamp;
    main.timeScale().setVisibleRange({ from, to: last });
  };

  const requestOrApplyDuration = (durationMs: number | null) => {
    if (
      durationMs !== null &&
      monitored &&
      onRequestWindowHours
    ) {
      const requestedHours = durationMs / (60 * 60 * 1000);
      if (requestedWindowHours === requestedHours) {
        // The source window is already loaded: this click should refit the
        // existing points, not issue a redundant request.
        applyDuration(durationMs);
        return;
      }
      setRangePreset(String(durationMs));
      fitModeRef.current = true;
      onRequestWindowHours(requestedHours);
      return;
    }
    applyDuration(durationMs);
  };

  const modelRows = points.length;
  const historyDays = typeof diagnostics.history_context_days === "number" ? Number(diagnostics.history_context_days) : 84;
  const historyRows = typeof diagnostics.historical_context_rows === "number"
    ? Number(diagnostics.historical_context_rows)
    : typeof diagnostics.rows_input === "number" ? Number(diagnostics.rows_input) : null;
  const cacheHit = diagnostics.cache_hit === true;
  const offlineBuild = series.formula_v3_build_metrics || null;

  const [foundation, setFoundation] = useState<{key:string; data:FoundationData}>();
  const [visibleModels, setVisibleModels] = useState<Record<string,boolean>>({toto:true,chronos:true});
  const [intervals, setIntervals] = useState<Record<string,boolean>>(() =>
    sid ? Object.fromEntries(families.map(({id})=>[id+"80",true])) : {});
  const reviewTime = cursor == null ? undefined : timing?.bySample.get(cursor) ?? cursor;
  const review = useEpisodeReview(layers,mainChartRef,sid,series.unit,episodeData,eventFocus || showObserved,eventFocus,
    reviewTime,formatMetric,(from,to)=>{
      const chart=mainChartRef.current;
      if (!chart || from>=to) return;
      const previous=chart.timeScale().getVisibleRange();
      if (previous) {
        previousRangeRef.current=previous;
        setHasPreviousRange(true);
      }
      fitModeRef.current=false;
      setRangePreset("custom");
      chart.priceScale("right").applyOptions({autoScale:true});
      chart.timeScale().setVisibleRange({from:toChartTime(from),to:toChartTime(to)});
    },timing);
  function layout(mode:string, focusModel=layers.model){
    const predictionBands=mode==="forecast80";
    const compare=mode==="compare" || predictionBands, solo=mode==="solo";
    setFocusRequested(solo);
    setShowObserved(mode!=="off");
    setShowExpected(false);setShowImpulses(false);setShow50(false);setShow80(false);setShowZ(false);
    setShowAiLightgbm(compare);setShowAiCatboost(compare);
    setShowAiLightgbmLower50(false);setShowAiLightgbmUpper50(false);
    setShowAiLightgbmLower80(predictionBands);setShowAiLightgbmUpper80(predictionBands);
    setShowAiCatboostLower50(false);setShowAiCatboostUpper50(false);
    setShowAiCatboostLower80(predictionBands);setShowAiCatboostUpper80(predictionBands);
    setVisibleModels({toto:compare,chronos:compare});
    setIntervals(predictionBands ? Object.fromEntries(families.map(({id})=>[id+"80",true])) : {});
    if (predictionBands) setTreeSource("issued");
    setFuture(compare);
    layers.setWeekly(false);layers.setCenters(false);layers.setRaw(solo||compare);
    layers.setMarks(solo);layers.setBands(solo ? selectModels(focusModel) : {});
  }
  const foundationWindowKey = JSON.stringify([sid,historical,windowFromMs,windowToMs]);
  const activeData = useMemo(() => {
    const data: FoundationData = foundation?.key === foundationWindowKey ? {...foundation.data} : {};
    for (const {id} of families) {
      const item = data[id];
      // Discard stale future rows for both the plotted intervals and inspector.
      const allowFuture=!historical && item?.status==="ready";
      const points = new Map((item?.points ?? [])
        .filter(row=>allowFuture || row[0]<=(item?.origin??Infinity))
        .map(row => [row[0], row]));
      // Only restore an actual archived one-step publication, never interpolate.
      for (const row of episodeData.rows) {
        const b = row.bands[id];
        if (!b?.published || (points.has(row.t) && (points.get(row.t)?.[6] ?? 1)===1) ||
            (item?.origin && row.t > item.origin)) continue;
        const values = [b.lo,b.l,b.mid,b.u,b.hi];
        if (values.every(finite)) points.set(row.t,[row.t,...values]);
      }
      if (item || points.size) data[id] = {...(item ?? {status:"Archive only"}), points:[...points.values()]
        .map(row=>timing?.slots.has(row[0]) ? [timing.slots.get(row[0])!, ...row.slice(1)] : row)
        .sort((a,b)=>a[0]-b[0])};
    }
    return data;
  }, [foundation,foundationWindowKey,episodeData.rows,historical,timing]);
  useEffect(() => {
    if (!sid) return;
    const controller = new AbortController();
    let busy = false;
    const refresh = async () => {
      if (busy) return;
      busy = true;
      try {
        const data = await fetchJson<FoundationData>("/api/ai/foundation?sid=" + sid + "&future=" + (historical ? "0":"1") +
          (windowFromMs ? "&start=" + windowFromMs : "") + (windowToMs ? "&end=" + windowToMs : ""), controller.signal);
        if (!controller.signal.aborted) setFoundation({key:foundationWindowKey, data});
      } catch {
        if (!controller.signal.aborted) setFoundation({key:foundationWindowKey, data:{}});
      } finally { busy = false; }
    };
    void refresh();
    const timer = historical ? undefined : window.setInterval(() => {
      if (document.visibilityState === "visible") refresh();
    }, 30000);
    return () => { controller.abort(); window.clearInterval(timer); };
  }, [sid, historical, foundationWindowKey, windowFromMs, windowToMs]);

  const overlays = useRef<Record<string, ISeriesApi<"Line">[]>>({});
  useEffect(() => {
    const chart = mainChartRef.current;
    if (!chart || !sid) return;
    for (const {id, color} of families) {
      overlays.current[id] = [1,2,3,4,5,6].map(n => chart.addSeries(LineSeries, {
        color: color + (n===3 || n===6 ? "ff" : "99"),
        lineWidth: n===3 || n===6 ? 2 : 1,
        lineStyle: n===3 ? LineStyle.Solid : n===6 || n===2 || n===4 ? LineStyle.Dashed : LineStyle.Dotted,
        lastValueVisible:false, priceLineVisible:false, crosshairMarkerVisible:n===3 || n===6,
        visible:false
      }));
    }
    return () => {
      if (chart === mainChartRef.current) Object.values(overlays.current).flat().forEach(line=>chart.removeSeries(line));
      overlays.current = {};
    };
  }, [sid, series.unit]);
  useEffect(() => {
    for (const {id} of families) {
      const item = activeData?.[id];
      const origin = item?.origin || Infinity;
      overlays.current[id]?.forEach((line,i) => {
        const enabled = !eventFocus && !!visibleModels[id] && (i===2 || i===5 || !!intervals[id+(i===0 || i===4 ? "80":"50")]);
        const rows = enabled ? (item?.points ?? []).filter(r=> i===5 ? future && !historical && item?.status==="ready" && r[0]>origin : (future && i!==2) || r[0]<=origin) : [];
        const values = rows.flatMap((r,j) => {
          const point = {time:toChartTime(r[0]), value:r[i===5 ? 3 : i+1]};
          const next = rows[j+1];
          return next && (timing ? timing.gap(r[0],next[0]) : next[0]-r[0]>120000) ? [{...point,color:"transparent"}] : [point];
        });
        line.setData(values);
        line.applyOptions({visible:enabled});
      });
    }
  }, [future, activeData, visibleModels, intervals, sid, series.unit, historical,eventFocus,timing]);

  const foundationIndex = useMemo(()=>new Map(families.map(({id})=>
    [id,new Map((activeData[id]?.points ?? []).map(row=>[row[0], row] as const))] as const)),[activeData]);
  const hovered = cursor == null ? undefined : selectedRow;
  const displayedActual = native && cursor != null ? native.get(cursor) : hovered?.actual;
  const sample = reviewTime == null ? undefined : episodeData.index.get(reviewTime);
  const pendingBands = !historical && !episodeData.report?.stale && cursor===episodeData.end+120000
    ? episodeData.report?.pending : undefined;
  const cursorBands = sample?.bands??pendingBands;
  const focusedBand = cursorBands?.[layers.model];
  const modelName = modelNames[layers.model];
  const legend = [
    {label:"واقعی",color:"#2563eb",visible:eventFocus || showObserved,value:displayedActual},
    {label:"Formula V3",color:"#7c3aed",visible:!eventFocus && showExpected,value:hovered?.point.expected},
    {label:"LightGBM",color:"#0891b2",visible:!eventFocus && showAiLightgbm,value:hovered?.aiLightgbm?.status==="FORECAST_PENDING" && !future ? null : hovered?.aiLightgbm?.expected},
    {label:"CatBoost",color:"#d97706",visible:!eventFocus && showAiCatboost,value:hovered?.aiCatboost?.status==="FORECAST_PENDING" && !future ? null : hovered?.aiCatboost?.expected},
    ...families.map(({id,color,label})=>({
      label,color,visible:!eventFocus && visibleModels[id],
      value:cursor == null || (!future && cursor > (activeData[id]?.origin || Infinity))
        ? null : foundationIndex.get(id)?.get(cursor)?.[3]
    })),
    {label:`مرجع عادی ${modelName}`,color:"#64748b",visible:eventFocus,value:focusedBand?.normal},
    {label:"هفتهٔ قبل",color:"#0f9677",visible:layers.weekly,value:sample?.lastWeek,dash:"dashed"},
    ...modelKeys.flatMap(k=>(["lower","normal","upper"] as const).map(field=>({
      label:`${modelNames[k]} · ${field==="lower"?"پایین":field==="upper"?"بالا":"مرجع"}`,color:modelColors[k],
      visible:layers.bands[k] && (field!=="normal" || (layers.centers && !(eventFocus && k===layers.model))),
      dash:field==="normal"?"dashed":"dotted",value:cursorBands?.[k]?.[field]
    })))
  ].filter(entry=>entry.visible);

  const actual = native ? displayedActual : displayedActual ?? sample?.value;
  const details: DetailRow[] = [];
  if (cursor != null) {
    const previous = timing ? timing.previous.get(cursor) : cursor-120000;
    const prior = previous == null ? undefined : native ? native.get(previous) : rowsByTime.get(previous)?.actual;
    details.push({label:"واقعی",color:"#2563eb",value:formatMetric(actual,series.unit),
      note:finite(actual) && finite(prior) && prior !== 0 && previous != null ? changeLabel(actual,prior)+(timing ? ` / ${(cursor-previous)/1000}s` : " / 2m") : undefined});
    if (native && !finite(actual) && finite(hovered?.actual))
      details.push({label:"آخرین مشاهدهٔ بازهٔ مدل", value:formatMetric(hovered.actual,series.unit)});
    for (const entry of legend) {
      if (entry.label === "واقعی" || ("dash" in entry && entry.dash === "dotted") || !finite(entry.value)) continue;
      details.push({label:entry.label,color:entry.color,value:formatMetric(entry.value,series.unit),
        note:finite(actual) && actual !== 0 ? changeLabel(entry.value,actual) : undefined});
    }
    if (showZ && finite(selected?.z)) details.push({label:"Z · Formula V3",value:formatNumber(selected.z)+"σ"});
    if (!eventFocus) {
      const interval80=(key:string,low?:number|null,high?:number|null)=>{
        if (finite(low) && finite(high)) details.push({label:`پیش‌بینی ۸۰٪ · ${modelNames[key]}`,
          color:modelColors[key],value:`${formatMetric(low,series.unit)} – ${formatMetric(high,series.unit)}`});
      };
      if (showAiLightgbm && showAiLightgbmLower80 && showAiLightgbmUpper80 && (future || hovered?.aiLightgbm?.status!=="FORECAST_PENDING"))
        interval80("lightgbm",hovered?.aiLightgbm?.lower_80,hovered?.aiLightgbm?.upper_80);
      if (showAiCatboost && showAiCatboostLower80 && showAiCatboostUpper80 && (future || hovered?.aiCatboost?.status!=="FORECAST_PENDING"))
        interval80("catboost",hovered?.aiCatboost?.lower_80,hovered?.aiCatboost?.upper_80);
      for (const {id} of families) {
        const row=foundationIndex.get(id)?.get(cursor);
        if (visibleModels[id] && intervals[id+"80"] && (future || cursor<=(activeData[id]?.origin??Infinity)))
          interval80(id,row?.[1],row?.[5]);
      }
    }
    for (const k of modelKeys) {
      if (!layers.bands[k] && !(eventFocus && k===layers.model)) continue;
      const band=cursorBands?.[k];
      const source=band?.origin_context?.reference_source;
      const previous=episodeData.index.get((reviewTime ?? cursor)-120000)?.bands[k]?.origin_context?.reference_source;
      details.push({label:`رخداد · ${modelNames[k]}`,color:modelColors[k],
        value:finite(band?.lower) && finite(band?.upper)
          ? `${formatMetric(band.lower,series.unit)} – ${formatMetric(band.upper,series.unit)}`
          : band?.classification==="REFERENCE_UNCERTAIN" ? "مرجع نامطمئن" : "بدون باند",
        note:band?.anomaly_reason==="incompatible_weekly_prefix" ? "سطح پیش از تغییر با هفته‌های کافی تطابق ندارد" :
          source ? `${previous && previous!==source ? "تغییر مبنا به " : ""}${referenceLabels[source]??source}` : undefined});
    }
    if (!eventFocus && show80 && finite(selected?.lower_80) && finite(selected.upper_80)) {
      details.push({label:"باند بیرونی",value:`${formatMetric(selected.lower_80,series.unit)} – ${formatMetric(selected.upper_80,series.unit)}`});
    }
  }
  const detailStatus = !finite(actual) ? (details.length>1 ? "پیش‌بینی · مشاهده در دسترس نیست" : "داده‌ای برای این زمان ثبت نشده")
    : eventFocus && focusedBand?.classification==="REFERENCE_UNCERTAIN" ? "مرجع رخداد نامطمئن است"
    : selected?.spike_detected ? (selected.spike_direction==="UP" ? "جهش ناگهانی" : "افت ناگهانی")
    : "درصد کنار هر پیش‌بینی: اختلاف با مقدار واقعی";

  return (
    <div className="formula-v3-analysis">
      {sid && !frozenMode && <div className="compare-bar" dir="rtl">
        <strong>نمای نمودار</strong>
        <button type="button" onClick={()=>layout("compare")}>مقایسه چهار مدل</button>
        <button type="button" onClick={()=>layout("forecast80")}>پیش‌بینی با باند ۸۰٪</button>
        <button type="button" onClick={()=>layout("actual")}>فقط واقعی</button>
        <button type="button" onClick={()=>layout("off")}>خاموش کردن همه</button>
        {!eventFocus && <label>تاریخچهٔ درخت‌ها <select value={treeSource} onChange={e=>setTreeSource(e.target.value)}>
          <option value="auto">زنده، سپس بازپخش و Holdout</option>
          <option value="issued">تاریخچهٔ یک‌گام ثبت‌شده + افق زنده</option>
          <option value="replay">فقط Walk-Forward</option>
        </select></label>}
        <span>باند رخداد هر مدل</span>
        {["LightGBM","CatBoost","Toto","Chronos"].map(name=><button type="button" key={name}
          aria-pressed={eventFocus && layers.model===name.toLowerCase()}
          onClick={()=>{layers.setModel(name.toLowerCase());layout("solo",name.toLowerCase())}}>{name}</button>)}
        {!eventFocus && <label><input type="checkbox" checked={future} onChange={()=>setFuture(v=>!v)}/> ادامه پیش‌بینی مدل‌ها</label>}
        <small>{eventFocus?"مرکز و مرزهای ثبت‌شده پیش از دریافت داده · انتخاب مدل از نوار بالا":"خط آبی مقدار واقعی و خط‌چین آینده پیش‌بینی موقت است. باند رخداد همواره از آرشیو صدور خوانده می‌شود."}</small>
        {!eventFocus && <small dir="rtl">حدود ۵۰٪ و ۸۰٪ هر مدل به پیش‌بینی همان مدل مربوط‌اند. باند رخداد از آرشیو پایش خوانده می‌شود و باند Formula V3 جداست.</small>}
        {!eventFocus && modelKeys.some(k=>layers.bands[k]) && <strong dir="rtl">
          باند رخداد حول مرجع عادی رسم می‌شود و ممکن است از پیش‌بینی زنده فاصله بگیرد. با تغییر مبنا اتصال خط قطع می‌شود.
        </strong>}
        {!eventFocus && treeSource==="replay" && <strong>
          {aiWalkforwardSummary?.event_time?"شبیه‌سازی تاریخچه":"زمان دریافت واقعی"} · LightGBM {aiLightgbmPoints.length} / CatBoost {aiCatboostPoints.length}
          {!aiLightgbmPoints.length && !aiCatboostPoints.length && (aiWalkforwardSummary?.point_count ?
            " · این بازه هدف قابل ارزیابی ندارد" : " · بازپخش این روش برای نسل فعلی هنوز ساخته نشده است")}
        </strong>}
      </div>}
      {sid && !eventFocus && <div style={{display:"flex", flexWrap:"wrap", gap:12, margin:"8px 0"}}>
        {families.map(({id,label,color})=>{
          const item = activeData?.[id];
          const info = item?.info;
          const selectedRow = foundationIndex.get(id)?.get(cursor ?? selected?.timestamp_ms ?? (item?.origin??0)+120000);
          return <div key={id} style={{borderLeft:"3px solid "+color,padding:"6px 12px",fontSize:12, flex:"1 1 320px"}}>
            <label><input type="checkbox" disabled={eventFocus} checked={!eventFocus && !!visibleModels[id]} onChange={()=>setVisibleModels(v=>({...v,[id]:!v[id]}))}/> <b>{label}</b></label>
            {["50","80"].map(b=><label key={b} style={{marginLeft:10}}><input type="checkbox" disabled={eventFocus || !visibleModels[id]} checked={!!intervals[id+b]} onChange={()=>setIntervals(v=>({...v,[id+b]:!v[id+b]}))}/> {b}%</label>)}
            <div>{item?.status ?? (activeData ? "Unavailable" : "Loading…")} · {info?.trained ? "Head fit "+new Date(info.trained).toLocaleString("en-GB",{timeZone:"Asia/Tehran"})+" Tehran · "+info.selected : item?.status==="ready" ? "Base weights" : "—"}</div>
            {item?.publication_error && <div>SQLite fallback · {item.publication_error}</div>}
            {!!item?.origin && <div>Forecast origin · {formatTime(item.origin)} Tehran</div>}
            {!eventFocus && visibleModels[id] && !!item?.origin && item.points.some(p=>p[0]>(item.origin??0)) &&
              <button type="button" onClick={()=>{
                const origin = item.origin!;
                fitModeRef.current = false;
                setRangePreset("custom");
                mainChartRef.current?.timeScale().setVisibleRange({from:toChartTime(origin-3600000),to:toChartTime(origin+1200000)});
              }}>View forecast · +20m</button>}
            {info?.trained && <small>Validation loss · candidate {info.candidate_loss?.toPrecision(4)} / prior {info.previous_loss?.toPrecision(4)}</small>}
            {!eventFocus && visibleModels[id] && <div className="moment-foundation">
              {selectedRow ? <>{formatTime(selectedRow[0])} · {formatMetric(selectedRow[3],series.unit)} · 80% {formatMetric(selectedRow[1],series.unit)} – {formatMetric(selectedRow[5],series.unit)}
                {selectedRow[6] > 1 && ` · Horizon ${selectedRow[6]*2} min`}</> :
                <span dir="rtl">برای این زمان پیش‌بینی ثبت نشده است.</span>}
            </div>}
          </div>;
        })}
      </div>}
      <div className="formula-v3-analysis-heading">
        <div>
          <strong>{frozenMode ? "FROZEN HISTORICAL V3 · LIVE TEST" : "FORMULA V3 · LIVE WALK-FORWARD"}</strong>
          <span>{modelRows.toLocaleString("en-US")} matched · {drawable.length.toLocaleString("en-US")} {frozenMode ? "test points" : "READY predictions"}</span>
        </div>
        <div className={"formula-v3-analysis-status " + (drawable.length ? "is-ready" : "is-empty")}>{drawable.length ? "MODEL POINTS READY" : "NO READY POINTS"}</div>
      </div>

      {!drawable.length && (
        <div className="formula-v3-analysis-empty">
          <strong>Formula V3 has no READY predictions in this window</strong>
          <span>{series.formula_v3_reason || "The selected source window does not contain enough causal reference, level, or calibration history."}</span>
          {historyRows !== null && <small>Live history context: {historyRows.toLocaleString("en-US")} rows · {historyDays} days</small>}
        </div>
      )}

      <div className="formula-v3-analysis-controls" role="toolbar" aria-label="Formula V3 chart controls">
        <div className="formula-v3-control-group" role="group" aria-label="Time range">
          <span className="formula-v3-control-label">RANGE</span>
          <button type="button" className={rangePreset === "900000" ? "is-active" : ""} aria-pressed={rangePreset === "900000"} title="Show the last 15 minutes" onClick={() => requestOrApplyDuration(15 * 60_000)}>15m</button>
          <button type="button" className={rangePreset === "3600000" ? "is-active" : ""} aria-pressed={rangePreset === "3600000"} title="Show the last hour" onClick={() => requestOrApplyDuration(60 * 60_000)}>1h</button>
          <button type="button" className={rangePreset === "21600000" ? "is-active" : ""} aria-pressed={rangePreset === "21600000"} title="Show the last 6 hours" onClick={() => requestOrApplyDuration(6 * 60 * 60_000)}>6h</button>
          <button type="button" className={rangePreset === "43200000" ? "is-active" : ""} aria-pressed={rangePreset === "43200000"} title="Show the last 12 hours" onClick={() => requestOrApplyDuration(12 * 60 * 60_000)}>12h</button>
          <button type="button" className={rangePreset === "86400000" ? "is-active" : ""} aria-pressed={rangePreset === "86400000"} title="Show the last 24 hours" onClick={() => requestOrApplyDuration(24 * 60 * 60_000)}>24h</button>
          <button type="button" className={rangePreset === "172800000" ? "is-active" : ""} aria-pressed={rangePreset === "172800000"} title="Show the last 2 days" onClick={() => requestOrApplyDuration(2 * 24 * 60 * 60_000)}>2d</button>
          <button type="button" className={rangePreset === "259200000" ? "is-active" : ""} aria-pressed={rangePreset === "259200000"} title="Show the last 3 days" onClick={() => requestOrApplyDuration(3 * 24 * 60 * 60_000)}>3d</button>
          <button type="button" className={rangePreset === "604800000" ? "is-active" : ""} aria-pressed={rangePreset === "604800000"} title="Show the last 7 days" onClick={() => requestOrApplyDuration(7 * 24 * 60 * 60_000)}>7d</button>
          <button type="button" className={rangePreset === "fit" ? "is-active" : ""} aria-pressed={rangePreset === "fit"} title="Fit the complete selected source window in the chart" onClick={() => applyDuration(null)}>Fit window</button>
        </div>

        <div className="formula-v3-control-group" role="group" aria-label="Chart navigation">
          <span className="formula-v3-control-label">NAVIGATE</span>
          <button type="button" onClick={() => panTime(-1)} title="Move the visible time window earlier" aria-label="Pan time window left">←</button>
          <button type="button" onClick={() => panTime(1)} title="Move the visible time window later" aria-label="Pan time window right">→</button>
          {monitored && onNavigateWindow && (
            <>
              <button type="button" onClick={() => onNavigateWindow(-1)} title="Load the previous data-containing source window">Earlier data</button>
              <button type="button" onClick={() => onNavigateWindow(1)} title="Load the next source window">Later data</button>
            </>
          )}
          {monitored && onReturnToLive && (
            <button type="button" onClick={() => {
              fitModeRef.current = true;
              setRangePreset("fit");
              onReturnToLive();
              // In already-live mode, explicitly fit current data and move
              // to the newest timestamp even when no React prop changes.
              mainChartRef.current?.timeScale().fitContent();
            }} title="Return to the latest Collector data and resume live-following">● Live</button>
          )}
          <button type="button" onClick={() => zoomTime(-1)} title="Zoom out in time" aria-label="Zoom out in time">Zoom −</button>
          <button type="button" onClick={() => zoomTime(1)} title="Zoom in in time" aria-label="Zoom in in time">Zoom +</button>
          <button type="button" onClick={fitVerticalScale} title="Fit the vertical scales on both charts">Fit Y</button>
          {hasPreviousRange && <button type="button" onClick={restorePreviousRange} title="Return to the previous time range">Back</button>}
        </div>

        <div className="formula-v3-control-group" role="group" aria-label="Chart display options">
          <span className="formula-v3-control-label">DISPLAY</span>
          {sid && <button type="button" className={eventFocus ? "is-active" : ""} aria-pressed={eventFocus}
            onClick={()=>layout(eventFocus?"compare":"solo")}>{eventFocus ? "بازگشت به مقایسه مدل‌ها" : "تمرکز روی رخدادها"}</button>}
          <button type="button" className={logScale ? "is-active" : ""} aria-pressed={logScale} disabled={!canUseLogScale} title={canUseLogScale ? "Logarithmic Y scale · equal percentage changes use equal vertical distance" : "Log scale requires positive plotted values"} onClick={toggleLogScale}>Log Y</button>
          <button type="button" className={selectRangeMode ? "is-active" : ""} aria-pressed={selectRangeMode} title="Select a time range by dragging across the main chart" onClick={() => { setSelectRangeMode((value) => !value); cancelRangeSelection(); }}>
            {selectRangeMode ? "Cancel selection" : "Select range"}
          </button>
        </div>

        <span className="formula-v3-analysis-hint">
          {selectRangeMode
            ? "Selection mode · drag across the main chart to zoom into a time window"
            : "Drag to pan · mouse wheel or Zoom +/− to zoom · Earlier/Later loads older windows · Live returns to the newest data · charts share time and crosshair"}
        </span>
      </div>

      {!eventFocus && <div className="formula-v3-chart-legend" aria-label="Chart series visibility">
        <button type="button" aria-label="Toggle observed series" title="Observed · blue line" aria-pressed={showObserved} onClick={() => setShowObserved((value) => !value)}><i className="observed" />Observed</button>
        <button type="button" aria-label="Toggle Formula V3 expected series" title="Formula V3 expected · purple dashed line" aria-pressed={showExpected} onClick={() => setShowExpected((value) => !value)}><i className="expected" />Expected</button>
        <button type="button" aria-label="Toggle LightGBM forecast and Z-Score" title="LightGBM · toggle its forecast and Z-Score" aria-pressed={showAiLightgbm} onClick={() => setShowAiLightgbm((value) => !value)}><i style={{ background: "#0891b2" }} />LightGBM</button>
        <button type="button" aria-label="Toggle CatBoost forecast and Z-Score" title="CatBoost · toggle its forecast and Z-Score" aria-pressed={showAiCatboost} onClick={() => setShowAiCatboost((value) => !value)}><i style={{ background: "#d97706" }} />CatBoost</button>
        <span className="formula-v3-ai-bound-group" aria-label="Independent LightGBM band controls"><b>LG</b>
          <button type="button" aria-pressed={showAiLightgbmLower50} title="Toggle LightGBM lower 50% bound" onClick={() => setShowAiLightgbmLower50((v) => !v)}>L50</button>
          <button type="button" aria-pressed={showAiLightgbmUpper50} title="Toggle LightGBM upper 50% bound" onClick={() => setShowAiLightgbmUpper50((v) => !v)}>U50</button>
          <button type="button" aria-pressed={showAiLightgbmLower80} title="Toggle LightGBM lower 80% bound" onClick={() => setShowAiLightgbmLower80((v) => !v)}>L80</button>
          <button type="button" aria-pressed={showAiLightgbmUpper80} title="Toggle LightGBM upper 80% bound" onClick={() => setShowAiLightgbmUpper80((v) => !v)}>U80</button>
        </span>
        <span className="formula-v3-ai-bound-group" aria-label="Independent CatBoost band controls"><b>CB</b>
          <button type="button" aria-pressed={showAiCatboostLower50} title="Toggle CatBoost lower 50% bound" onClick={() => setShowAiCatboostLower50((v) => !v)}>L50</button>
          <button type="button" aria-pressed={showAiCatboostUpper50} title="Toggle CatBoost upper 50% bound" onClick={() => setShowAiCatboostUpper50((v) => !v)}>U50</button>
          <button type="button" aria-pressed={showAiCatboostLower80} title="Toggle CatBoost lower 80% bound" onClick={() => setShowAiCatboostLower80((v) => !v)}>L80</button>
          <button type="button" aria-pressed={showAiCatboostUpper80} title="Toggle CatBoost upper 80% bound" onClick={() => setShowAiCatboostUpper80((v) => !v)}>U80</button>
        </span>
        {!historical && <>
        <span className="formula-v3-spike-legend">Future: LG {Number(series.ai_future_points_by_model?.lightgbm || 0)} · CB {Number(series.ai_future_points_by_model?.catboost || 0)} points</span>
        <span className="formula-v3-spike-legend" title="Difference between latest eligible Collector V4 timestamp and the last timestamp processed by the AI worker">
          AI worker lag: {typeof series.ai_worker_lag_ms === "number" ? `${Math.round(series.ai_worker_lag_ms / 1000)}s` : "—"}
          {typeof series.ai_worker_lag_slots === "number" && series.ai_worker_lag_slots > 0 ? ` · ${series.ai_worker_lag_slots} slots` : ""}
        </span>
        {series.ai_live_preview_used && <span className="formula-v3-spike-legend" title="Read-only projection from the latest observation. The saved forecast may differ.">LIVE PREVIEW · provisional</span>}
        {!series.ai_live_preview_used && series.ai_live_preview_reason && <span className="formula-v3-spike-legend" title={String(series.ai_live_preview_reason)}>{series.ai_live_preview_reason==="source_stale" ? "Source stale · forecasts paused" : "AI preview unavailable · inspect worker/model status"}</span>}
        </>}
        {hasUnscoredTrainingHistory && (
          <small style={{ flexBasis: "100%", color: "var(--muted)", fontSize: 10 }}>
            First available historical prediction: {formatTime(firstAiHistoryTimestamp as number)} IRAN. Warm-up, source gaps and receipt policy can limit coverage.
          </small>
        )}
        <button type="button" aria-pressed={show50} title="Show or hide the calibrated 50% band" onClick={() => setShow50((value) => !value)}><i className="band50" />Formula V3 · 50% band</button>
        <button type="button" aria-pressed={show80} title="Show or hide the outer empirical band" onClick={() => setShow80((value) => !value)}><i className="band80" />Formula V3 · Outer band</button>
        <button type="button" aria-pressed={showZ} title="Show or hide the lower Z-Score chart" onClick={() => setShowZ((value) => !value)}><i className="zscore" />Z-Score</button>
        {sid && <button type="button" aria-pressed={showImpulses} onClick={()=>setShowImpulses(v=>!v)}>Formula V3 · impulse markers</button>}
        {monitored && frozenMode && <span className="formula-v3-spike-legend">Up-spike / down-drop markers</span>}
      </div>}

      {review}
      {hint}
      <div className="formula-v3-main-wrapper moment-plot" tabIndex={0} role="group" aria-label="بررسی زمان روی نمودار با کلیدهای جهت"
        onPointerDownCapture={e=>e.currentTarget.focus({preventScroll:true})}
        onKeyDown={event=>keys(event,mainChartRef.current)}>
        <div className="formula-v3-chart-main" ref={mainContainerRef} role="img" aria-label="Main time-series chart with observed values, expected values and calibrated prediction bands" />
        {!selectRangeMode && cursor!=null && position && <>
          {pinned && <div className="moment-pin" style={{left:position.x}}/>}
          <MomentCard time={cursor} pinned={pinned} right={position.right} rows={details} status={detailStatus}/>
        </>}
        {selectRangeMode && (
          <div
            className="formula-v3-range-select-layer"
            role="application"
            aria-label="Drag to select a time range on the Formula V3 chart"
            onPointerDown={beginRangeSelection}
            onPointerMove={updateRangeSelection}
            onPointerUp={finishRangeSelection}
            onPointerCancel={cancelRangeSelection}
          >
            {brush && (
              <div
                className="formula-v3-range-select-rect"
                style={{
                  left: Math.min(brush.startX, brush.currentX),
                  width: Math.max(1, Math.abs(brush.currentX - brush.startX)),
                }}
              />
            )}
            <span>Drag across the plot to zoom into the selected time range</span>
          </div>
        )}
      </div>
      {sid && legend.length>0 && <div className="model-key" dir="rtl" aria-label="راهنمای خطوط نمودار">
        {legend.map(entry=><span key={entry.label}>
          <i style={{borderTop:`3px ${"dash" in entry ? entry.dash : "solid"} ${entry.color}`}}/>
          <bdi>{entry.label}</bdi>
          {cursor!=null && "value" in entry && <bdi dir="ltr">{finite(entry.value) ? formatMetric(entry.value,series.unit) : "—"}</bdi>}
        </span>)}
        <small>{cursor!=null ? `${formatTime(cursor)} · — یعنی مقدار در دسترس نیست` : "برای دیدن مقادیر، نشانگر را روی نمودار ببرید"}</small>
      </div>}
      {showZ && (
        <>
          <div className="formula-v3-z-heading">
            <strong>{monitored ? "BASELINE Z-SCORE + SHORT-TERM IMPULSE" : "WALK-FORWARD Z-SCORE"}</strong>
            <span>Purple · Formula V3 Z  |  Cyan · LightGBM Z  |  Amber · CatBoost Z  |  Orange · short-term impulse</span>
          </div>
          <div className="formula-v3-z-legend" aria-label="Z-score reference limits">
            <span><i className="z-m50" /> ±m50 · calibrated 50%</span>
            <span><i className="z-m80" /> ±effective m80 · outer band</span>
            <span><i className="z-guardrail" /> {monitored ? "±3 · Baseline Z guardrail / impulse threshold" : "±3σ · guardrail only"}</span>
            <span><i className="z-center" /> 0 · expected level</span>
            <span><i style={{ background: "#0891b2" }} /> LightGBM Z</span>
            <span><i style={{ background: "#d97706" }} /> CatBoost Z</span>
            {monitored && <span><i className="z-spike" /> Short-term impulse · ±3 local threshold</span>}
          </div>
        </>
      )}
      <div className="moment-plot" style={{display:showZ?"block":"none"}} tabIndex={0} role="group" aria-label="بررسی امتیاز Z"
        onPointerDownCapture={e=>e.currentTarget.focus({preventScroll:true})}
        onKeyDown={event=>keys(event,zChartRef.current)}>
        <div className="formula-v3-chart-z" ref={zContainerRef} role="img" aria-label="Z-Score time-series chart with calibrated m50 and m80 limits and plus or minus three sigma guardrails" />
        {showZ && cursor!=null && position && <MomentCard time={cursor} pinned={pinned} right={position.right} rows={[
          {label:"Z · Formula V3",color:"#7c3aed",value:formatNumber(selected?.z)},
          {label:"Z · LightGBM",color:"#0891b2",value:formatNumber(hovered?.aiLightgbm?.z)},
          {label:"Z · CatBoost",color:"#d97706",value:formatNumber(hovered?.aiCatboost?.z)},
          ...(sid ? [{label:"تغییر کوتاه‌مدت",color:"#f97316",value:formatNumber(selected?.spike_score)}] : []),
        ]}/>}
      </div>

      <details className="moment-more">
      <summary dir="rtl">جزئیات فنی، باندها و کالیبراسیون · <bdi>{cursor!=null ? formatTime(cursor) : "آخرین نمونه"}</bdi></summary>
      <section className="formula-v3-crosshair-tooltip">
        <div className="formula-v3-crosshair-time">
          <strong>{cursor!=null || selected ? formatTime(cursor ?? selected!.timestamp_ms) + " IRAN" : "No observation"}</strong>
          <span>{selected?.status || "UNKNOWN"} · {latestDirection}</span>
        </div>
        <div><span>OBSERVED</span><strong>{formatMetric(selectedActual, series.unit)}</strong></div>
        <div><span>EXPECTED</span><strong>{formatMetric(selected?.expected, series.unit)}</strong></div>
        <div><span>50% BAND</span><strong>{formatMetric(selected?.lower_50, series.unit)} — {formatMetric(selected?.upper_50, series.unit)}</strong></div>
        <div><span>OUTER BAND</span><strong>{formatMetric(selected?.lower_80, series.unit)} — {formatMetric(selected?.upper_80, series.unit)}</strong></div>
        <div><span>BASELINE Z-SCORE</span><strong>{formatNumber(selected?.z)}σ</strong></div>
        <div><span>LIGHTGBM · EXPECTED</span><strong>{formatMetric(selected?.timestamp_ms ? aiLightgbmByTime.get(selected.timestamp_ms)?.expected : null, series.unit)}</strong></div>
        <div><span>LIGHTGBM · 50% BAND</span><strong>{formatMetric(selected?.timestamp_ms ? aiLightgbmByTime.get(selected.timestamp_ms)?.lower_50 : null, series.unit)} — {formatMetric(selected?.timestamp_ms ? aiLightgbmByTime.get(selected.timestamp_ms)?.upper_50 : null, series.unit)}</strong></div>
        <div><span>LIGHTGBM · 80% BAND</span><strong>{formatMetric(selected?.timestamp_ms ? aiLightgbmByTime.get(selected.timestamp_ms)?.lower_80 : null, series.unit)} — {formatMetric(selected?.timestamp_ms ? aiLightgbmByTime.get(selected.timestamp_ms)?.upper_80 : null, series.unit)}</strong></div>
        <div><span>LIGHTGBM · Z / RIVER Δ</span><strong>{formatNumber(selected?.timestamp_ms ? aiLightgbmByTime.get(selected.timestamp_ms)?.z : null)}σ / {riverDeltaLabel(selected?.timestamp_ms ? aiLightgbmByTime.get(selected.timestamp_ms) : undefined)}</strong></div>
        <div><span>CATBOOST · EXPECTED</span><strong>{formatMetric(selected?.timestamp_ms ? aiCatboostByTime.get(selected.timestamp_ms)?.expected : null, series.unit)}</strong></div>
        <div><span>CATBOOST · 50% BAND</span><strong>{formatMetric(selected?.timestamp_ms ? aiCatboostByTime.get(selected.timestamp_ms)?.lower_50 : null, series.unit)} — {formatMetric(selected?.timestamp_ms ? aiCatboostByTime.get(selected.timestamp_ms)?.upper_50 : null, series.unit)}</strong></div>
        <div><span>CATBOOST · 80% BAND</span><strong>{formatMetric(selected?.timestamp_ms ? aiCatboostByTime.get(selected.timestamp_ms)?.lower_80 : null, series.unit)} — {formatMetric(selected?.timestamp_ms ? aiCatboostByTime.get(selected.timestamp_ms)?.upper_80 : null, series.unit)}</strong></div>
        <div><span>CATBOOST · Z / RIVER Δ</span><strong>{formatNumber(selected?.timestamp_ms ? aiCatboostByTime.get(selected.timestamp_ms)?.z : null)}σ / {riverDeltaLabel(selected?.timestamp_ms ? aiCatboostByTime.get(selected.timestamp_ms) : undefined)}</strong></div>
        {monitored && <>
          <div><span>SHORT-TERM IMPULSE</span><strong>{formatNumber(selected?.spike_score)} local σ</strong></div>
          <div><span>SHORT-TERM EVENT</span><strong>{!finite(selectedActual) || selected?.spike_detected == null ? "—" : selected.spike_detected
            ? (selected.spike_direction === "UP" ? "UPWARD SPIKE" : "SUDDEN DROP")
            : "NO SPIKE DETECTED"}</strong></div>
          <div><span>2-MINUTE CHANGE</span><strong>{finite(selected?.spike_step_log1p) ? formatPercent(Math.expm1(selected?.spike_step_log1p as number) * 100) : "—"}</strong></div>
          <div><span>EXCESS VS RECENT TREND</span><strong>{finite(selected?.spike_deviation_log1p) ? formatPercent(Math.expm1(selected?.spike_deviation_log1p as number) * 100) : "—"}</strong></div>
        </>}
        <div><span>Z VS CALIBRATED LIMITS</span><strong>{selectedZBandStatus}</strong></div>
        <div><span>BASE · LOG1P</span><strong>{formatNumber(selected?.base)}</strong></div>
        <div><span>LEVEL · LOG1P</span><strong>{formatNumber(selected?.level)}</strong></div>
        <div><span>RESIDUAL · LOG1P</span><strong>{formatNumber(selected?.residual)}</strong></div>
        <div><span>SIGMA · LOG1P</span><strong>{formatNumber(selected?.sigma)}</strong></div>
        <div><span>m50 / effective m80</span><strong>{formatNumber(selected?.m50)} / {formatNumber(selected?.m80)}</strong></div>
        <div><span>REFERENCES / WEEKS</span><strong>{selected?.reference_count ?? "—"}/6 · {selected?.reference_week_count ?? "—"}/6</strong></div>
        <div><span>LEVEL SAMPLES</span><strong>{selected?.level_sample_count ?? "—"}</strong></div>
        <div><span>CALIBRATION N</span><strong>{selected?.calibration_sample_count ?? "—"}</strong></div>
        <div><span>LAST-WEEK ACTUAL</span><strong>{formatMetric(selected?.benchmark_last_week, series.unit)}</strong></div>
      </section>
      </details>

      <>
          <section className="formula-v3-validation" aria-label={"Walk-forward accuracy evidence for " + series.label}>
            <div className="formula-v3-validation-heading">
              <div><strong>WALK-FORWARD VALIDATION</strong><span>READY predictions compared with actual samples at the same timestamps</span></div>
              <b>{matchedCount.toLocaleString("en-US")} samples</b>
            </div>
            <div className="formula-v3-validation-grid">
              <div><span>MAE · ACTUAL UNITS</span><strong>{formatMetric(mae, series.unit)}</strong></div>
              <div><span>RMSE · ACTUAL UNITS</span><strong>{formatMetric(rmse, series.unit)}</strong></div>
              <div><span>WAPE · RELATIVE ERROR</span><strong>{formatPercent(wape)}</strong></div>
              <div><span>VS LAST WEEK · ERROR CHANGE</span><strong>{formatPercent(benchmarkImprovement)}</strong><small>{benchmarkSamples.toLocaleString("en-US")} paired samples · Formula WAPE {formatPercent(formulaBenchmarkWape)} vs prior-week WAPE {formatPercent(benchmarkWape)}</small></div>
              <div><span>BIAS · EXPECTED − ACTUAL</span><strong>{formatPercent(bias)}</strong></div>
              <div><span>INSIDE 50% BAND</span><strong>{formatPercent(coverage50)}</strong><small>{samples50.toLocaleString("en-US")} valid intervals · target 50%</small></div>
              <div><span>INSIDE OUTER BAND</span><strong>{formatPercent(coverage80)}</strong><small>{samples80.toLocaleString("en-US")} valid intervals · observed coverage, not a fixed nominal target</small></div>
              <div><span>Z RECOMPUTE CONSISTENCY</span><strong>{zRecomputeLabel}</strong><small>{zRecomputeMismatches.toLocaleString("en-US")} mismatch(es) · from Actual, Expected log1p and Sigma</small></div>
              <div><span>RAW ↔ Z OUTER-BAND PARITY</span><strong>{zBand80ParityLabel}</strong><small>{zBand80ParityMismatches.toLocaleString("en-US")} mismatch(es) · raw interval versus |Z| ≤ effective m80</small></div>
              <div><span>MEDIAN Z</span><strong>{formatNumber(zMedian)}σ</strong></div>
              <div><span>P95 ABSOLUTE Z</span><strong>{formatNumber(absZ95)}σ</strong></div>
              <div><span>OUTSIDE OUTER BAND · ABOVE / BELOW</span><strong>{outsideAbove} / {outsideBelow}</strong></div>
              {monitored && <div><span>SHORT-TERM IMPULSES · UP / DOWN</span><strong>{spikeDetectedCount} · {spikeUpCount} / {spikeDownCount}</strong><small>Past-only local impulse detector · max |score| {formatNumber(maxAbsSpikeScore)}σ</small></div>}
            </div>
          </section>

          {!frozenMode && monitored && (
            <section className="formula-v3-validation" aria-label={"Walk-forward historical AI accuracy for " + series.label}>
              <div className="formula-v3-validation-heading">
                <div>
                  <strong>WALK-FORWARD · {aiWalkforwardSummary?.event_time ? "EVENT-TIME SIMULATION" : "RECEIPT-TIME"} · SELECTED WINDOW</strong>
                  <span>{aiWalkforwardSummary?.event_time ? "Imported observations assumed available in timestamp order." : "Only observations available at each simulated issue time."} Live and holdout metrics are kept separate.</span>
                </div>
                <b>{Number(aiWalkforwardSummary?.point_count || 0).toLocaleString("en-US")} model-points · {formatPercent(aiWalkforwardSummary?.coverage_pct??null)} replay segment coverage</b>
              </div>
              <div className="formula-v3-ai-performance-grid">
                {(["lightgbm", "catboost"] as const).map((model) => {
                  const metric = aiWalkforwardMetrics?.[model];
                  const title = model === "lightgbm" ? "LIGHTGBM · WALK-FORWARD" : "CATBOOST · WALK-FORWARD";
                  const color = model === "lightgbm" ? "#0891b2" : "#d97706";
                  const improvement = typeof metric?.improvement_vs_naive_wape_pct === "number"
                    ? metric.improvement_vs_naive_wape_pct : null;
                  return <div className="formula-v3-ai-performance-card" key={"wf-" + model}>
                    <div className="formula-v3-ai-performance-title"><i style={{ background: color }} /><strong>{title}</strong><span>{Number(metric?.n || 0).toLocaleString("en-US")} samples</span></div>
                    <div className="formula-v3-ai-performance-values">
                      <div><span>MAE</span><strong>{formatMetric(metric?.mae_actual, series.unit)}</strong></div>
                      <div><span>WAPE</span><strong>{formatPercent(metric?.wape_pct ?? null)}</strong></div>
                      <div><span>NAIVE WAPE</span><strong>{formatPercent(metric?.naive_wape_pct ?? null)}</strong></div>
                      <div><span>VS NAIVE</span><strong>{improvement === null ? "—" : `${improvement > 0 ? "+" : ""}${improvement.toFixed(1)}%`}</strong></div>
                      <div><span>SELECTED COVERAGE</span><strong>{formatPercent(metric?.coverage_pct ?? null)}</strong></div>
                      <div><span>WITHIN ±5%</span><strong>{formatPercent(metric?.success_rate_5pct ?? null)}</strong></div>
                      <div><span>WITHIN ±10%</span><strong>{formatPercent(metric?.success_rate_10pct ?? null)}</strong></div>
                      <div><span>50% COVERAGE</span><strong>{formatPercent(typeof metric?.coverage_50 === "number" ? metric.coverage_50 * 100 : null)}</strong></div>
                      <div><span>80% COVERAGE</span><strong>{formatPercent(typeof metric?.coverage_80 === "number" ? metric.coverage_80 * 100 : null)}</strong></div>
                    </div>
                    <small className="formula-v3-ai-performance-updated">
                      {metric?.n ? `${formatTime(metric.first_timestamp_ms)} — ${formatTime(metric.last_timestamp_ms)} IRAN · ${Number(metric.river_updated || 0).toLocaleString("en-US")} River updates · ${Number(metric.impulse_excluded || 0).toLocaleString("en-US")} impulse exclusions` : "No walk-forward replay points in this selected window"}
                    </small>
                  </div>;
                })}
              </div>
              {series.ai_forecast_status==="ai_unavailable" ? <small role="alert" dir="rtl">دریافت تاریخچهٔ مدل‌ها ناموفق بود. وضعیت سرویس را در مرکز مدل‌ها بررسی کنید.</small> :
                !aiWalkforwardSummary?.point_count ? <small className="formula-v3-calibration-note" dir="rtl">
                  برای این روش و نسخهٔ مدل هنوز هدفی ثبت نشده است. وضعیت اجرا، مدت آماده‌سازی و دریافت‌های حذف‌شده را در مرکز مدل‌ها ببینید.
                </small> : !aiWalkforwardMetrics?.lightgbm?.n && !aiWalkforwardMetrics?.catboost?.n && <small dir="rtl">
                  این بازه هدف معتبری ندارد. محدودهٔ ثبت‌شده: {formatTime(aiWalkforwardSummary.first_timestamp_ms)} تا {formatTime(aiWalkforwardSummary.last_timestamp_ms)} تهران
                </small>}
              <small className="formula-v3-calibration-note">VS NAIVE compares each model with a persistence forecast (the last observed value). Positive improvement means lower WAPE than the naive baseline; negative values mean the AI model did not beat it. This is measured evidence, not a guaranteed accuracy score.</small>
            </section>
          )}

          {!frozenMode && monitored && (
            <section className="formula-v3-validation" aria-label={"Persisted AI model performance for " + series.label}>
              <div className="formula-v3-validation-heading">
                <div><strong>AI MODEL PERFORMANCE · LIVE SETTLED RECORDS</strong><span>Persistent SQLite forecast ledger · rolling 7-day statistics · refreshed after every settled observation. Only forecasts stored before their actual values are included.</span></div>
                <b>{((aiModelMetrics?.lightgbm?.n || 0) + (aiModelMetrics?.catboost?.n || 0)).toLocaleString("en-US")} settled model-samples</b>
              </div>
              <div className="formula-v3-ai-performance-grid">
                {(["lightgbm", "catboost"] as const).map((model) => {
                  const metric = aiModelMetrics?.[model];
                  const title = model === "lightgbm" ? "LIGHTGBM" : "CATBOOST";
                  const color = model === "lightgbm" ? "#0891b2" : "#d97706";
                  return <div className="formula-v3-ai-performance-card" key={model}>
                    <div className="formula-v3-ai-performance-title"><i style={{ background: color }} /><strong>{title}</strong><span>{Number(metric?.n || 0).toLocaleString("en-US")} settled</span></div>
                    <div className="formula-v3-ai-performance-values">
                      <div><span>MAE</span><strong>{formatMetric(metric?.mae_actual, series.unit)}</strong></div>
                      <div><span>WAPE</span><strong>{formatPercent(metric?.wape_pct ?? null)}</strong></div>
                      <div><span>WITHIN ±5%</span><strong>{formatPercent(metric?.success_rate_5pct ?? null)}</strong></div>
                      <div><span>WITHIN ±10%</span><strong>{formatPercent(metric?.success_rate_10pct ?? null)}</strong></div>
                      <div><span>50% COVERAGE</span><strong>{formatPercent(typeof metric?.coverage_50 === "number" ? metric.coverage_50 * 100 : null)}</strong></div>
                      <div><span>80% COVERAGE</span><strong>{formatPercent(typeof metric?.coverage_80 === "number" ? metric.coverage_80 * 100 : null)}</strong></div>
                      <div><span>PINBALL</span><strong>{formatNumber(metric?.mean_pinball_loss ?? null)}</strong></div>
                      <div><span>RIVER UPDATES</span><strong>{Number(metric?.river_updates || 0).toLocaleString("en-US")}</strong></div>
                    </div>
                    <small className="formula-v3-ai-performance-updated">Last settled: {metric?.last_settled_at_ms ? formatTime(metric.last_settled_at_ms) + " IRAN" : "waiting for first settled forecast"}</small>
                  </div>;
                })}
              </div>
              <small className="formula-v3-calibration-note">±5% / ±10% are observed hit rates against actual values, not a generic AI accuracy guarantee. Coverage is measured from the stored model-specific prediction intervals. Historical holdout replay is reported separately and is not mixed into these live statistics.</small>
            </section>
          )}

          <section className="formula-v3-calibration-diagnostics">
            <div className="formula-v3-calibration-heading">
              <div><strong>CALIBRATION DIAGNOSTICS</strong><span>Temporal slices reveal whether misses are persistent, directional, or concentrated in one part of the window</span></div>
              <small>Read-only · no band or model adjustment</small>
            </div>
            <div className="formula-v3-calibration-grid">
              <div><span>MEDIAN m50</span><strong>{formatNumber(medianM50)}</strong><small>Prior 14-day |Z| quantile</small></div>
              <div><span>MEDIAN EFFECTIVE m80</span><strong>{formatNumber(medianM80)}</strong><small>Prior 14-day q80 × {outerBandMultiplier.toFixed(2)}</small></div>
              <div><span>MEDIAN SIGMA</span><strong>{formatNumber(medianSigma)}</strong><small>Log1p scale</small></div>
              <div><span>MEDIAN |Z|</span><strong>{formatNumber(medianAbsZ)}</strong><small>Absolute model deviation</small></div>
            </div>
            <div className="formula-v3-slice-table">
              <div className="formula-v3-slice-row is-header"><span>TIME SLICE</span><span>READY</span><span>50% COVERAGE</span><span>OUTER COVERAGE</span><span>BIAS</span><span>MEDIAN Z</span></div>
              {segments.map((segment) => (
                <div className="formula-v3-slice-row" key={segment.label}>
                  <span>{segment.label}<small>{formatTime(segment.from)} — {formatTime(segment.to)}</small></span>
                  <span>{segment.count}</span>
                  <span>{formatPercent(segment.coverage50)}</span>
                  <span>{formatPercent(segment.coverage80)}</span>
                  <span>{formatPercent(segment.bias)}</span>
                  <span>{formatNumber(segment.medianZ)}σ</span>
                </div>
              ))}
            </div>
            <small className="formula-v3-calibration-note">m50 and the base q80 are computed only from strictly prior calibration samples. The outer interval applies the configured per-series multiplier to q80; source observations, Expected, Sigma, raw Z, the 50% band and readiness gates are unchanged.</small>
          </section>
      </>

      <div className="formula-v3-history-meta">
        <span>History source: <b>Collector V4 Hot/Cold SQLite</b></span>
        <span>Live causal context: <b>{historyDays} days</b></span>
        <span>Live history rows: <b>{historyRows === null ? "—" : historyRows.toLocaleString("en-US")}</b></span>
        <span>Cache: <b>{cacheHit ? "HIT · diagnostics restored" : "RECOMPUTED"}</b></span>
        {typeof diagnostics.cache_model_revision === "number" && <span>Model revision: <b>r{diagnostics.cache_model_revision}</b></span>}
        {typeof diagnostics.formula_config_sha256 === "string" && <span>Config fingerprint: <b>{diagnostics.formula_config_sha256.slice(0, 12)}</b></span>}
        <span>Dashboard source: <b>current Collector V4 recomputation · saved artifacts excluded</b></span>
        {offlineBuild?.window_start && offlineBuild?.window_end && (
          <span>Offline build window: <b>{offlineBuild.window_start} — {offlineBuild.window_end}</b></span>
        )}
        {typeof offlineBuild?.observed_slots === "number" && (
          <span>Offline READY: <b>{Number(offlineBuild.ready_slots || 0).toLocaleString("en-US")}/{offlineBuild.observed_slots.toLocaleString("en-US")}</b></span>
        )}
        {typeof diagnostics.reference_count_median === "number" && <span>Reference median: <b>{Number(diagnostics.reference_count_median).toFixed(1)}/6</b></span>}
        {typeof diagnostics.level_sample_count_median === "number" && <span>Level median: <b>{Number(diagnostics.level_sample_count_median).toFixed(1)}</b></span>}
        {typeof diagnostics.calibration_sample_count_median === "number" && <span>Calibration median: <b>{Number(diagnostics.calibration_sample_count_median).toFixed(1)}</b></span>}
        <span>Outer-band coefficient: <b>{outerBandMultiplier.toFixed(2)}×</b></span>
        {typeof diagnostics.reference_compute_seconds === "number" && <span>Reference compute: <b>{Number(diagnostics.reference_compute_seconds).toFixed(2)}s</b></span>}
      </div>

      <div className="formula-v3-how-it-works">
        <strong>HOW FORMULA V3 BUILDS EACH POINT</strong>
        <span>1 · Weekly Base = median of up to six matching weeks at this exact Tehran weekday and minute.</span>
        <span>2 · Sigma = max(1.4826 × MAD of those references, 0.07), in log1p space.</span>
        <span>3 · Adaptive Level = median of accepted causal residuals. Active series profile: {levelProfileText}. Expected = Base + Level.</span>
        <span>4 · Z = (log1p(Actual) − Expected in log1p space) ÷ Sigma. Base m50/q80 use strictly prior 14-day |Z|; only the outer q80 is widened per Series.</span>
        <span>5 · READY requires at least 95% of eligible calibration samples. Missing or gapped source points are not filled.</span>
      </div>
      <small className="formula-v3-analysis-foot">LightGBM and CatBoost are independent forecast outputs; each uses its own River residual correction. River is an online correction layer, not a third standalone absolute-value predictor. Solid lines are settled predictions; dashed lines are the rolling 10-step future. Each horizon has its own calibration once enough raw forecasts settle.</small>
    </div>
  );
}
