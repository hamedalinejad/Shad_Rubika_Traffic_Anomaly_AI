/** Dashboard payloads. Server diagnostics are optional during startup. */
import type { AIModelMetric } from "../FormulaV3AnalysisChart";
import type { Sample } from "../EpisodeReview";
import type { AIModelPoint, FormulaV3Point, FormulaV3BuildMetrics } from "../SourceDashboardPage";
type Fields = Record<string, string | number | boolean | null>;
type Stats = Record<string, number | null>;
export type WalkMetrics = Record<string, Record<string, number>>;
export type FormulaMeta = Record<string, unknown> & { diagnostics?: Stats; reason?: string };
export type Audit = Record<string, unknown> & {
  timestamp_offset_ms?: Stats; source_cadence?: Stats; ingest_lag_seconds_at_collection?: Stats;
  rows_excluded_by_reason?: Stats;
};
export type FormulaItem = {
  points?: FormulaV3Point[];
  historical_artifact_points?: FormulaV3Point[];
  historical_artifact_source?: string;
  historical_artifact_id?: string;
  historical_build_metrics?: FormulaV3BuildMetrics;
  frozen_reference_points?: FormulaV3Point[];
  frozen_reference_meta?: FormulaMeta;
  status?: string;
  source?: string;
  reason?: string;
  baseline_id?: string;
  formula_v3?: FormulaMeta;
  live_formula_v3?: FormulaMeta;
  build_metrics?: FormulaV3BuildMetrics;
};
export type AIItem = {
  status?: string;
  models?: Record<string, AIModelPoint[]>;
  future_horizon_points?: number;
  future_points_by_model?: Record<string, number>;
  source_latest_timestamp_ms?: number;
  source_latest_slot_timestamp_ms?: number;
  generated_at_ms?: number;
  worker_latest_timestamp_ms?: number;
  worker_lag_ms?: number;
  worker_lag_slots?: number;
  worker_status_timestamp_ms?: number;
  live_preview_used?: boolean;
  live_preview_reason?: string;
  live_preview_generated_at_ms?: number;
  walkforward_metrics?: WalkMetrics;
  walkforward_summary?: Record<string, number>;
};
type ModelMetric = AIModelMetric & { series_id: string; model_key: string; selection_n?:number };
type Model = {
  calibration_scope?: string;
  holdout_by_horizon_steps?: Record<string,{n:number; wape_pct:number|null; persistence_wape_pct:number|null; coverage_80:number}>;
  skipped_gap_targets?: number; feature_coverage_pct?: number; decision?: string;
  promotion_comparison?: {fresh_targets?:number; reason?:string};
  source_rows?: number; feature_rows?: number; selection_mean_pinball_loss?: number;
  training_cutoff_timestamp_ms?: number; holdout_start_timestamp_ms?: number; holdout_end_timestamp_ms?: number;
  model_file?: string;
  training_rows?: number; validation_rows?: number; calibration_rows?: number; holdout_rows?: number;
  model_version?: number; feature_version?: number; metrics?: Stats; feature_count?: number;
};
type Report = {
  status?: string; model_generation_id?: string; graph_names?: Record<string, string>;
  series?: { series_id: string; graph_name?: string; status?: string; feature_version?: number; winner_by_selection_pinball?: string;
    training_diagnostics?: {feature_matrix?: {weekly_missing?: Stats}};
    holdout_comparison?: { leaders: string[]; selected_excess_loss: number; mean_pinball_loss: Record<string,number> };
    models?: Record<string, Model> }[];
  trained_at_ms?: number; model_version?: number; feature_version?: number;
};
type Signal = {
  missing_recent_slots?:number; latest_missing_slot_ms?:number|null;
  status?: string; candidate_forecasts_settled?: number; river_updates_this_cycle?: number;
  impulse_samples_excluded?: number; forecast_horizon_points?: number;
  active_model?: string; river_model_cards?: Record<string, Record<string, unknown>>; adaptation?: Fields;
  river_updates_by_model_this_cycle?: Stats; latest_timestamp_ms?: number;
  impulse_diagnostics?: {river_eligibility?: Record<string,string>; deferred_slots?:number;
    learn_block_reasons?: Record<string, Record<string, number>>;
    one_step?: Record<string,string>; missing_forecast_reason?: Record<string,string>};
  live_behavior?: {clock?: {state:string; checked_ms:number; due_ms:number}; guard?: {
    guard_state:string; guard_age_slots:number; weekly_confidence:number; weekly_source?:string;
    protected_current?:boolean; event_reference_available?:boolean; reference_expired?:boolean;
    event_reference_reason?:string|null;
    historical_support?:number; confirmation_required?:number; guard_deviation_pct?:number|null;
    raw_guard_difference_pct?:number|null; guard_release_reason?:string|null;
  }};
  model_errors?: Record<string,string>;
};
type DayScores = Record<string,{n:number; wape?:number|null; coverage?:number|null;
  forecast_n?:number; forecast_wape?:number|null;
  persistence_comparison?:{n:number; model_wape:number; naive_wape:number; improvement_pct:number|null}}>;
type Worker = { status?: string; series?: Record<string, Signal>; auto_training?: Fields; batch_training?: Fields;
  worker_session_id?:string; pid?:number; started_ms?:number; stop_reason?:string;
  episodes?: Record<string,{latest?:Sample;day?:{models:DayScores;paired:DayScores};unavailable?:string[];error?:string;observed_slots?:number}> };
type ReplayReport = {status?:string; event_time?:boolean; completed_at_ms?:number; training_window_days?:number; graph_names?:Record<string,string>; series?:Record<string,{
  status:string; graph_name?:string; source_rows:number; rows:number; feature_rows:number; reason?:string;
  completed_at_ms?:number; training_window_days?:number;
  warm_until_ms?:number; first_prediction_ms?:number; last_prediction_ms?:number; segments_reused?:number; segments?:number;
  rejected_receipts?:Stats; predicted_points_in_this_run?:number;
  paired_comparison?:Record<string,{n:number;eligible:number;wape_pct:Stats}>;
}>};
type Control = {
  report?:ReplayReport;
  reports?:Record<string,ReplayReport>; event_time?:boolean;
  watcher_stale?: boolean; heartbeat_age_ms?: number; log_tail?: string;
  heartbeat_timestamp_ms?: number; last_cycle_timestamp_ms?: number;
  source_watch_status?: string; last_source_check_error?: string;
  running?: boolean; status?: string; progress?: Fields; progress_age_seconds?: number; elapsed_seconds?: number;
  worker?: Worker; auto_training?: Fields; auto_training_progress?: Fields;
};
type Artifacts = { lightgbm?: Fields; catboost?: Fields; river?: Record<string, Fields> };
export type AIStatus = {
  training_control?: Control; worker_control?: Control; walkforward_control?: Control;
  dual_training_report?: Report; dual_worker?: Worker; worker?: Worker;
  graph_names?: Record<string, string>;
  dual_comparison?: { metrics?: ModelMetric[]; candidate_state?: Fields[] };
  state?: { models?: {drift_detected?: boolean; drift_status?:string; drift_observations?:number}[] };
  model_artifacts?: Record<string, Artifacts>;
  live_health?: {
    overall?: string; heartbeat_ok?: boolean; worker_running?: boolean; model_generation_ready?: boolean; ready_tree_models?:number;
    last_cycle_ms?: number; watch_status?: string; training_status?: string;
    schedule_driver?: {signal:string; model:string};
    signals?: Record<string, {
      models?: Record<string, Stats>; source_state?: string; latest_source_ms?: number;
      arrival?:string; source_error?:string; feature_count?: number;
      source_age_ms?: number; cycle_status?: string; forecast_horizon_points?: number;
      next_forecast_ms?: number; last_cycle_river_updates?: number; last_cycle_impulses_skipped?: number;
      drift_detected?: boolean; drift_status?:string; drift_observations?:number;
      feature_health?: Record<string, unknown>; live_selection_gate?: Record<string, unknown>;
    }>;
    problems?: string[];
  };
};
