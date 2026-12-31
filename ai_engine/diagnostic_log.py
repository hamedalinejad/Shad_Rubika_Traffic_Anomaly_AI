"""Compact, formula-aware diagnostics for Shad/Rubika AI.

JSONL records aggregate signals and issued forecasts for offline analysis,
alongside training, feature, runtime and model quality diagnostics.
The logger is deliberately best-effort and must never stop inference/training.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import os
from ai_engine.durable import replace as durable_replace
from ai_engine.normal_context import WEIGHT, REFERENCE_TTL, CONFIRM_SLOTS, DEFER_SLOTS, DRIFT_STEPS
from ai_engine.contracts import (ALL_MODELS as MODELS, FOUNDATION_MODELS, LOG_SCHEMA_VERSION,
                                 REFERENCE_POLICY, graph_name_for_series)
import platform
import threading
import time
from pathlib import Path
from typing import Any

INTERVAL_MS = 60 * 60_000
MAX_BYTES = 32 * 1024 * 1024
FILE_NAME = "ai_diagnostics.jsonl"


def _pick(data, *fields):
    return {k: data[k] for k in fields if isinstance(data, dict) and k in data}


def _number(value: Any, places: int = 4) -> float | None:
    try:
        result = float(value)
        return round(result, places) if math.isfinite(result) else None
    except (ValueError, TypeError, OverflowError):
        return None


def _version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def _process_memory_bytes() -> int | None:
    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
                ]
            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(counters)
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            ok = ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb)
            return int(counters.WorkingSetSize) if ok else None
        statm = Path("/proc/self/statm")
        if statm.is_file():
            resident_pages = int(statm.read_text(encoding="ascii").split()[1])
            return resident_pages * int(os.sysconf("SC_PAGE_SIZE"))
        import resource
        value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        return value if platform.system() == "Darwin" else value * 1024
    except Exception:
        return None


def _formula_config() -> dict[str, Any]:
    from ai_engine.model import (
        FEATURE_VERSION, MIN_TRAIN_ROWS, QUANTILES, STEP_MS, feature_formula_config,
    )
    from ai_engine.dual_models import (
        CATBOOST_PARAMS, ENGINE_VERSION, LIGHTGBM_PARAMS, MODEL_VERSION, TRAIN_THREADS,
    )
    from ai_engine.river_online import (
        MAX_CORRECTION_LOG, MAX_LEARN_RESIDUAL_LOG, RIVER_L2, RIVER_SGD_LR,
    )
    from src.session_spike import (
        DEFAULT_LOOKBACK_STEPS, DEFAULT_MIN_HISTORY_STEPS, DEFAULT_SCALE_FLOOR_LOG1P,
        DEFAULT_MIN_DEVIATION_LOG1P, DEFAULT_THRESHOLD,
    )
    return {
        "engine_version": ENGINE_VERSION,
        "runtime": {
            "python": platform.python_version(), "platform": platform.platform(),
            "numpy": _version("numpy"), "pandas": _version("pandas"),
            "lightgbm": _version("lightgbm"), "catboost": _version("catboost"),
            "river": _version("river"), "logical_cpu_count": os.cpu_count(),
        },
        "model_version": MODEL_VERSION,
        "feature_version": FEATURE_VERSION,
        "step_ms": STEP_MS,
        "diagnostic_logging": {
            "file": FILE_NAME, "schema_version": LOG_SCHEMA_VERSION,
            "snapshot_interval_ms": INTERVAL_MS,
            "max_file_bytes": MAX_BYTES,
            "record_kinds": ["worker_session_start", "worker_session_end", "formula_config", "training_progress", "training_complete",
                             "head_training", "snapshot", "error", "model_event", "incident_health",
                             "state_change", "slot", "training_decision"],
            "rotation_policy": "retain recent records and latest formula_config, training_complete and per-model head_training",
        },
        "data_contract": {
            "source": "Collector V4 SQLite read-only",
            "series": {
                "SHAD_RUBIKA_TRAFFIC": "traffic bit-based native Collector V4 values; no unit rescaling in AI feature pipeline",
                "SHAD_RUBIKA_SESSIONS": "session count native Collector V4 values; no unit rescaling in AI feature pipeline",
            },
            "ai_formula_v3_dependency": "none; AI trains directly from Collector V4 values; Formula V3 is a separate comparison path",
            "invalid_values": "negative or non-finite target values rejected before feature building",
            "raw_row_logging": "latest observed aggregate signal per processed slot; corrections can repeat a slot",
        },
        "feature_formula": feature_formula_config(),
        "training": {
            "default_window_days": 100,
            "allowed_window_days": [30, 365],
            "minimum_feature_rows": MIN_TRAIN_ROWS,
            "sample_weighting": "recency for trees; per-target state multipliers in all four fits",
            "state_weights": dict(WEIGHT),
            "batch_outlier_policy": "input guard per signal; evaluation uses original observations",
            "promotion": {"min_fresh_targets":60,"pinball_ratio_below":.995,"max_mae_ratio":1.01},
            "foundation": {"scope":"output head only","min_fresh_windows":8,
                           "loss_ratio_below":.995,"max_step1_error_ratio":1.01},
            "split": {
                "holdout_n": "min(max(2520, int(n*0.10)), max(500, n//4))",
                "calibration_reserved_n": "min(max(1440, int(n*0.05)), max(300, n//8))",
                "validation_n": "max(1, (test_start-calibration_start)//2)",
                "conformal_calibration_n": "test_start-calibration_start-validation_n",
                "train_n": "calibration_start",
                "chronology": ["train", "validation", "conformal_calibration", "untouched_holdout"],
            },
            "candidate_selection": {
                "initial": "minimum validation mean pinball loss",
                "live_switch_minimum_settled_per_candidate": 200,
                "live_metric": "mean_pinball_loss on paired settled one-step forecasts",
            },
            "quantiles": list(QUANTILES),
            "lightgbm": {**LIGHTGBM_PARAMS, "quantile_models": len(QUANTILES), "n_jobs": TRAIN_THREADS},
            "catboost": {**CATBOOST_PARAMS, "thread_count": TRAIN_THREADS, "loss_function": "MultiQuantile"},
            "train_threads": TRAIN_THREADS,
        },
        "evaluation_metrics": {
            "wape_pct": "sum(abs(predicted_raw-actual_raw))/sum(abs(actual_raw))*100",
            "bias_pct": "sum(predicted_raw-actual_raw)/sum(abs(actual_raw))*100; positive=overprediction",
            "hit5_pct": "mean(abs(predicted_raw-actual_raw)/abs(actual_raw)<=0.05)*100",
            "hit10_pct": "mean(abs(predicted_raw-actual_raw)/abs(actual_raw)<=0.10)*100",
            "mae_raw": "mean(abs(predicted_raw-actual_raw))",
            "rmse_raw": "sqrt(mean((predicted_raw-actual_raw)^2))",
            "coverage": "fraction of actual_log values inside calibrated lower/upper log bounds",
            "naive_baseline": "last observed value persistence; same settled target timestamps",
        },
        "quantile_and_band_math": {
            "pinball_loss": "mean_q(max(q*(actual-predicted_q),(q-1)*(actual-predicted_q)))",
            "quantile_crossing_policy": "sort predicted quantiles ascending per sample",
            "score50": "max(q25-actual_log, actual_log-q75, 0)",
            "score80": "max(q10-actual_log, actual_log-q90, 0)",
            "finite_sample_rank": "min(n, max(1, ceil((n+1)*coverage)))",
            "pad50": "finite_sample_quantile(score50, 0.50)",
            "pad80": "finite_sample_quantile(score80, 0.80)",
            "lower_upper_50": ["q25-pad50", "q75+pad50"],
            "lower_upper_80": ["q10-pad80", "q90+pad80"],
            "sigma_approximation": "max((q90-q10)/2.563, 0.015)",
            "z_score": "(actual_log-median_q50)/sigma_approximation",
            "live_calibration": {"window_days": 7, "max_samples": 10000,
                                  "minimum_traffic_samples": 60, "minimum_sessions_samples": 40,
                                  "uses_only_settled_non_impulse_river_acknowledged": True},
        },
        "drift_detection": {
            "error_input": "absolute one-step residual in log1p space",
            "ewma": "0.12*current_abs_error + 0.88*previous_ewma",
            "reference": "0.02*current_abs_error + 0.98*previous_reference",
            "drift_condition": "ewma > max(reference*1.8, reference+0.02)",
            "streak_policy": "increment on condition; otherwise decrement by one to minimum zero",
            "trigger_streak": 20,
        },
        "incident_detection": {"step_ms":120000,"weeks":6,"exact_lags":True,
            "shape_alignment_minutes":[-10,-4,0,4,10],"scale_samples":10,
            "confidence_weights":{"shape":.35,"direction":.25,"consistency":.20,"quality":.20},
            "model_interval_target":.99, "method":"as_issued_normal_center_regime_shrinkage_v4",
            "reference_policy":REFERENCE_POLICY, "local_projection_steps":DRIFT_STEPS,
            "independent_history_after_slots":REFERENCE_TTL, "recovery_confirmation_slots":CONFIRM_SLOTS,
            "max_deferred_slots":DEFER_SLOTS, "fallback":"independent absolute weekly levels before shock",
            "calibration_days":28, "warm_samples":360, "timezone":"Asia/Tehran","delivery":"display_only"},
        "impulse_detection": {
            "lookback_steps": DEFAULT_LOOKBACK_STEPS,
            "minimum_prior_steps": DEFAULT_MIN_HISTORY_STEPS,
            "scale_floor_log1p": DEFAULT_SCALE_FLOOR_LOG1P,
            "minimum_deviation_log1p": DEFAULT_MIN_DEVIATION_LOG1P,
            "threshold_sigma": DEFAULT_THRESHOLD,
            "step": "current_log1p_delta - median(previous_deltas)",
            "scale": "max(1.4826*MAD(previous_deltas), scale_floor_log1p)",
            "score": "deviation/scale; current point appended only after scoring",
            "gap_policy": "reset prior step history across non-2-minute intervals",
        },
        "river": {
            "model": "StandardScaler | LinearRegression(SGD)",
            "sgd_lr": RIVER_SGD_LR, "l2": RIVER_L2,
            "max_correction_log": MAX_CORRECTION_LOG,
            "max_learning_residual_log": MAX_LEARN_RESIDUAL_LOG,
            "feature_expansion": "each model feature becomes value plus missingness indicator; non-finite value is stored as 0 with missing flag 1",
            "residual_target": "actual_log1p - (batch_expected_log); batch_expected_log=final_expected_log-river_correction_log",
            "update_timing": "issued one-step forecasts only; resume persisted settlements in timestamp order",
            "impulse_policy": "ordered delayed settlement; replay confirmed weekly targets, exclude shocks",
        },
        "forecast": {
            "horizon_steps": 10, "step_minutes": 2,
            "strategy": "recursive median path; refresh future targets on each source revision",
            "peer_future_policy": "disabled",
            "live_quality_metric_horizon": "settled one-step-ahead forecasts only; 60 minute rolling window, every 60 minutes",
        },
        "compact": {
            "window": "last 30 target slots per signal, hourly summary",
            "scores": "percent of sum(actual): WAPE, signed forecast-minus-actual bias, persistence naive, width80 and interval score80. Below/above and inside50 are counts; peak_ms is time of max absolute error",
            "event99": "as-issued operational intervals, each model and common slots. Coverage fraction, WAPE, width and interval score as percentages of sum(actual)",
            "heads": ["status","origin","trained","selected","candidate_loss","previous_loss"],
            "paired": "WAPE on identical valid one-step targets across all four models",
            "horizon_columns": ["step","n","raw_n","mae","coverage80","width80","coverage50"],
            "slot": "slot_ms is the target time; timestamp_ms is log time. Positive error means overprediction. Missing evidence is not a normal prediction.",
        },
    }


def _compact_model_metrics(metric: dict[str, Any]) -> dict[str, Any]:
    fields = (
        "n", "expected_slots", "coverage_pct", "mae_actual", "rmse_actual", "wape_pct", "bias_pct",
        "success_rate_5pct", "success_rate_10pct", "coverage_50", "coverage_80",
        "mean_pinball_loss", "mean_width_50_log1p", "mean_width_80_log1p",
        "naive_wape_pct", "improvement_vs_naive_wape_pct", "last_target_timestamp_ms",
        "underprediction_pct", "overprediction_pct", "coverage50_lower_miss_pct",
        "coverage50_upper_miss_pct", "coverage80_lower_miss_pct", "coverage80_upper_miss_pct",
        "interval_score_50_log1p", "interval_score_80_log1p", "mae_raw", "rmse_raw",
    )
    result = {key: (_number(metric.get(key)) if key not in {"n", "expected_slots", "last_target_timestamp_ms"}
                     else metric.get(key)) for key in fields if key in metric}
    if metric.get("baseline_comparison"):
        result["baseline_comparison"] = {name: _pick(values, "n", "wape_pct", "model_improvement_vs_baseline_pct")
                                         for name, values in metric["baseline_comparison"].items()}
    if metric.get("coverage_50") is not None:
        result["coverage50_pct"] = _number(float(metric["coverage_50"]) * 100, 3)
    if metric.get("coverage_80") is not None:
        result["coverage80_pct"] = _number(float(metric["coverage_80"]) * 100, 3)
    return result


def _graph_name(sid: Any) -> str | None:
    try:
        return graph_name_for_series(str(sid)) if sid is not None else None
    except Exception:
        return None


class DiagnosticLog:
    def __init__(self, output: Path, interval_ms: int = INTERVAL_MS, *, worker_session=True):
        self.path = Path(output) / FILE_NAME
        self.root = self._infer_root(self.path.parent)
        self.interval_ms = max(60_000, int(interval_ms))
        self.last_snapshot_ms = self._last_snapshot_time()
        self.last_event_signature: str | None = None
        self.last_event_ms = 0
        self.write_failures = 0
        self._last_config_hash = next((x.get("config_id") for x in reversed(self._tail_items()) if x.get("kind")=="formula_config" and x.get("v")==LOG_SCHEMA_VERSION), None)
        self._last_generation: str | None = self._last_training_generation()
        self._last_training_progress_signature: str | None = None
        self._last_process_time = time.process_time()
        self._last_monotonic = time.monotonic()
        self.run_id = hashlib.sha256(f"{os.getpid()}:{time.time_ns()}".encode()).hexdigest()[:16]
        self.started_monotonic = time.monotonic()
        self.snapshot_sequence = 0
        self._slots = {}
        self._heads = {}
        self._decision = None
        if not worker_session:
            return
        self._append({"v": LOG_SCHEMA_VERSION, "kind": "worker_session_start",
                      "timestamp_ms": int(time.time() * 1000), "run_id": self.run_id,
                      "pid": os.getpid(), "interval_ms": self.interval_ms,
                      "python": platform.python_version(), "platform": platform.platform()})

    @staticmethod
    def _infer_root(output: Path) -> Path:
        output = Path(output)
        if output.name.casefold() == "ai_engine" and output.parent.name.casefold() == "data":
            return output.parent.parent
        if output.name.casefold() == "ai_engine":
            return output.parent
        return output

    def _mirror(self, event: dict[str, Any]) -> None:
        """Best-effort copy into the unified central and per-graph logs."""
        try:
            from system_log import default_log
            default_log(self.root).record(event)
        except Exception:
            pass

    def session_end(self, reason):
        self._append(dict(v=LOG_SCHEMA_VERSION, kind="worker_session_end", timestamp_ms=int(time.time()*1000),
                          pid=os.getpid(), run_id=self.run_id, reason=reason,
                          uptime_seconds=round(time.monotonic()-self.started_monotonic, 2)))

    def _tail_items(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        try:
            with self.path.open("rb") as file:
                file.seek(max(0, file.seek(0, os.SEEK_END) - 65_536))
                lines = file.read().splitlines()
            result = []
            for raw in lines[-100:]:
                try:
                    item = json.loads(raw)
                    if isinstance(item, dict):
                        result.append(item)
                except (ValueError, TypeError):
                    continue
            return result
        except OSError:
            return []

    def _last_snapshot_time(self) -> int:
        for item in reversed(self._tail_items()):
            if item.get("kind") == "snapshot" and item.get("v")==LOG_SCHEMA_VERSION:
                return int(item.get("timestamp_ms", 0))
        return 0

    def _last_training_generation(self) -> str | None:
        for item in reversed(self._tail_items()):
            if item.get("kind") == "training_complete" and item.get("v")==LOG_SCHEMA_VERSION:
                return str(item.get("generation_id") or "") or None
        return None

    def _append(self, event: dict[str, Any]) -> None:
        try:
            event.setdefault("run_id", self.run_id)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            line = (json.dumps(event, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
            if len(line) > MAX_BYTES // 2:
                event = {"v": LOG_SCHEMA_VERSION, "kind": "diagnostic_record_truncated", "timestamp_ms": int(time.time() * 1000),
                         "original_kind": event.get("kind"), "reason": "record_exceeded_half_log_capacity"}
                line = (json.dumps(event, separators=(",", ":")) + "\n").encode("utf-8")
            if self.path.is_file() and self.path.stat().st_size + len(line) > MAX_BYTES:
                with self.path.open("rb") as existing:
                    existing.seek(max(0, existing.seek(0, os.SEEK_END) - MAX_BYTES))
                    raw = existing.read()
                lines = raw.splitlines(keepends=True)
                anchors: dict[str, bytes] = {}
                for old_line in lines:
                    try:
                        old_item = json.loads(old_line)
                        kind = old_item.get("kind") if isinstance(old_item, dict) else None
                        if kind in {"formula_config", "training_complete", "head_training"} and old_item.get("v")==LOG_SCHEMA_VERSION:
                            key = f"{kind}:{old_item.get('signal')}:{old_item.get('model')}"
                            anchors[key] = old_line if old_line.endswith(b"\n") else old_line + b"\n"
                    except (ValueError, TypeError):
                        continue
                anchor_bytes = b"".join(anchors[key] for key in sorted(anchors))
                tail_budget = max(1024, (MAX_BYTES * 3 // 4) - len(anchor_bytes))
                retained = raw[-tail_budget:]
                if b"\n" in retained:
                    retained = retained.split(b"\n", 1)[1]
                # Preserve the latest formula and training records even when old snapshots rotate.
                if anchor_bytes:
                    retained_lines = set(retained.splitlines())
                    anchor_lines = [item for item in anchor_bytes.splitlines(keepends=True)
                                    if item.rstrip(b"\r\n") not in retained_lines]
                    retained = b"".join(anchor_lines) + retained
                temp = self.path.with_suffix(".jsonl.compact.tmp")
                with temp.open("wb") as destination:
                    destination.write(retained)
                durable_replace(temp, self.path)
            with self.path.open("ab") as file:
                file.write(line)
            self.write_failures = 0
            self._mirror(event)
        except (OSError, ValueError, TypeError) as exc:
            self.write_failures += 1
            if self.write_failures == 1 or self.write_failures % 30 == 0:
                print(f"AI diagnostic log unavailable; worker continues: {type(exc).__name__}: {exc}", flush=True)

    def _ensure_formula_config(self) -> str | None:
        try:
            config = _formula_config()
            encoded = json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False)
            config_hash = hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:16]
            if config_hash != self._last_config_hash:
                self._append({"v": LOG_SCHEMA_VERSION, "kind": "formula_config", "timestamp_ms": int(time.time() * 1000),
                              "config_id": config_hash, "config": config})
                if self.write_failures:
                    return None
                self._last_config_hash = config_hash
            return config_hash
        except Exception as exc:
            self.error("diagnostic_formula_config", exc)
            return None

    def training_completed(self, report: dict[str, Any]) -> None:
        try:
            generation = str(report.get("model_generation_id") or "")
            if generation and (generation == self._last_generation or generation == self._last_training_generation()):
                return
            series_records = []
            for series in report.get("series", []):
                source = (report.get("source_diagnostics") or {}).get(series.get("series_id"), {})
                training = series.get("training_diagnostics") or {}
                matrix = training.get("feature_matrix") or {}
                models = {}
                for key, meta in (series.get("models") or {}).items():
                    models[key] = {
                        "fit_seconds": _number(meta.get("fit_seconds"), 3),
                        "artifact_size_bytes": meta.get("artifact_size_bytes"),
                        "decision":meta.get("decision"),"river_gain":meta.get("river_gain"),
                        "transfer":meta.get("river_transfer"),
                        "sizes": [meta.get(x+"_rows") for x in ("training","validation","calibration","holdout")],
                        "selection_pinball": _number(meta.get("selection_mean_pinball_loss"), 6),
                        "pad50_log": _number(meta.get("pad50_log"), 6),
                        "pad80_log": _number(meta.get("pad80_log"), 6),
                        "holdout_metrics": _compact_model_metrics(meta.get("metrics") or {}),
                        "validation_metrics": _compact_model_metrics(meta.get("validation_metrics") or {}),
                        "promotion": meta.get("promotion_comparison"),
                        "importance": _pick(meta.get("feature_importance"), "status","method","top_features",
                                            "zero_importance_features","group_importance_pct"),
                        "periods_ms": {part:[meta.get(part+"_start_timestamp_ms"),meta.get(part+"_end_timestamp_ms")]
                                       for part in ("training","validation","calibration","holdout")},
                    }
                series_records.append({
                    "series_id": series.get("series_id"),
                    "graph_name": _graph_name(series.get("series_id")),
                    "winner_by_validation_pinball": series.get("winner_by_selection_pinball"),
                    "holdout_comparison": series.get("holdout_comparison"),
                    "source_rows": series.get("source_rows"),
                    "feature_rows": series.get("feature_rows"),
                    "source": _pick(source,"valid_rows","expected_canonical_slots","missing_slots_estimate",
                                    "slot_coverage_pct","gap_count","interval_ms","negative_or_nonfinite_excluded",
                                    "start_timestamp_ms","end_timestamp_ms","value_distribution_raw",
                                    "timestamp_exact_autocorrelation_log1p"),
                    "fit": _pick(training,"candidate_fit","feature_preparation_seconds","total_series_training_seconds","split"),
                    "features": _pick(matrix,"columns","overall_missing_pct","target_log1p","feature_group_missing_pct","feature_missing_pct",
                                      "weekly_missing","top_abs_feature_target_correlations"),
                    "models": models,
                })
            self._append({
                "v": LOG_SCHEMA_VERSION, "kind": "training_complete", "timestamp_ms": int(time.time() * 1000),
                "generation_id": generation, "engine_version": report.get("engine_version"),
                "model_version": report.get("model_version"), "feature_version": report.get("feature_version"),
                "training_window_days": report.get("training_window_days"),
                "trained_at_ms": report.get("trained_at_ms"),
                "elapsed_seconds": _number(report.get("training_elapsed_seconds"), 2),
                "process_cpu_seconds": _number(report.get("training_process_cpu_seconds"), 2),
                "training_runtime": report.get("training_runtime"),
                "data_load_seconds": report.get("data_load_seconds"),
                "unavailable": report.get("unavailable", {}),
                "series": series_records,
            })
            self._last_generation = generation or self._last_generation
        except Exception as exc:
            self.error("diagnostic_training_record", exc)

    def _training_progress_event(self) -> None:
        progress_path = self.path.parent / "dual_worker_training_progress.json"
        if not progress_path.is_file():
            return
        try:
            progress = json.loads(progress_path.read_text(encoding="utf-8"))
            signature_payload = {key: progress.get(key) for key in (
                "status", "phase", "percent", "current_series", "current_model",
                "current_iteration", "total_iterations", "completed_series", "days",
            )}
            signature = json.dumps(signature_payload, sort_keys=True, separators=(",", ":"))
            if signature == self._last_training_progress_signature:
                return
            self._last_training_progress_signature = signature
            self._append({
                "v": LOG_SCHEMA_VERSION, "kind": "training_progress",
                "timestamp_ms": int(progress.get("updated_at_ms") or time.time() * 1000),
                **signature_payload,
                "source_rows": progress.get("source_rows"),
                "load_seconds": progress.get("load_seconds"),
                "elapsed_seconds": progress.get("elapsed_seconds"),
                "runtime": progress.get("runtime"),
                "error": str(progress.get("error") or "")[:200] or None,
            })
        except Exception as exc:
            self.error("diagnostic_training_progress", exc)

    def _resource_metrics(self) -> dict[str, Any]:
        now_cpu = time.process_time()
        now_mono = time.monotonic()
        elapsed = max(1e-6, now_mono - self._last_monotonic)
        cpu_pct = max(0.0, (now_cpu - self._last_process_time) / elapsed * 100.0)
        self._last_process_time, self._last_monotonic = now_cpu, now_mono
        result = {
            "process_cpu_pct_since_previous_snapshot": _number(cpu_pct, 2),
            "process_cpu_seconds_total": _number(now_cpu, 2),
            "rss_bytes": _process_memory_bytes(),
            "thread_count_python": threading.active_count(),
            "cpu_count_logical": os.cpu_count(),
        }
        try:
            import psutil  # optional; diagnostics must work without an extra dependency
            process = psutil.Process(os.getpid())
            result.update({
                "process_thread_count_os": int(process.num_threads()),
                "process_rss_bytes_psutil": int(process.memory_info().rss),
                "system_cpu_pct": _number(psutil.cpu_percent(interval=None), 2),
                "system_memory_available_bytes": int(psutil.virtual_memory().available),
                "system_memory_used_pct": _number(psutil.virtual_memory().percent, 2),
            })
        except Exception:
            result["system_resource_probe"] = "psutil_unavailable_or_failed"
        return result

    def snapshot(self, status: dict[str, Any], force: bool = False) -> bool:
        now = int(time.time() * 1000)
        try:
            self._transitions(status, now)
        except Exception as exc:
            self.error("transition_logging", exc)
        try:
            return self._periodic_snapshot(status, force, now)
        except Exception as exc:
            self.error("periodic_snapshot", exc)
            return False

    def _record_slot(self, sid, point, row, now):
        t = point.get("t")
        actual = _number(point.get("value"))
        if not t or actual is None:
            return
        models = {}
        for key in MODELS:
            band = (point.get("bands") or {}).get(key) or {}
            if not band.get("published"):
                models[key] = None
                continue
            result = _pick(band,"lower","upper","mid","normal","lo","hi","l","u","side","n","returned","archived_bounds",
                           "issued_ms","received_ms","classification","anomaly_reason")
            origin = band.get("origin_context") or {}
            result.update(_pick(origin, "reference_policy", "reference_source", "reference_reason", "weekly_source",
                                "guard_state", "guard_age_slots", "guard_reason", "guard_release_reason"))
            for name in ("weekly_expected", "persistence", "shadow_mid", "residual_shadow"):
                comparator = _number(origin.get(name))
                if comparator is not None:
                    result[name] = comparator
                    result[name+"_error"] = round(comparator-actual, 4)
            mid = _number(band.get("mid"))
            if mid is not None:
                result["error"] = round(mid - actual, 4)
                result["forecast_residual"] = round(actual-mid, 4)
                result["error_pct"] = _number(100*(mid-actual)/actual) if actual else None
            models[key] = result
        live = row.get("live_behavior") or {}
        if row.get("latest_timestamp_ms") != t:
            live = {}
        diagnostics = row.get("impulse_diagnostics") or {}
        eligibility = diagnostics.get("river_eligibility")
        continuity = _pick(diagnostics, "one_step", "missing_forecast_reason")
        continuity.update(_pick(row, "missing_recent_slots", "latest_missing_slot_ms"))
        signature = (t, actual, models, point.get("change"), point.get("gap"), live.get("guard"),
                     live.get("input_value"), eligibility, continuity, row.get("status"))
        if self._slots.get(sid) == signature:
            return
        event = dict(v=LOG_SCHEMA_VERSION,kind="slot",timestamp_ms=now,signal=sid,
                     graph_name=_graph_name(sid),slot_ms=t,
                     actual=actual,models=models,age_sec=round((now-t)/1000,2),
                     generation_id=row.get("model_generation_id"),status=row.get("status"),
                     active_model=row.get("active_model"),
                     protected=(row.get("impulse_diagnostics") or {}).get("protected_latest"),
                     missing_features=(row.get("feature_health") or {}).get("missing_count"),
                     river_updates=row.get("river_updates_by_model_this_cycle"),
                      river_eligibility=eligibility,
                       **continuity,
                      clock=live.get("clock"),
                     change_pct_by_minutes={k:v.get("change_pct") for k,v in (live.get("exact_lag_changes") or {}).items()},
                     **_pick(live,"input_value","source_timestamp_ms","source_lag_seconds"),
                     **(live.get("guard") or {}),
                     **_pick(point,"lastWeek","weekPct","weeks","weeklyMedian","gap","change"))
        self._append(event)
        if not self.write_failures:
            self._slots[sid] = signature

    def _transitions(self, status, now):
        if now >= getattr(self, "_progress_due", 0):
            self._progress_due = now + 60_000
            self._training_progress_event()
        decision = _pick(status.get("auto_training"),"status","reason","policy","driver","interval_hours")
        if decision and decision != self._decision:
            self._append(dict(v=LOG_SCHEMA_VERSION,kind="training_decision",timestamp_ms=now,
                              schedule=_pick(status.get("batch_training"),"trained_at_ms","retrain_interval_hours",
                                             "retrain_due_at_ms","training_window_days"), **decision))
            self._decision = decision
        # Record short-lived loss of a model even if it recovers between snapshots.
        if now >= getattr(self, "_health_due",0) or status.get("timestamp_ms")!=getattr(self,"_health_cycle",None):
            from ai_engine.durable import read_head
            from collector_v4.grid import is_current
            health = {}
            for sid, row in (status.get("series") or {}).items():
                signal = dict(status=row.get("status"),reason=row.get("reason"),error_stage=row.get("error_stage"),
                              errors=row.get("model_errors") or {})
                guard = (row.get("impulse_diagnostics") or {}).get("protected_latest")
                if guard is not None:
                    signal["input_guard"] = bool(guard)
                if row.get("latest_timestamp_ms"):
                    clock = (row.get("live_behavior") or {}).get("clock") or {}
                    signal["source_fresh"]=is_current(row["latest_timestamp_ms"],now,
                                                      clock.get("lag_seconds",300), clock.get("grace_seconds",60))
                for model in FOUNDATION_MODELS:
                    head=read_head(self.path.parent.parent/"foundation"/sid/model)
                    info = head.get("info") or {}
                    training_id = (info.get("trained"),info.get("version"))
                    if info.get("trained") and self._heads.get((sid,model)) != training_id:
                        self._append(dict(v=LOG_SCHEMA_VERSION,kind="head_training",timestamp_ms=now,
                            signal=sid,graph_name=_graph_name(sid),model=model,**_pick(info,"version","policy","trained","training_end",
                            "selected","candidate_loss","previous_loss","base_loss","one_step_error",
                            "train_windows","validation_windows","fresh_windows","early_stop_windows",
                            "best_epoch","fit_seconds")))
                        self._heads[sid,model] = training_id
                    state=str(head.get("status","unavailable"))[:100]
                    if state=="ready" and not is_current(head.get("origin"),now,head.get("lag_seconds",300),
                                                         head.get("grace_seconds",60)):
                        state="stale"
                    signal[model]=[state,head.get("error") or head.get("publication_error"),bool(head.get("training_failed"))]
                health[sid]=signal
            if health!=getattr(self,"_health",None):
                self._append(dict(v=LOG_SCHEMA_VERSION,kind="state_change",timestamp_ms=now,series=health))
                self._health=health
            self._health_due=now+30000
            self._health_cycle=status.get("timestamp_ms")
        # Observe transitions on every cycle, independent of the snapshot interval.
        if not hasattr(self, "_last_incidents"):
            self._last_incidents = {}
        episodes = status.get("episodes") or {}
        for sid,row in (status.get("series") or {}).items():
            point = (episodes.get(sid) or {}).get("latest")
            if not point:
                # Still report the observation if the independent evidence store failed.
                point = {"t":row.get("latest_timestamp_ms"),
                         "value":(row.get("live_behavior") or {}).get("latest_raw")}
            self._record_slot(sid,point,row,now)
        for sid, report in episodes.items():
            point = report.get("latest") or {}
            bands = point.get("bands", {})
            problems = tuple(report.get("unavailable", []))
            health = (report.get("error"), problems, bool(point.get("gap")))
            if self._last_incidents.get(sid) != health:
                if any(health) or sid in self._last_incidents:
                    self._append(dict(v=LOG_SCHEMA_VERSION,kind="incident_health",timestamp_ms=now,
                        signal=sid, graph_name=_graph_name(sid), error=health[0], unavailable=problems, gap=health[2]))
                self._last_incidents[sid] = health
            for name in MODELS:
                band = bands.get(name, {})
                side = band.get("side")
                previous = self._last_incidents.get((sid,name))
                if side == previous and not (side and point.get("gap") and
                        self._last_incidents.get((sid,name,"gap")) != point.get("t")):
                    continue
                self._last_incidents[(sid,name)] = side
                if point.get("gap"):
                    self._last_incidents[(sid,name,"gap")] = point.get("t")
                if not side and not previous:
                    continue
                self._append(dict(v=LOG_SCHEMA_VERSION,kind="model_event",timestamp_ms=now,
                    signal=sid,graph_name=_graph_name(sid),model=name,slot=point.get("t"),side=side,previous=previous,
                    gap=point.get("gap"),actual=point.get("value"),last_week=point.get("lastWeek"),
                    classification=band.get("classification"), anomaly_reason=band.get("anomaly_reason"),
                    bounds=[band.get(k) for k in ("lower","normal","upper")],samples=band.get("n")))

    def _periodic_snapshot(self, status, force, now):
        if not force and 0 <= now - self.last_snapshot_ms < self.interval_ms:
            return False
        config_id = self._ensure_formula_config()
        report_path = self.path.parent / "dual_training_report.json"
        if report_path.is_file():
            try:
                report = json.loads(report_path.read_text(encoding="utf-8"))
                self.training_completed(report)
            except Exception as exc:
                self.error("diagnostic_training_report_read", exc)

        from ai_engine.compact_metrics import recent
        series = {}
        for sid, row in (status.get("series") or {}).items():
            source = row.get("latest_timestamp_ms")
            adapt = row.get("adaptation") or {}
            entry = {k:row[k] for k in ("status","active_model","reason","calibration_samples",
                     "river_correction_saturated","impulse_samples_excluded","model_errors") if k in row}
            entry.update(drift=bool(adapt.get("drift_detected")),
                         ewma=_number(adapt.get("ewma_abs_error"),6),
                         missing_features=(row.get("feature_health") or {}).get("missing_count"))
            entry.update(_pick(row,"model_generation_id","model_selection_policy","river_updates_total",
                              "settled_by_model_this_cycle","river_updates_by_model_this_cycle",
                              "feature_health","feature_probe_log1p"))
            entry["drift_detail"] = _pick(adapt,"drift_streak","reference_abs_error","updated_at_ms")
            entry["data_quality"] = _pick(row.get("live_behavior"),"source_rows","expected_slots_in_span",
                                         "missing_slots_estimate","gap_count","max_gap_ms","span_days",
                                         "rolling_windows_log1p")
            entry["online"] = {key:_pick(item,"river_correction_log","online_pad50_log","online_pad80_log",
                                         "calibration_samples","points","first_timestamp_ms")
                               for key,item in (row.get("candidate_forecasts") or {}).items()}
            try:
                graph = self.path.parent.parent/'graphs'/sid.lower()/'metadata.json'
                last = json.loads(graph.read_bytes()).get("last_collection_quality",{}).get("repair",{})
                entry['collector'] = {field:last.get(field) for field in
                    ("end","remaining","ready","by_reason","recovered","coverage_pct","event_index_error")}
                entry['collector']['query_errors'] = len(last.get('errors',[]))
            except (ValueError,OSError,TypeError,AttributeError):
                entry['collector'] = {"status":"metadata_unavailable"}
            if source:
                entry["age_sec"] = (now-int(source))//1000
                try:
                    entry.update(recent(self.path.parent,sid,int(source)))
                except Exception as exc:
                    entry["metric_error"] = str(exc)[:120]
            entry["horizons"] = {}
            for key in MODELS:
                try:
                    file=self.path.parent.parent/"quality"/sid/key/"quality.json"
                    q=json.loads(file.read_text("utf8"))
                    entry["horizons"][key] = dict(version=q["version"],origin=q["origin"],
                        rows=[[r["step"],r["n"],r.get("raw_n",0),_number(r.get("mae"),4),
                               _number(r.get("coverage80"),3),_number(r.get("width"),4),_number(r.get("coverage50"),3)]
                              for r in q["horizons"] if 1 <= r["step"] <= 10])
                except (OSError,TypeError,KeyError,ValueError):
                    entry["horizons"][key] = {"status":"unavailable"}
            series[sid] = entry
        batch = status.get("batch_training") or {}
        from collector_v4.storage import take_snapshot_timings
        self.snapshot_sequence += 1
        event = {
            "v": LOG_SCHEMA_VERSION, "kind": "snapshot", "timestamp_ms": now,
            "run_id": self.run_id, "sequence": self.snapshot_sequence,
            "worker_uptime_sec": round(time.monotonic() - self.started_monotonic, 2),
            "config_id": config_id,
            "last_source_check_ms": status.get("last_source_check_ms"),
            "worker": status.get("status", "running"),
            "watch": status.get("source_watch_status"),
            "auto_training": (status.get("auto_training") or {}).get("status"),
            "training_reason": (status.get("auto_training") or {}).get("reason"),
            "training_age_hours": _number((now - int(batch.get("trained_at_ms"))) / 3600000, 2)
                if batch.get("trained_at_ms") else None,
            "training_window_days": batch.get("training_window_days"),
            "heartbeat_age_sec": round(max(0, now - int(status.get("heartbeat_timestamp_ms"))) / 1000)
                if status.get("heartbeat_timestamp_ms") else None,
            "source_check_age_sec": round(max(0, now - int(status.get("last_source_check_ms"))) / 1000)
                if status.get("last_source_check_ms") else None,
            "status_publish_failures": int(status.get("status_publish_failures_since_success") or 0),
            "cycle_timings_ms": status.get("cycle_timings_ms"),
            "worker_snapshot_locks": take_snapshot_timings(),
            "resource": self._resource_metrics(),
            "series": series,
        }
        self._append(event)
        self.last_snapshot_ms = now
        return True

    def error(self, stage: str, exc: BaseException) -> None:
        now = int(time.time() * 1000)
        message = f"{type(exc).__name__}: {exc}"[:240]
        signature = f"{stage}:{message}"
        if signature == self.last_event_signature and now - self.last_event_ms < self.interval_ms:
            return
        self.last_event_signature, self.last_event_ms = signature, now
        self._append({"v": LOG_SCHEMA_VERSION, "kind": "error", "timestamp_ms": now,
                      "run_id": self.run_id, "stage": stage, "message": message})
