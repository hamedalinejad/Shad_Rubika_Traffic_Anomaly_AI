from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import joblib

from collector_v4.baseline_source import (
    ROOT, load_v4_registry, latest_eligible_timestamp_ms, read_graph_revision_token, read_live_rows,
)
from collector_v4.storage import GraphStore, write_json_atomic, StorageError
from ai_engine.dual_models import (
    ENGINE_VERSION, FEATURE_VERSION, MODEL_VERSION, FROZEN_SHADOW_SCHEMA, live_feature_dict, model_artifact_path,
    predict_live_payload, river_feature_dict,
)
from ai_engine.model import FEATURE_GROUPS, FEATURE_NAMES, FEATURE_INDEX, STEP_MS
from ai_engine.feature_schema import feature_groups
from ai_engine.diagnostic_log import DiagnosticLog
from ai_engine.compact_metrics import _interval_scores
from ai_engine.dual_state import DualStateStore
from ai_engine.river_online import (
    load_model, load_model_state, learn_residual, predict_correction, save_model,
)
from ai_engine.state import AIStateStore
from ai_engine.contracts import SERIES, SHAD_SERIES, graph_name_for_series
from ai_engine.graph_config import config
from system_log import log_event
from ai_engine.generation_state import series_generation
from collector_v4.grid import feature_grid, feature_window_ready, source_breaks
from collector_v4.grid import freshness, is_current, timing, due_slot
from ai_engine.dual_train import train_all
from src.session_spike import compute_short_term_impulse_signal


def _learning_block(band: dict[str, Any] | None) -> str | None:
    """Only a verified, settled one-step event can authorize online learning."""
    if not band or not band.get("published"):
        return "missing_evidence"
    classification = band.get("classification")
    if classification == "REFERENCE_UNCERTAIN" or band.get("side") is None:
        return "uncertain_reference"
    if classification == "EXPECTED_TREND" or (classification == "NORMAL" and band["side"] == 0):
        return None
    return "model_exit"


def _feature_diagnostic(river_features: dict[str, float], names=FEATURE_NAMES) -> tuple[dict[str, Any], dict[str, Any]]:
    """Summarize live feature availability and selected formula inputs without raw rows."""
    missing = {}
    positions = {FEATURE_INDEX[n]: i for i, n in enumerate(names)}
    for index, position in positions.items():
        flag = river_features.get(f"missing_f{position}", 1.0)
        missing[index] = bool(float(flag if flag is not None else 1.0) >= 0.5)
    groups: dict[str, Any] = {}
    for name, (start, stop) in feature_groups(names).items():
        indices = [i for i in positions if start <= i < stop]
        count = len(indices)
        missing_count = sum(missing[i] for i in indices)
        groups[name] = {"columns": count, "missing": missing_count,
                        "available_pct": round((count - missing_count) / count * 100, 2) if count else None}
    weekly = groups["exact_weekly_lags"]
    missing_names = [name for name in names if missing.get(FEATURE_INDEX[name], True)]
    health = {
        "feature_count": len(names),
        "missing_count": sum(missing.values()),
        "missing_features": missing_names,
        "available_pct": round((len(names) - sum(missing.values())) / len(names) * 100, 2),
        "groups": groups,
        "weekly_slot_available": weekly["columns"] - weekly["missing"],
        "weekly_slot_expected": weekly["columns"],
    }
    probe_indices = {
        **{name+"_log1p": FEATURE_INDEX[name] for name in (
            "lag_1", "lag_5", "lag_15", "lag_30", "lag_60",
            "mean_5", "std_5", "mean_15", "std_15", "mean_30", "std_30", "mean_60", "std_60",
            "weekly_weighted_mean", "weekly_weighted_abs_dev", "weekly_median", "weekly_mad")},
        "innovation": FEATURE_INDEX["latest_innovation"],
        "last_week_log1p": FEATURE_INDEX["lag_exact_slot_1w"],
        "weekly_step_median": FEATURE_INDEX["weekly_step_median"],
        "weekly_valid_count": FEATURE_INDEX["weekly_valid_count"],
        **{FEATURE_NAMES[i]: i for group in ("weekly_pattern", "live_trend", "guard_and_anchor")
           for i in range(*FEATURE_GROUPS[group])},
    }
    probe = {name: (None if missing.get(index, True) else
                    round(float(river_features.get(f"f{positions[index]}", 0.0)), 6))
             for name, index in probe_indices.items()}
    return health, probe


class DualAIWorker:
    TRAINING_RETRY_COOLDOWN_MS = 15 * 60_000

    def __init__(self, root: Path = ROOT, days: int = 100, retrain_hours: float = 24.0):
        self.root = Path(root).resolve()
        self.days = int(days)
        self.retrain_ms = int(retrain_hours * 3_600_000)
        self.output = self.root / "data" / "ai_engine"
        self.registry = load_v4_registry(self.root)
        from concurrent.futures import ThreadPoolExecutor
        self._pool = ThreadPoolExecutor(max_workers=1)
        self._fit = None
        self.report_path = self.output / "dual_training_report.json"
        self._bind_online()
        # Batch artifacts are immutable per generation. Reuse them while their
        # file identity is unchanged, rather than deserializing four ensembles
        # every time the Collector publishes a new two-minute point.
        self._batch_model_cache: dict[str, tuple[tuple[int, int, int], Any]] = {}

    def _batch_payload(self, path: Path) -> Any:
        try:
            stat = path.stat()
        except FileNotFoundError:
            # Keep the original loader's error behavior for a missing artifact;
            # tests may replace the loader with an in-memory model stub.
            return joblib.load(path)
        identity = (int(stat.st_ino), int(stat.st_size), int(stat.st_mtime_ns))
        key = str(path.resolve())
        cached = self._batch_model_cache.get(key)
        if cached is not None and cached[0] == identity:
            return cached[1]
        payload = joblib.load(path)
        # Active and frozen shadow generations, two models per signal.
        if key not in self._batch_model_cache and len(self._batch_model_cache) >= 8:
            self._batch_model_cache.clear()
        self._batch_model_cache[key] = (identity, payload)
        return payload

    def _write_worker_status(self, payload: dict[str, Any]) -> bool:
        """Best-effort telemetry publication; never stop learning over a locked JSON file.

        Windows readers, antivirus and indexers may temporarily block os.replace.
        The shared storage writer uses unique staging names and bounded retries.
        A failed status publication must not abort prediction, settlement, or
        subsequent heartbeat attempts. A stale UI is safer than a dead worker.
        """
        self.output.mkdir(parents=True, exist_ok=True)
        path = self.output / "dual_worker_status.json"
        if hasattr(self, "session_id"):
            payload.update(worker_session_id=self.session_id, pid=os.getpid(), started_ms=self.started_ms)
        previous_failures = getattr(self, "_status_write_failures", 0)
        if previous_failures:
            payload = {**payload, "status_publish_failures_since_success": previous_failures}
        try:
            write_json_atomic(path, payload)
        except (OSError, StorageError) as exc:
            failures = previous_failures + 1
            self._status_write_failures = failures
            # Console log is independent of the status file. Throttle repeated
            # warnings to avoid flooding a long-running worker.
            if failures <= 3 or failures % 30 == 0:
                print(f"AI status publication failed ({failures}); inference continues: "
                      f"{type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                try:
                    log_event("worker_status_publish_failed", level="warning",
                              source="ai_worker", message=f"{type(exc).__name__}: {exc}",
                              failures=failures, graph_names=list(payload.get("series") or {}))
                except Exception:
                    pass
            return False
        self._status_write_failures = 0
        return True

    def _need_training(self) -> bool:
        if not self.report_path.is_file():
            return True
        try:
            report = json.loads(self.report_path.read_text(encoding="utf-8"))
            if (report.get("engine_version") != ENGINE_VERSION
                    or int(report.get("model_version", -1)) != MODEL_VERSION
                    or int(report.get("feature_version", -1)) != FEATURE_VERSION
                    or report.get("status") != "ready_for_shadow"):
                return True
            trained = int(report.get("trained_at_ms", 0))
            if int(time.time() * 1000) - trained >= self.retrain_ms:
                return True
            state = self.selected_state.status()
            return any(bool(row.get("drift_detected")) for row in state.get("models", []))
        except Exception:
            return True

    def _training_retry_delay_ms(self, error: Exception) -> int:
        message = str(error).lower()
        if any(token in message for token in (
            "eligible validation targets", "eligible calibration targets",
            "conformal calibration rows",
        )):
            return max(self.TRAINING_RETRY_COOLDOWN_MS, 60 * 60 * 1000)
        return self.TRAINING_RETRY_COOLDOWN_MS

    def _training_reason(self) -> str | None:
        self._schedule_driver = None
        self._training_scope = SERIES
        previous_status = self._read_worker_status()
        previous_auto = previous_status.get("auto_training") or {}
        retry_after = int(previous_auto.get("retry_after_ms") or 0)
        if previous_auto.get("status") == "failed" and retry_after > int(time.time() * 1000):
            return None
        if not self.report_path.is_file():
            return "missing_model_report"
        try:
            report = json.loads(self.report_path.read_text(encoding="utf-8"))
            if (report.get("engine_version") != ENGINE_VERSION
                    or int(report.get("model_version", -1)) != MODEL_VERSION
                    or int(report.get("feature_version", -1)) != FEATURE_VERSION
                    or report.get("status") != "ready_for_shadow"):
                return "model_generation_mismatch"
            profiles = {r["series_id"]: r for r in report.get("series", [])}
            from ai_engine.adaptive import interval
            now = int(time.time()*1000)
            drift = {r["series_id"] for r in self.selected_state.status().get("models", []) if r.get("drift_detected")}
            retry = set(report.get("unavailable", {})) | set(report.get("refresh_failures", {}))
            deadlines, due = [], {}
            for sid in SERIES:
                if sid in getattr(self, "_recovering", ()):
                    continue
                item = profiles.get(sid)
                if sid in retry:
                    if now - report["trained_at_ms"] >= self.TRAINING_RETRY_COOLDOWN_MS:
                        due[sid] = "restore_missing_signal"
                    continue
                if not item or not config.profile(sid).matches(item):
                    due[sid] = "profile_changed"
                    continue
                trained = int(item["trained_at_ms"])
                duration, key = self.retrain_ms, None
                if duration == 86400000 and report.get("isolated_state"):
                    version = item.get("model_generation_id") or report.get("model_generation_id")
                    duration, key = min((interval(self.root, sid, k, version), k)
                                        for k in config.profile(sid).tree_models)
                deadlines.append((trained + duration, sid, duration, key))
                if now >= trained + duration:
                    due[sid] = "scheduled_refresh"
                elif sid in drift and now - trained >= min(self.retrain_ms, 3*3600000):
                    due[sid] = "detected_model_drift"
            if deadlines:
                self._next_due, sid, self._effective_interval, key = min(deadlines)
                if self._effective_interval != self.retrain_ms:
                    self._schedule_driver = dict(signal=sid, model=key)
            if due:
                self._training_scope = tuple(due)
                return next(iter(due.values()))
            return None
        except Exception:
            return "invalid_model_report"

    def _read_worker_status(self) -> dict[str, Any]:
        try:
            payload = json.loads((self.output / "dual_worker_status.json").read_text(encoding="utf-8"))
            return payload if isinstance(payload, dict) else {}
        except (OSError, ValueError, TypeError):
            return {}

    @staticmethod
    def _impulses_with_diagnostics(rows: list[dict[str, Any]]) -> tuple[dict[int, bool], dict[str, Any]]:
        if not rows:
            return {}, {"rows": 0, "scored_points": 0, "detected_count": 0}
        signal = compute_short_term_impulse_signal(
            [int(r["timestamp_ms"]) for r in rows], [float(r["value"]) for r in rows]
        )
        detected = np.asarray(signal["spike_detected"], dtype=bool)
        scores = np.asarray(signal["spike_score"], dtype=np.float64)
        finite = scores[np.isfinite(scores)]
        all_event_indices = np.flatnonzero(detected)
        event_indices = sorted(all_event_indices, key=lambda i: abs(float(scores[i])) if math.isfinite(float(scores[i])) else 0.0, reverse=True)[:12]
        episodes: list[list[int]] = []
        for index in all_event_indices:
            index = int(index)
            direction = str(signal["spike_direction"][index])
            if (episodes and direction == str(signal["spike_direction"][episodes[-1][-1]])
                    and int(rows[index]["timestamp_ms"]) - int(rows[episodes[-1][-1]]["timestamp_ms"]) <= 6 * 60_000):
                episodes[-1].append(index)
            else:
                episodes.append([index])
        episode_summaries = []
        for episode in episodes:
            peak_index = max(episode, key=lambda i: abs(float(scores[i])))
            episode_summaries.append({
                "start_timestamp_ms": int(rows[episode[0]]["timestamp_ms"]),
                "end_timestamp_ms": int(rows[episode[-1]]["timestamp_ms"]),
                "duration_minutes": round((int(rows[episode[-1]]["timestamp_ms"]) - int(rows[episode[0]]["timestamp_ms"])) / 60_000, 2),
                "direction": str(signal["spike_direction"][peak_index]),
                "point_count": int(len(episode)),
                "peak_score_sigma": round(float(scores[peak_index]), 5),
            })
        episode_summaries = sorted(episode_summaries, key=lambda item: abs(item["peak_score_sigma"]), reverse=True)[:12]
        events = [{
            "timestamp_ms": int(rows[int(i)]["timestamp_ms"]),
            "direction": str(signal["spike_direction"][int(i)]),
            "score_sigma": round(float(scores[int(i)]), 5),
            "step_log1p": round(float(signal["spike_step_log1p"][int(i)]), 6),
            "reference_step_log1p": round(float(signal["spike_reference_step_log1p"][int(i)]), 6),
            "deviation_log1p": round(float(signal["spike_deviation_log1p"][int(i)]), 6),
            "scale_log1p": round(float(signal["spike_scale_log1p"][int(i)]), 6),
        } for i in event_indices]
        diagnostics = {
            "rows": int(len(rows)), "scored_points": int(len(finite)),
            "detected_count": int(np.sum(detected)),
            "event_episode_count": int(len(episodes)),
            "detected_up_count": int(np.sum(np.asarray(signal["spike_direction"], dtype=object) == "UP")),
            "detected_down_count": int(np.sum(np.asarray(signal["spike_direction"], dtype=object) == "DOWN")),
            "detected_pct_of_scored": round(float(np.sum(detected) / len(finite) * 100), 5) if len(finite) else None,
            "score_abs_p50_p90_p99_max": [round(float(x), 5) for x in np.quantile(np.abs(finite), [0.50, 0.90, 0.99, 1.0])] if len(finite) else [],
            "deviation_abs_p50_p90_p99": [round(float(x), 6) for x in np.quantile(np.abs(signal["spike_deviation_log1p"][np.isfinite(signal["spike_deviation_log1p"])]), [0.50, 0.90, 0.99])] if np.isfinite(signal["spike_deviation_log1p"]).any() else [],
            "top_events": events,
            "top_event_episodes": episode_summaries,
            "episode_grouping": "same direction; consecutive detected points grouped when gap <= 6 minutes",
            "formula": {"lookback_steps": 7, "minimum_history_steps": 5,
                        "scale": "max(1.4826*MAD(prior_step_log1p),0.015)",
                        "threshold_sigma": 3.0, "minimum_deviation_log1p": 0.05,
                        "current_point_added_after_scoring": True},
        }
        return {int(r["timestamp_ms"]): bool(detected[i]) for i, r in enumerate(rows)}, diagnostics

    @staticmethod
    def _impulses(rows: list[dict[str, Any]]) -> dict[int, bool]:
        # Backward-compatible helper used by tests and older integrations.
        return DualAIWorker._impulses_with_diagnostics(rows)[0]

    @staticmethod
    def _live_behavior_diagnostics(rows: list[dict[str, Any]]) -> dict[str, Any]:
        if not rows:
            return {"rows": 0}
        ts = np.asarray([int(row["timestamp_ms"]) for row in rows], dtype=np.int64)
        raw = np.asarray([float(row["value"]) for row in rows], dtype=np.float64)
        logv = np.log1p(np.maximum(raw, 0.0))
        latest_ts, latest_raw = int(ts[-1]), float(raw[-1])
        lookup = {int(t): float(v) for t, v in zip(ts, raw)}
        lags: dict[str, Any] = {}
        for minutes in (2, 4, 10, 20, 30, 60, 120):
            prior = lookup.get(latest_ts - minutes * 60_000)
            if prior is not None:
                lags[str(minutes)] = {
                    "prior_raw": round(float(prior), 3),
                    "change_raw": round(latest_raw - float(prior), 3),
                    "change_pct": round((latest_raw - float(prior)) / max(abs(float(prior)), 1.0) * 100.0, 5),
                    "change_log1p": round(float(logv[-1] - np.log1p(max(float(prior), 0.0))), 6),
                }
        windows: dict[str, Any] = {}
        for minutes in (10, 30, 60, 120):
            count = minutes // 2
            sample = logv[-count:]
            if len(sample) < max(3, count // 2):
                continue
            median = float(np.median(sample))
            x = np.arange(len(sample), dtype=np.float64)
            slope = float(np.polyfit(x, sample, 1)[0]) if len(sample) >= 3 else 0.0
            windows[str(minutes)] = {
                "n": int(len(sample)), "mean_log1p": round(float(np.mean(sample)), 6),
                "std_log1p": round(float(np.std(sample)), 6), "median_log1p": round(median, 6),
                "mad_log1p": round(float(np.median(np.abs(sample - median))), 6),
                "min_log1p": round(float(np.min(sample)), 6), "max_log1p": round(float(np.max(sample)), 6),
                "linear_slope_log1p_per_2m": round(slope, 7),
            }
        diffs = np.diff(ts)
        expected = int((latest_ts - int(ts[0])) // STEP_MS + 1) if len(ts) else 0
        return {
            "latest_raw": round(latest_raw, 3), "latest_log1p": round(float(logv[-1]), 6),
            "span_days": round(float((latest_ts - int(ts[0])) / 86_400_000), 4) if len(ts) > 1 else 0.0,
            "source_rows": int(len(ts)), "expected_slots_in_span": expected,
            "missing_slots_estimate": max(0, expected - len(ts)),
            "gap_count": int(np.sum(diffs != STEP_MS)),
            "max_gap_ms": int(np.max(diffs)) if len(diffs) else None,
            "exact_lag_changes": lags, "rolling_windows_log1p": windows,
            "diagnostic_note": "All lag comparisons require an exact canonical timestamp; no interpolation is used.",
        }

    def _settle_and_learn(self, sid: str, rows: list[dict[str, Any]],
                          impulse_map: dict[int | tuple[str, int], bool] | None = None, *,
                          evidence_by_time: dict[int, dict] | None = None,
                          unavailable=(), pending=None) -> tuple[int, int, dict[str, int], dict[str, int]]:
        # Settle newly arrived actuals, then drain the durable pending queue. This
        # recovers samples if a previous process stopped after settlement but before
        # the River learner and SQLite acknowledgement were both persisted.
        self._learn_errors = {}
        if pending is None:
            self.dual_state.settle(sid, rows)
            pending = self.dual_state.pending_river_updates(sid)
        updates_by_model = {key: 0 for key in config.profile(sid).tree_models}
        settled_by_model = {key: 0 for key in config.profile(sid).tree_models}
        self._learn_block_reasons = {key: {} for key in config.profile(sid).tree_models}
        self._last_learn_target_ms = {key: None for key in config.profile(sid).tree_models}

        def note_block(model_key: str, reason: str) -> None:
            counts = self._learn_block_reasons.setdefault(model_key, {})
            counts[reason] = int(counts.get(reason, 0)) + 1

        if sid in getattr(self, "_recovering", ()):
            for key in updates_by_model:
                note_block(key, "history_recovery")
            return 0, 0, updates_by_model, settled_by_model
        if evidence_by_time is None or impulse_map is None:
            for key in updates_by_model:
                note_block(key, "evidence_unavailable")
            return 0, 0, updates_by_model, settled_by_model
        if not pending:
            for key in updates_by_model:
                note_block(key, "no_pending_settlements")
            return 0, 0, updates_by_model, settled_by_model
        updates = excluded = 0
        for model_key in config.profile(sid).tree_models:
            if model_key in unavailable:
                # Preserve this model's ordered queue on transient archive errors.
                note_block(model_key, "archive_unavailable")
                continue
            try:
                river_path = getattr(self, "online", self.output) / f"river_{sid.lower()}_{model_key}_v5.joblib"
                model_rows = [row for row in pending if str(row["model_key"]) == model_key]
                if not model_rows:
                    continue
                river_model, count, last_target_ms = load_model_state(river_path)
                # Schema-v2 River files predate the timestamp watermark. Their persisted
                # update count can still reconcile the old save-before-ack crash window:
                # the file count minus SQLite's acknowledged count is the number of
                # oldest pending samples already applied by the previous worker.
                legacy_unacknowledged = (
                    max(0, count - self.dual_state.river_update_count(sid, model_key))
                    if last_target_ms <= 0 else 0
                )
                for forecast in model_rows:
                    target_ms = int(forecast["target_timestamp_ms"])
                    one_step = (bool(forecast.get("one_step"))
                                or target_ms-int(forecast["forecast_origin_ms"]) == STEP_MS)
                    if impulse_map.get(("pending", target_ms)):
                        # The durable queue stays ordered across restarts. Never
                        # advance the learner watermark past an unresolved target.
                        note_block(model_key, "pending_impulse_unresolved")
                        break
                    settled_by_model[model_key] += 1
                    # A horizon left over from a stopped worker is useful for
                    # inspection but is not a one-step River training target.
                    block_reason = None
                    if not one_step:
                        block_reason = "not_one_step"
                    elif int(forecast.get("model_version") or -1) != MODEL_VERSION:
                        block_reason = "model_version_mismatch"
                    elif impulse_map.get(target_ms):
                        block_reason = "impulse"
                    else:
                        block_reason = _learning_block(
                            evidence_by_time.get(target_ms, {}).get(model_key)
                        )
                    if block_reason:
                        self.dual_state.mark_river_updated(sid, model_key, target_ms, True)
                        note_block(model_key, block_reason)
                        excluded += 1
                        continue
                    # The model file and watermark are replaced atomically. If the
                    # process died before the SQLite acknowledgement, acknowledge the
                    # already-applied sample without learning it a second time.
                    if target_ms <= last_target_ms:
                        self.dual_state.mark_river_updated(sid, model_key, target_ms, False)
                        note_block(model_key, "already_applied_reconciled")
                        continue
                    if legacy_unacknowledged > 0:
                        self.dual_state.mark_river_updated(sid, model_key, target_ms, False)
                        legacy_unacknowledged -= 1
                        note_block(model_key, "legacy_update_reconciled")
                        continue
                    features = json.loads(forecast["features_json"])
                    actual_log = math.log1p(max(float(forecast["actual"]), 0.0))
                    # The stored expected_log already includes the River correction.
                    # Train River against the *batch* model residual, otherwise the
                    # learner is asked to undo its own previous prediction and
                    # persistent bias is systematically under-corrected.
                    batch_expected_log = (float(forecast["expected_log"])
                                          - float(forecast["river_correction_log"]))
                    residual = actual_log - batch_expected_log
                    learn_residual(river_model, features, residual)
                    count += 1
                    last_target_ms = target_ms
                    save_model(river_path, river_model, count, last_target_ms)
                    self.dual_state.mark_river_updated(sid, model_key, target_ms, False)
                    updates += 1
                    updates_by_model[model_key] += 1
                    self._last_learn_target_ms[model_key] = target_ms
                    note_block(model_key, "learned")
            except Exception as exc:
                self._learn_errors[model_key] = f"settlement {type(exc).__name__}: {exc}"[:160]
                note_block(model_key, "learning_error")
        return updates, excluded, updates_by_model, settled_by_model

    SELECTION_MIN_PAIRED = 200
    SELECTION_HYSTERESIS = 0.03
    FEATURE_SELECTION_MIN_AVAILABLE_PCT = 95.0
    FEATURE_SELECTION_MIN_WEEKLY_PATTERN_PCT = 75.0

    @classmethod
    def _feature_selection_gate(cls, health: dict[str, Any] | None) -> dict[str, Any]:
        if not isinstance(health, dict):
            return {
                "allowed": False, "reason": "feature_health_unavailable",
                "overall_available_pct": None, "weekly_pattern_available_pct": None,
                "minimum_overall_pct": cls.FEATURE_SELECTION_MIN_AVAILABLE_PCT,
                "minimum_weekly_pattern_pct": cls.FEATURE_SELECTION_MIN_WEEKLY_PATTERN_PCT,
                "missing_features": [],
            }
        overall = health.get("available_pct")
        groups = health.get("groups") or {}
        weekly = (groups.get("weekly_pattern") or {}).get("available_pct")
        reasons = []
        if not isinstance(overall, (int, float)) or not math.isfinite(float(overall)) or float(overall) < cls.FEATURE_SELECTION_MIN_AVAILABLE_PCT:
            reasons.append("overall_feature_availability_below_threshold")
        if weekly is not None and (
            not isinstance(weekly, (int, float)) or not math.isfinite(float(weekly))
            or float(weekly) < cls.FEATURE_SELECTION_MIN_WEEKLY_PATTERN_PCT
        ):
            reasons.append("weekly_pattern_availability_below_threshold")
        return {
            "allowed": not reasons,
            "reason": "eligible" if not reasons else "|".join(reasons),
            "overall_available_pct": float(overall) if isinstance(overall, (int, float)) else None,
            "weekly_pattern_available_pct": float(weekly) if isinstance(weekly, (int, float)) else None,
            "minimum_overall_pct": cls.FEATURE_SELECTION_MIN_AVAILABLE_PCT,
            "minimum_weekly_pattern_pct": cls.FEATURE_SELECTION_MIN_WEEKLY_PATTERN_PCT,
            "missing_features": list(health.get("missing_features") or []),
        }

    def _active_model_decision(self, sid: str, report: dict[str, Any], comparison: dict[str, Any],
                               prior: dict[str, Any] | None = None, *,
                               feature_health: dict[str, Any] | None = None) -> tuple[str, dict[str, Any]]:
        series_report = next(r for r in report["series"] if r["series_id"] == sid)
        models = list(config.profile(sid).tree_models)
        metrics = {m["model_key"]: m for m in comparison.get("metrics", []) if m["series_id"] == sid}
        offline = str(series_report.get("winner_by_selection_pinball")
                      or series_report["winner_by_holdout_pinball"])
        if offline not in models:
            offline = models[0]
        prior = prior or {}
        current_generation = str(series_generation(report, sid) or "legacy")
        prior_active = (prior.get("model_selection_policy") or {}).get("preferred_model") or prior.get("active_model")
        prior_generation = str(prior.get("model_generation_id") or "")
        generation_matches = bool(
            prior_active in models
            and prior_generation == current_generation
        )
        feature_gate = self._feature_selection_gate(feature_health)
        if not feature_gate["allowed"]:
            if generation_matches:
                active = str(prior_active)
                reason = "live_selection_blocked_feature_health_keep_incumbent"
                basis = "incumbent_hold"
            else:
                active = offline
                reason = "live_selection_blocked_feature_health_offline_fallback"
                basis = "offline_validation_pinball"
            return active, {
                "active_model": active, "preferred_model": active,
                "offline_winner": offline, "incumbent_model": str(prior_active) if generation_matches else None,
                "decision_reason": reason, "current_basis": basis,
                "selection_metric": "feature_health_gate_before_live_selection",
                "feature_gate": feature_gate,
                "live_selection_allowed": False,
            }
        if sid not in SHAD_SERIES and not config.profile(sid).max_sample_gap_seconds:
            if all(metrics.get(key, {}).get("n", 0) >= 200 for key in models):
                active = min(models, key=lambda key: metrics[key]["mean_pinball_loss"])
                basis = "paired_live"
            else:
                active = offline
                basis = "offline_validation_pinball"
            return active, {
                "active_model": active,
                "live_minimum_settled_per_candidate": 200,
                "selection_metric": "mean_pinball_loss",
                "current_basis": basis,
                "feature_gate": feature_gate,
                "live_selection_allowed": True,
            }
        counts = {key: int(metrics.get(key, {}).get("selection_n") or 0) for key in models}
        losses = {key: metrics.get(key, {}).get("selection_mean_pinball_loss") for key in models}
        live_ready = (
            all(count >= self.SELECTION_MIN_PAIRED for count in counts.values())
            and all(isinstance(loss, (int, float)) and math.isfinite(float(loss))
                    for loss in losses.values())
        )
        live_winner = min(models, key=lambda key: float(losses[key])) if live_ready else None
        if not live_ready:
            if generation_matches:
                active = str(prior_active)
                reason = "live_evidence_insufficient_keep_incumbent"
                basis = "incumbent_hold"
            else:
                active = offline
                reason = "offline_validation_fallback"
                basis = "offline_validation_pinball"
        elif generation_matches:
            incumbent = str(prior_active)
            incumbent_loss = float(losses[incumbent])
            best_loss = float(losses[live_winner])
            basis = "paired_live_non_impulse"
            if live_winner == incumbent:
                active = incumbent
                reason = "incumbent_leads_paired_live"
            elif best_loss < incumbent_loss * (1.0 - self.SELECTION_HYSTERESIS):
                active = str(live_winner)
                reason = "challenger_exceeds_hysteresis_margin"
            else:
                active = incumbent
                reason = "incumbent_within_hysteresis_margin"
        else:
            active = (live_winner if float(losses[live_winner]) < float(losses[offline]) *
                      (1.0 - self.SELECTION_HYSTERESIS) else offline)
            reason = "paired_live_selection" if active != offline else "offline_winner_within_margin"
            basis = "paired_live_non_impulse"
        return active, {
            "active_model": active,
            "live_minimum_paired_n": self.SELECTION_MIN_PAIRED,
            "paired_n": counts,
            "paired_losses": losses,
            "preferred_model": active,
            "selection_metric": "selection_mean_pinball_loss",
            "selection_basis": "paired settled non-impulse processed one-step live forecasts",
            "hysteresis_relative_margin": self.SELECTION_HYSTERESIS,
            "incumbent_model": str(prior_active) if generation_matches else None,
            "offline_winner": offline,
            "decision_reason": reason,
            "current_basis": basis,
            "feature_gate": feature_gate,
            "live_selection_allowed": True,
        }

    def _active_model(self, sid: str, report: dict[str, Any], comparison: dict[str, Any],
                      prior: dict[str, Any] | None = None,
                      feature_health: dict[str, Any] | None = None) -> str:
        return self._active_model_decision(
            sid, report, comparison, prior, feature_health=feature_health
        )[0]

    def _forecast_candidate_horizon(self, sid: str, model_key: str,
                                    own: list[dict[str, Any]], peer: list[dict[str, Any]],
                                    latest: int, report: dict[str, Any] | None = None,
                                    horizon: int = 10, *, context=None) -> list[dict[str, Any]]:
        """Recursive forecast from the target signal alone."""
        report = report or {}
        model_path = model_artifact_path(self.output, sid, model_key, report)
        river_path = getattr(self, "online", self.output) / f"river_{sid.lower()}_{model_key}_v5.joblib"
        from ai_engine.generation_state import verify_candidate
        verify_candidate(model_path,report,sid,model_key)
        payload = self._batch_payload(model_path)
        if (not isinstance(payload, dict)
                or int(payload.get("model_version", -1)) != MODEL_VERSION
                or int(payload.get("feature_version", -1)) != FEATURE_VERSION
                or not config.profile(sid).matches(payload)
                or payload.get("series_id") != sid
                or payload.get("model_key") != model_key):
            raise RuntimeError(f"Model artifact contract mismatch for {sid}/{model_key}")
        expected_generation = str(series_generation(report, sid) or "")
        if expected_generation and payload.get("model_generation_id") != expected_generation:
            raise RuntimeError(
                f"Model generation mismatch for {sid}/{model_key}: "
                f"report={expected_generation}, artifact={payload.get('model_generation_id')}"
            )
        try:
            river_model, river_count = load_model(river_path)
        except RuntimeError as exc:
            self._learn_errors[model_key] = str(exc)[:150]
            river_model,river_count = None,0
        river_applied = river_count > 0
        # Sessions have shown persistent early interval undercoverage in live logs.
        # Begin guarded online calibration once 40 settled, non-impulse samples
        # exist; keep the default 60-sample gate for the more stable Traffic.
        pad50, pad80, calibration_n = self.dual_state.calibration_pads(
            sid, model_key, model_version=MODEL_VERSION,
            minimum_samples=config.profile(sid).online_calibration_samples,
        )

        own_ts = [int(row["timestamp_ms"]) for row in own]
        if context is None:
            from ai_engine.normal_context import build_context
            gap = config.profile(sid).max_sample_gap_seconds
            context = build_context(own_ts, (row["value"] for row in own),
                                    breaks=source_breaks(own, gap) if gap else None, observations=own)
        own_values = list(context.clean)
        results: list[dict[str, Any]] = []
        from ai_engine.adaptive import river_gain
        gain = river_gain(payload,river_count,self.dual_state,sid,model_key)
        river_applied = gain > 0
        # Each step already restores its own local anchor, including the
        # previous predicted median. A fixed offset would compound recursively.
        for step in range(1, max(1, int(horizon)) + 1):
            origin = int(own_ts[-1])
            profile = config.profile(sid)
            model_features = live_feature_dict(own_ts, own_values, [], [], context=context,
                                               max_gap_seconds=profile.max_sample_gap_seconds,
                                               irregular=bool(profile.max_sample_gap_seconds))
            river_features = river_feature_dict(model_features, config.profile(sid).feature_names)
            correction = gain * predict_correction(river_model, river_features) if gain else 0.
            prediction = predict_live_payload(
                payload, model_key, model_features, correction,
                pad50_override=pad50, pad80_override=pad80,
            )
            target = origin + STEP_MS
            row = {
                "target_timestamp_ms": target,
                # A recursive WAN step is not a new observed origin.
                "forecast_origin_ms": int(latest if profile.max_sample_gap_seconds else origin),
                **prediction,
                "features": river_features,
                "river_applied": river_applied,
                "calibration_samples": calibration_n,
                "online_pad50_log": pad50,
                "online_pad80_log": pad80,
                "forecast_horizon_steps": step,
            }
            results.append(row)
            # Recursive median path: each predicted point becomes context for the
            # next two-minute step. On the next live cycle, all still-future points
            # are rebuilt from the newly arrived actual observation.
            own_ts.append(target)
            own_values.append(max(0.0, float(np.expm1(prediction["expected_log"]))))
        return results

    def _shadow(self, sid, report, timestamps, values):
        """One-step frozen pre-upgrade batch comparator, isolated from live ledgers."""
        generation = report.get("shadow_generation")
        if not generation or not generation.isalnum():
            return {}
        from ai_engine.generation_state import verify_candidate
        from ai_engine.legacy_context import normal_context
        result = {}
        try:
            path = self.output / "generations" / generation / "report.json"
            previous = json.loads(path.read_text(encoding="utf8"))
            if (previous.get("model_version"), previous.get("feature_version")) != FROZEN_SHADOW_SCHEMA:
                return {}
            clean, _ = normal_context(timestamps, values)
            features = live_feature_dict(timestamps, clean, [], [], legacy=True)
            for key in config.profile(sid).tree_models:
                artifact = model_artifact_path(self.output, sid, key, previous)
                verify_candidate(artifact, previous, sid, key)
                payload = self._batch_payload(artifact)
                prediction = predict_live_payload(payload, key, features)
                result[key] = max(0., math.expm1(prediction["expected_log"]))
        except Exception as exc:
            print("Shadow comparison unavailable", sid, str(exc)[:120], flush=True)
            try:
                log_event("shadow_comparison_unavailable", graph_name=graph_name_for_series(sid),
                          series_id=sid, level="warning", source="ai_worker",
                          message=f"{type(exc).__name__}: {exc}"[:500])
            except Exception:
                pass
        return result

    def _bind_online(self):
        from ai_engine.generation_state import active_state
        try:
            directory = active_state(self.output)
        except json.JSONDecodeError:
            # Never write an unknown generation into legacy ledgers.
            if not hasattr(self, "online"):
                self.online = None
            return
        if directory != getattr(self, "online", None):
            comparison = DualStateStore(directory / "dual_comparison_v5.sqlite")
            selected = AIStateStore(directory / "ai_state_v5.sqlite")
            self.dual_state, self.selected_state, self.online = comparison, selected, directory

    def cycle(self, unchanged=()) -> dict[str, Any]:
        from ai_engine.generation_lock import generation_lock
        with generation_lock(self.output, wait_seconds=10):
            self._bind_online()
            return self._cycle(unchanged)


    def _cycle(self, unchanged=()) -> dict[str, Any]:
        cycle_started = time.perf_counter()
        self.output.mkdir(parents=True, exist_ok=True)
        settlement_timings: dict[str, float] = {}
        forecast_timings: dict[str, float] = {}
        training_reason = self._training_reason()
        refresh_reasons = ("detected_model_drift", "scheduled_refresh", "restore_missing_signal", "profile_changed")
        previous_status = self._read_worker_status()
        previous_auto = previous_status.get("auto_training") or {}
        retry_after = int(previous_auto.get("retry_after_ms") or 0)
        if (previous_auto.get("status") == "failed" and retry_after > int(time.time() * 1000)
                and not training_reason):
            auto_training: dict[str, Any] = {
                **previous_auto, "status": "failed",
                "message": "Automatic retraining is waiting for its retry cooldown",
            }
        else:
            auto_training = {"status": "not_due", "reason": None}
        if getattr(self, "_fit", None) is not None:
            auto_training = dict(self._fit_status)
            if self._fit.done():
                try:
                    self._fit.result()
                    auto_training.update(status="completed", finished_at_ms=int(time.time()*1000))
                except Exception as exc:
                    now = int(time.time()*1000)
                    retry_delay = self._training_retry_delay_ms(exc)
                    auto_training.update(
                        status="failed", failed_at_ms=now,
                        retry_after_ms=now+retry_delay, retry_delay_ms=retry_delay,
                        failure_class=("guarded_sample_insufficiency"
                                       if retry_delay > self.TRAINING_RETRY_COOLDOWN_MS else "training_error"),
                        error=str(exc)[:500],
                    )
                    try:
                        log_event("auto_training_failed", level="error", source="ai_worker",
                                  message=f"{type(exc).__name__}: {exc}"[:500],
                                  reason=training_reason, retry_delay_ms=retry_delay,
                                  graph_names=[graph_name_for_series(sid) for sid in self._training_scope])
                    except Exception:
                        pass
                self._fit = None
        elif training_reason:
            progress = self.output / "dual_worker_training_progress.json"
            auto_training = dict(status="running", reason=training_reason,
                                 started_at_ms=int(time.time()*1000), days=self.days)
            if training_reason == "scheduled_refresh":
                auto_training.update(interval_hours=self._effective_interval/3_600_000,
                                     driver=self._schedule_driver,
                                     policy="adaptive" if self._schedule_driver else "standard")
            if self.report_path.exists() and training_reason in refresh_reasons:
                auto_training["series_ids"] = self._training_scope
                self._fit_status = dict(auto_training)
                self._fit = self._pool.submit(train_all, self.days, self.root, progress_file=progress,
                                              series_ids=self._training_scope)
            else:
                # A cold start has no compatible generation to serve.
                self._write_worker_status(dict(status="retraining", phase="batch_model_retraining",
                                               timestamp_ms=auto_training["started_at_ms"],
                                               auto_training=auto_training, series={}))
                try:
                    train_all(self.days, self.root, progress_file=progress)
                    self._bind_online()
                    auto_training.update(status="completed", finished_at_ms=int(time.time()*1000))
                except Exception as exc:
                    now = int(time.time()*1000)
                    retry_delay = self._training_retry_delay_ms(exc)
                    auto_training.update(
                        status="failed", failed_at_ms=now,
                        retry_after_ms=now+retry_delay, retry_delay_ms=retry_delay,
                        failure_class=("guarded_sample_insufficiency"
                                       if retry_delay > self.TRAINING_RETRY_COOLDOWN_MS else "training_error"),
                        error=str(exc)[:500],
                    )
                    try:
                        log_event("auto_training_failed", level="error", source="ai_worker",
                                  message=f"{type(exc).__name__}: {exc}"[:500],
                                  reason=training_reason, retry_delay_ms=retry_delay, cold_start=True,
                                  graph_names=[graph_name_for_series(sid) for sid in SERIES])
                    except Exception:
                        pass
                    self._write_worker_status(dict(status="retraining_failed", timestamp_ms=now,
                                                   auto_training=auto_training, series={}))
                    raise
        if not self.report_path.is_file():
            waiting = {
                "timestamp_ms": int(time.time() * 1000),
                "engine_version": ENGINE_VERSION,
                "status": "waiting_for_batch_models",
                "phase": "training_retry_cooldown" if auto_training.get("status") == "failed" else "model_report_missing",
                "auto_training": auto_training,
                "batch_training": {"status": "unavailable"},
                "series": {},
                "message": "No complete batch model generation is available yet",
            }
            self._write_worker_status(waiting)
            return waiting
        report = json.loads(self.report_path.read_text(encoding="utf-8"))
        if (int(report.get("feature_version", -1)) != FEATURE_VERSION
                or int(report.get("model_version", -1)) != MODEL_VERSION):
            raise RuntimeError("Incompatible model generation; complete retraining required")
        # Reuse only successful, current results from this process and generation.
        # Startup, resync, a changed report or a failed read always gets a full pass.
        reuse = {}
        now = int(time.time()*1000)
        if (unchanged and not training_reason and auto_training["status"] == "not_due"
                and previous_status.get("worker_session_id") == getattr(self, "session_id", None)
                and not getattr(self, "_status_write_failures", 0)):
            for sid in unchanged:
                prior = (previous_status.get("series") or {}).get(sid) or {}
                if (prior.get("status") == "ready" and report.get("model_generation_id")
                         and prior.get("model_generation_id") == series_generation(report, sid)
                        and is_current(prior.get("latest_timestamp_ms"), now, *timing(self.registry[sid]))):
                    reuse[sid] = prior
        self._read_failures = {}
        load_timings = {}
        comparison_before = self.dual_state.comparison(7, model_version=MODEL_VERSION)
        summary: dict[str, Any] = {
            "timestamp_ms": int(time.time() * 1000), "engine_version": ENGINE_VERSION,
            "mode": "shadow_dual_candidate_river_online", "series": {},
            "auto_training": auto_training,
            "batch_training": {
                "status": "ready", "trained_at_ms": int(report.get("trained_at_ms", 0)) or None,
                "retrain_interval_hours": getattr(self,"_effective_interval",self.retrain_ms) / 3_600_000,
                "retrain_due_at_ms": getattr(self, "_next_due", int(report.get("trained_at_ms", 0)) + self.retrain_ms),
                "retrain_trigger": "adaptive schedule or detected drift",
                "schedule_driver": self._schedule_driver,
                "training_window_days": self.days,
            },
        }
        trained_series = {r["series_id"]: r for r in report.get("series", [])}
        for sid in SERIES:
            try:
                trained = trained_series.get(sid)
                if sid in getattr(self, "_recovering", ()):
                    summary["series"][sid] = dict(status="recovering_history", forecast_horizon_points=0)
                    continue
                if not trained or not config.profile(sid).matches(trained):
                    summary["series"][sid] = dict(status="training_required",
                        reason=report.get("unavailable", {}).get(sid) or "Missing or incompatible model profile")
                    continue
                if sid in reuse:
                    summary["series"][sid] = dict(reuse[sid], reused=True, river_updates_this_cycle=0,
                        selected_forecasts_settled=0, candidate_forecasts_settled=0,
                        impulse_samples_excluded=0, settled_by_model_this_cycle={},
                        river_updates_by_model_this_cycle={})
                    if sid in (previous_status.get("episodes") or {}):
                        summary.setdefault("episodes", {})[sid] = previous_status["episodes"][sid]
                    continue
                # Acquire each graph just before processing it. A slow sibling
                # must not age an already-captured snapshot while it waits.
                load_started = time.perf_counter()
                try:
                    own = read_live_rows(self.registry[sid], self.root, int(time.time()*1000))
                except Exception as exc:
                    error = self._read_failures[sid] = f"{type(exc).__name__}: {exc}"[:240]
                    summary["series"][sid] = dict(status="source_unavailable", reason=error,
                        error_stage="source", source_busy=".snapshot.lock" in error)
                    continue
                finally:
                    load_timings[sid] = round((time.perf_counter()-load_started)*1000, 2)
                if sid in report.get("unavailable", {}):
                    summary["series"][sid] = {"status":"waiting_for_history","reason":report["unavailable"][sid]}
                    continue
                gap_seconds = config.profile(sid).max_sample_gap_seconds
                if not own or (len(own) < 61 and (not gap_seconds or
                        own[-1]["timestamp_ms"] - own[0]["timestamp_ms"] < 60*STEP_MS)):
                    summary["series"][sid] = {"status": "insufficient_history", "rows": len(own)}
                    continue
                settlement_started = time.perf_counter()
                impulse_map, impulse_diagnostics = self._impulses_with_diagnostics(own)
                from ai_engine.normal_context import build_context
                breaks = source_breaks(own, gap_seconds)
                context = build_context((r["timestamp_ms"] for r in own), (r["value"] for r in own),
                                        breaks=breaks if gap_seconds else None, observations=own)
                until = int(own[-1]["timestamp_ms"])
                impulse_map.update(dict.fromkeys(context.blocked, True))
                impulse_map.update({("pending", t): True for t in context.pending})
                impulse_diagnostics["protected_latest"] = until in context.blocked
                impulse_diagnostics["deferred_slots"] = len(context.pending)
                # Delayed labels can clear a suspected impulse only. They cannot
                # override a measured change or a model's own issued event.
                for t in context.decisions:
                    if context.label(t, until) in ("EXPECTED_TREND", "RECOVERY"):
                        impulse_map[t] = False
                evidence_by_time = {}
                unavailable = set(config.profile(sid).tree_models)
                self.dual_state.settle(sid, own)
                pending = self.dual_state.pending_river_updates(sid)
                try:
                    from ai_engine.episodes import analyze
                    # The durable queue, not a process-local restart flag, defines
                    # the recovery window. Never invent evidence outside the snapshot.
                    since = until - 86400000
                    if pending:
                        since = max(int(own[0]["timestamp_ms"]), min(since, int(pending[0]["target_timestamp_ms"])))
                    analysis = analyze(own,since,until,root=self.root,sid=sid)
                    unavailable = set(analysis["unavailable"])
                    for point in analysis["points"]:
                        evidence_by_time[point["t"]] = point["bands"]
                        if point.get("change") or point.get("gap"):
                            impulse_map[point["t"]] = True
                    recent = [p for p in analysis["points"] if p["t"] > until-86400000]
                    scores = _interval_scores({p["t"]: p["bands"] for p in recent},
                                              {p["t"]: p["value"] for p in recent}, config.profile(sid).models)
                    summary.setdefault("episodes",{})[sid] = dict(
                        latest=analysis["points"][-1] if analysis["points"] else {},
                        day=scores, observed_slots=len(recent),
                        recent=analysis["events"][-4:],unavailable=analysis["unavailable"])
                except Exception as exc:
                    unavailable = set(config.profile(sid).tree_models)
                    summary.setdefault("episodes",{})[sid] = dict(error=type(exc).__name__)
                live_behavior = self._live_behavior_diagnostics(own)
                live_behavior["source_timestamp_ms"] = own[-1].get("source_timestamp_ms")
                live_behavior["source_lag_seconds"] = own[-1].get("source_lag_seconds")
                live_behavior["input_value"] = float(context.clean[-1])
                live_behavior["guard"] = context.describe(until)
                river_updates, impulse_excluded, river_updates_by_model, settled_by_model = self._settle_and_learn(
                    sid, own, impulse_map, evidence_by_time=evidence_by_time, unavailable=unavailable, pending=pending)
                outcomes = self.dual_state.river_outcomes(sid, until)
                continuity = self.dual_state.one_step_status(sid, until, config.profile(sid).tree_models)
                prior = (previous_status.get("series") or {}).get(sid) or {}
                reasons = {}
                for key in config.profile(sid).tree_models:
                    if key in outcomes:
                        continue
                    reason = continuity[key]
                    if reason in ("version_mismatch", "unknown_issue_time", "missing_receipt", "late_forecast"):
                        reasons[key] = reason
                        continue
                    expected_origin = until - STEP_MS
                    if gap_seconds:
                        own_slots = [int(r["timestamp_ms"]) for r in own]
                        if until in own_slots and own_slots.index(until) > 0:
                            expected_origin = own_slots[own_slots.index(until) - 1]
                    if expected_origin not in context.raw:
                        reason = ("no_adjacent_observation" if gap_seconds and until not in breaks else "source_gap")
                    elif prior.get("latest_timestamp_ms") == expected_origin:
                        if key in (prior.get("model_errors") or {}):
                            reason = "prior_model_error"
                        elif prior.get("status") in ("source_stale", "waiting_for_contiguous_source"):
                            reason = prior["status"]
                        elif prior.get("model_generation_id") and prior["model_generation_id"] != series_generation(report, sid):
                            reason = "generation_changed"
                    elif prior.get("latest_timestamp_ms") == until:
                        reason = ((prior.get("impulse_diagnostics") or {}).get("missing_forecast_reason") or {}).get(key, reason)
                    reasons[key] = reason
                impulse_diagnostics.update(one_step=continuity, missing_forecast_reason=reasons)
                impulse_diagnostics["learn_block_reasons"] = {
                    key: dict(counts) for key, counts in getattr(self, "_learn_block_reasons", {}).items()
                }
                impulse_diagnostics["river_eligibility"] = {
                    key: ("archive_unavailable" if key in unavailable else
                          "failed" if key in self._learn_errors else
                          "learned" if outcomes.get(key) == "learned" else
                          "no_forecast" if key not in outcomes else
                          "deferred" if outcomes[key] == "deferred" else
                          "guard" if until in context.blocked else
                          "impulse" if impulse_map.get(until) else
                          _learning_block(evidence_by_time.get(until, {}).get(key)) or outcomes[key])
                    for key in config.profile(sid).tree_models
                }
                state_after_learning = self.dual_state.series_states(sid)
                selected_settled = self.selected_state.settle_many(sid, own)
                for settled_row in selected_settled:
                    slot = int(settled_row["target_timestamp_ms"])
                    actual_log = math.log1p(max(float(settled_row["actual"]), 0.0))
                    residual = actual_log - float(settled_row["expected_log"])
                    width = max((float(settled_row["upper_80_log"]) - float(settled_row["lower_80_log"])) / 2.563, 0.015)
                    self.selected_state.update_settled_z(sid, slot, residual / width)
                    if impulse_map.get(slot, False):
                        self.selected_state.mark_calibration_excluded(sid, slot)
                    else:
                        self.selected_state.update_error_state(sid, slot, abs(residual))
                settlement_timings[sid] = round((time.perf_counter() - settlement_started) * 1000, 2)
                own_ts = [int(r["timestamp_ms"]) for r in own]
                own_values = [float(r["value"]) for r in own]
                latest = own_ts[-1]
                checked = int(time.time()*1000)
                lag, grace = timing(self.registry[sid])
                fresh = is_current(latest, checked, lag, grace)
                live_behavior["clock"] = dict(checked_ms=checked, lag_seconds=lag, grace_seconds=grace,
                    due_ms=due_slot(checked, lag), state=freshness(latest, checked, lag, grace))
                # A missing source slot must not take down predictions for the OTHER
                # series. Settlement and River updates above remain durable; resume
                # forecasting this series once a complete 61-point window returns.
                if gap_seconds:
                    live_behavior.update(gap_count=len(breaks), max_sample_gap_seconds=gap_seconds,
                                         empty_model_slots=live_behavior.pop("missing_slots_estimate", None))
                # Native irregular series need only real observed history; the
                # regular 61-slot contiguous gate stays for 2-minute series.
                window_ready = (len(own_ts) >= 2) if gap_seconds else feature_window_ready(own_ts, gap_seconds, breaks)
                if not window_ready:
                    if gap_seconds:
                        missing = []
                    else:
                        recent = set(feature_grid(own_ts[-61:], gap_seconds, breaks)[0])
                        missing = [latest-i*STEP_MS for i in range(60, 0, -1) if latest-i*STEP_MS not in recent]
                    forecast_timings[sid] = 0.0
                    summary["series"][sid] = {
                        "status": "waiting_for_contiguous_source",
                        "rows": len(own), "latest_timestamp_ms": latest,
                        "river_updates_this_cycle": river_updates,
                        "candidate_forecasts_settled": sum(settled_by_model.values()),
                        "impulse_samples_excluded": impulse_excluded,
                        "forecast_horizon_points": 0,
                        "source_gap_in_recent_61_points": True,
                        "missing_recent_slots": len(missing),
                        "latest_missing_slot_ms": missing[-1] if missing else None,
                        "impulse_diagnostics": impulse_diagnostics,
                        "live_behavior": live_behavior,
                        "message": "Recent input window contains a gap beyond the configured sample interval",
                    }
                    continue
                forecast_started = time.perf_counter()
                model_errors = dict(self._learn_errors)
                forecasts: dict[str, list[dict[str, Any]]] = {}
                shadow = self._shadow(sid, report, own_ts, own_values) if fresh else {}
                for model_key in config.profile(sid).tree_models:
                    try:
                        model_rows = self._forecast_candidate_horizon(
                            sid, model_key, own, [], latest, report, horizon=10, context=context
                        )
                        if fresh:
                            from ai_engine.adaptive import calibrate
                            keys = ("lower_80_log","lower_50_log","expected_log","upper_50_log","upper_80_log")
                            bands = [[max(0., math.expm1(r[k])) for k in keys] for r in model_rows]
                            adjusted = calibrate(self.root,sid,model_key,latest,series_generation(report, sid),
                                bands,dict(zip(own_ts,own_values)),trained.get("trained_at_ms"),
                                auto_training["status"]=="running" and sid in auto_training.get("series_ids", SERIES),
                                context=context, observations=own)
                            for row,band in zip(model_rows,adjusted):
                                for k,v in zip(keys,band):
                                    if k!="expected_log":
                                        row[k]=math.log1p(v)
                        if not model_rows or model_rows[0]["target_timestamp_ms"] != latest + STEP_MS or model_rows[0]["forecast_origin_ms"] != latest:
                            raise ValueError("Invalid one-step forecast origin or target")
                        forecasts[model_key] = model_rows
                        if fresh:
                            # Refresh all future targets. The point that has become actual
                            # was settled above and is never overwritten by this upsert.
                            written=self.dual_state.upsert_future_forecasts(sid, model_key, model_rows)
                            if written:
                                from ai_engine.band_evidence import record
                                record(self.root,sid,model_key,latest,series_generation(report, sid),adjusted[0],own,
                                        context=context, shadow=shadow.get(model_key), following=adjusted[1:])
                    except Exception as exc:
                        forecasts.pop(model_key,None)
                        model_errors[model_key] = f"{type(exc).__name__}: {exc}"[:160]
                model_errors.update(self._learn_errors)
                if not forecasts:
                    summary["series"][sid] = dict(status="failed",error_stage="model_pipeline",model_errors=model_errors,latest_timestamp_ms=latest,
                                                  live_behavior=live_behavior, impulse_diagnostics=impulse_diagnostics)
                    continue
                forecast_timings[sid] = round((time.perf_counter() - forecast_started) * 1000, 2)
                feature_candidates = [
                    _feature_diagnostic(rows[0].get("features") or {}, config.profile(sid).feature_names)[0]
                    for rows in forecasts.values() if rows
                ]
                feature_health_for_selection = (
                    min(feature_candidates, key=lambda item: (
                        float(item.get("available_pct") or 0.0),
                        float((item.get("groups") or {}).get("weekly_pattern", {}).get("available_pct") or 0.0),
                    )) if feature_candidates else None
                )
                active, selection_policy = self._active_model_decision(
                    sid, report, comparison_before, prior=prior,
                    feature_health=feature_health_for_selection,
                )
                if active not in forecasts:
                    active = next(iter(forecasts))
                    selection_policy = {**selection_policy, "active_model": active,
                                        "decision_reason": "selected_model_forecast_unavailable"}
                chosen = forecasts[active][0]
                feature_health, feature_probe = _feature_diagnostic(chosen.get("features") or {}, config.profile(sid).feature_names)
                if fresh:
                    selected_row = {
                        "target_timestamp_ms": chosen["target_timestamp_ms"],
                        "forecast_origin_ms": latest,
                        "expected_log": chosen["expected_log"],
                        "lower_50_log": chosen["lower_50_log"],
                        "upper_50_log": chosen["upper_50_log"],
                        "lower_80_log": chosen["lower_80_log"],
                        "upper_80_log": chosen["upper_80_log"],
                        "model_z": None, "actual": None, "model_version": MODEL_VERSION,
                    }
                    self.selected_state.insert_forecasts(sid, [selected_row])
                self.selected_state.set_model_state(
                    sid, trained_at_ms=int(next(r for r in report["series"] if r["series_id"] == sid)["trained_at_ms"]),
                    last_processed_slot_ms=latest,
                )
                river_cards: dict[str, Any] = {}
                candidate_state_rows = {
                    row["model_key"]: row for row in state_after_learning
                }
                for model_key in config.profile(sid).tree_models:
                    try:
                        river_path = getattr(self, "online", self.output) / f"river_{sid.lower()}_{model_key}_v5.joblib"
                        if river_path.is_file():
                            _river_model, persisted_updates, last_update_ms = load_model_state(river_path)
                            stat = river_path.stat()
                            river_cards[model_key] = {
                                "file_exists": True,
                                "updates_persisted": int(persisted_updates),
                                "last_update_target_timestamp_ms": int(last_update_ms) or None,
                                "last_learn_age_slots": max(0, (until - int(last_update_ms)) // STEP_MS) if last_update_ms else None,
                                "file_modified_at_ms": int(stat.st_mtime * 1000),
                                "file_size_bytes": int(stat.st_size),
                                "sqlite_acknowledged_updates": int(candidate_state_rows.get(model_key, {}).get("river_updates", 0)),
                                "learn_block_reasons": dict(getattr(self, "_learn_block_reasons", {}).get(model_key, {})),
                            }
                        else:
                            river_cards[model_key] = {
                                "file_exists": False, "updates_persisted": 0,
                                "last_update_target_timestamp_ms": None,
                                "last_learn_age_slots": None,
                                "file_modified_at_ms": None, "file_size_bytes": 0,
                                "sqlite_acknowledged_updates": int(candidate_state_rows.get(model_key, {}).get("river_updates", 0)),
                                "learn_block_reasons": dict(getattr(self, "_learn_block_reasons", {}).get(model_key, {})),
                            }
                    except Exception as exc:
                        river_cards[model_key] = {"status":"unavailable"}
                        model_errors.setdefault(model_key, type(exc).__name__)
                selected_state_rows = {
                    row["series_id"]: row for row in self.selected_state.status().get("models", [])
                }
                adaptation = selected_state_rows.get(sid, {})
                summary["series"][sid] = {
                    "status": ("partial" if model_errors or unavailable.intersection(config.profile(sid).tree_models) else "ready") if fresh else "source_stale", "rows": len(own),
                    "latest_timestamp_ms": latest, "active_model": active,
                    "candidate_models": list(forecasts), "model_errors": model_errors,
                    "river_updates_this_cycle": river_updates,
                    "selected_forecasts_settled": len(selected_settled),
                    "candidate_forecasts_settled": sum(settled_by_model.values()),
                    "settled_by_model_this_cycle": settled_by_model,
                    "river_updates_by_model_this_cycle": river_updates_by_model,
                    "river_updates_total": {
                        row["model_key"]: int(row["river_updates"])
                        for row in state_after_learning
                    },
                    "river_model_cards": river_cards,
                    "adaptation": {
                        "drift_detected": bool(adaptation.get("drift_detected", False)),
                        "drift_status": str(adaptation.get("drift_status") or "insufficient_evidence"),
                        "drift_observations": int(adaptation.get("drift_observations") or 0),
                        "drift_streak": int(adaptation.get("drift_streak", 0)),
                        "ewma_abs_error": adaptation.get("ewma_abs_error"),
                        "reference_abs_error": adaptation.get("reference_abs_error"),
                        "updated_at_ms": int(adaptation.get("updated_at_ms", 0)) or None,
                        "retrain_trigger": (
                            "drift" if adaptation.get("drift_detected")
                            else "insufficient_drift_evidence"
                            if adaptation.get("drift_status") == "insufficient_evidence"
                            else "adaptive schedule"
                        ),
                    },
                    "model_generation_id": str(series_generation(report, sid) or "legacy"),
                    "impulse_samples_excluded": impulse_excluded,
                    "impulse_diagnostics": impulse_diagnostics,
                    "live_behavior": live_behavior,
                    "river_correction_log": chosen["river_correction_log"],
                    "river_correction_saturated": abs(float(chosen["river_correction_log"])) >= 0.0999,
                    "feature_health": feature_health,
                    "feature_probe_log1p": feature_probe,
                    "calibration_samples": chosen["calibration_samples"],
                    "online_pad50_log": chosen["online_pad50_log"],
                    "online_pad80_log": chosen["online_pad80_log"],
                    "forecast_horizon_points": 10 if fresh else 0,
                    "model_selection_policy": selection_policy,
                    "candidate_forecasts": {
                        key: {
                            "points": len(rows),
                            "first_timestamp_ms": rows[0]["target_timestamp_ms"] if rows else None,
                            "last_timestamp_ms": rows[-1]["target_timestamp_ms"] if rows else None,
                            "river_correction_log": rows[0]["river_correction_log"] if rows else None,
                            "online_pad50_log": rows[0]["online_pad50_log"] if rows else None,
                            "online_pad80_log": rows[0]["online_pad80_log"] if rows else None,
                            "calibration_samples": rows[0]["calibration_samples"] if rows else None,
                            "expected_log": rows[0]["expected_log"] if rows else None,
                            "lower_50_log": rows[0]["lower_50_log"] if rows else None,
                            "upper_50_log": rows[0]["upper_50_log"] if rows else None,
                            "lower_80_log": rows[0]["lower_80_log"] if rows else None,
                            "upper_80_log": rows[0]["upper_80_log"] if rows else None,
                            "width50_log": (rows[0]["upper_50_log"] - rows[0]["lower_50_log"]) if rows else None,
                            "width80_log": (rows[0]["upper_80_log"] - rows[0]["lower_80_log"]) if rows else None,
                            "sigma_log": rows[0].get("sigma_log") if rows else None,
                            "horizon_points": [
                                {field: row.get(field) for field in (
                                    "forecast_horizon_steps", "target_timestamp_ms", "expected_log",
                                    "q10_log", "q25_log", "q50_log", "q75_log", "q90_log",
                                    "lower_50_log", "upper_50_log", "lower_80_log", "upper_80_log",
                                    "river_correction_log", "online_pad50_log", "online_pad80_log",
                                )}
                                for row in rows
                            ],
                        } for key, rows in forecasts.items()
                    },
                    "next_forecast_timestamp_ms": latest + STEP_MS if fresh else None,
                }
            except Exception as exc:
                summary["series"][sid] = dict(status="failed",error_stage="processing",reason=f"{type(exc).__name__}: {exc}"[:160])
        comparison = self.dual_state.comparison(7, model_version=MODEL_VERSION)
        states = {sid:r.get("status","unknown") for sid,r in summary["series"].items()}
        ready = sum(value == "ready" for value in states.values())
        summary["status"] = "ready" if ready == len(SERIES) else "partial" if ready or "partial" in states.values() else "waiting"
        summary["signal_status"] = states
        summary["comparison"] = comparison
        summary["cycle_timings_ms"] = {
            "reused_series": sorted(reuse),
            "data_load": round(sum(load_timings.values()), 2),
            "load_by_series": load_timings,
            "settlement_by_series": settlement_timings,
            "forecast_by_series": forecast_timings,
            "total": round((time.perf_counter() - cycle_started) * 1000, 2),
        }
        self._write_worker_status(summary)
        return summary


def _source_watch_signature(registry: dict[str, dict[str, Any]], root: Path) -> tuple[Any, ...]:
    """Detect both new eligible timestamps and in-place Hot/Cold source revisions.

    Timestamp-only polling misses valid Collector V4 corrections when an existing
    two-minute slot is updated without advancing the newest timestamp. Prefer the
    Collector revision counters; fall back to SQLite/WAL file versions for legacy
    stores that do not yet expose revision triggers.
    """
    signature: list[tuple[Any, ...]] = []
    for sid in SERIES:
        try:
            graph = registry[sid]
            now = int(time.time()*1000)
            revision = read_graph_revision_token(graph, project_root=root, live_now_ms=now)
            latest = None if revision else latest_eligible_timestamp_ms(graph, project_root=root, before_ms=now+1)
        except Exception as exc:
            signature.append((sid, "unavailable", type(exc).__name__))
            continue
        fallback: tuple[tuple[str, int, int], ...] = ()
        if revision is None:
            store = GraphStore(graph, root=root / "data" / "graphs", initialize=False)
            versions: list[tuple[str, int, int]] = []
            for path in (
                store.hot_path, Path(str(store.hot_path) + "-wal"),
                store.cold_path, Path(str(store.cold_path) + "-wal"),
            ):
                try:
                    stat = path.stat()
                    versions.append((str(path), int(stat.st_mtime_ns), int(stat.st_size)))
                except OSError:
                    versions.append((str(path), 0, 0))
            fallback = tuple(versions)
        signature.append((sid, latest, revision, fallback))
    return tuple(signature)


def _publish_watch_heartbeat(
    worker: DualAIWorker,
    signature: tuple[Any, ...] | None,
    *,
    state: str,
    error: str | None = None,
) -> None:
    """Publish watcher liveness without changing the last successful cycle time."""
    now_ms = int(time.time() * 1000)
    payload = worker._read_worker_status()
    signature_text = json.dumps(signature, ensure_ascii=False, sort_keys=True, default=str) if signature is not None else ""
    payload.update({
        "heartbeat_timestamp_ms": now_ms,
        "last_source_check_ms": now_ms,
        "source_watch_status": state,
        "source_signature_hash": hashlib.sha256(signature_text.encode("utf-8")).hexdigest() if signature_text else None,
    })
    if error:
        payload["last_source_check_error"] = error
    else:
        payload.pop("last_source_check_error", None)
    worker._write_worker_status(payload)


def _acquire_worker_lock(root: Path):
    """Prevent a dashboard launch and a batch launcher from running two writers.

    The OS owns the lock and releases it even after a crash. Never rely on a
    stale PID or a timestamp file to determine single-writer ownership.
    """
    path = root / "data" / "ai_engine" / "dual_worker.instance.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+b")
    try:
        handle.seek(0)
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except (OSError, IOError):
        handle.close()
        return None
    return handle


def main():
    parser = argparse.ArgumentParser(description="Dual LightGBM/CatBoost shadow worker with River online residual learning")
    parser.add_argument("--days", type=int, default=100)
    parser.add_argument("--interval", type=int, default=10,
                        help="Seconds between lightweight source timestamp checks")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--root", default=str(ROOT))
    args = parser.parse_args()
    try:
        import river  # noqa: F401
    except ImportError as exc:
        raise SystemExit("River is not installed. Install ai_engine/requirements.txt before starting the online worker.") from exc
    root = Path(args.root).resolve()
    instance_lock = _acquire_worker_lock(root)
    if instance_lock is None:
        print("AI live worker is already running for this project; duplicate launch ignored")
        try:
            log_event("worker_duplicate_launch", level="warning", source="ai_worker",
                      message="AI live worker already running; duplicate launch ignored")
        except Exception:
            pass
        return
    from ai_engine.generation_state import recover
    recover(root/'data'/'ai_engine')
    worker = DualAIWorker(root, args.days)
    diagnostics = DiagnosticLog(worker.output)
    worker.session_id = diagnostics.run_id
    worker.started_ms = int(time.time()*1000)
    try:
        log_event("worker_process_started", source="ai_worker", pid=os.getpid(),
                  message="AI live worker process started", run_id=diagnostics.run_id,
                  days=args.days, interval_seconds=args.interval,
                  graph_names=[graph_name_for_series(sid) for sid in SERIES])
    except Exception:
        pass
    reason = "error"
    try:
        startup = worker._read_worker_status()
        startup.pop("stopped_ms", None)
        startup.pop("stop_reason", None)
        startup.update(source_watch_status="starting", status="starting", heartbeat_timestamp_ms=worker.started_ms)
        worker._write_worker_status(startup)
        reason = _watch(worker, args, diagnostics)
    except KeyboardInterrupt:
        reason = "interrupted"
    finally:
        diagnostics.session_end(reason)
        final = worker._read_worker_status()
        final.update(source_watch_status="stopped", stopped_ms=int(time.time()*1000), stop_reason=reason)
        worker._write_worker_status(final)
        try:
            log_event("worker_process_stopped", source="ai_worker", pid=os.getpid(),
                      level="warning" if reason == "error" else "info",
                      message=f"AI live worker process stopped: {reason}",
                      run_id=diagnostics.run_id, reason=reason,
                      graph_names=[graph_name_for_series(sid) for sid in SERIES])
        except Exception:
            pass


def _start_recovery(worker, scope, *, retry=False):
    import threading
    from ai_engine.adaptive import backfill

    worker._recovering = frozenset(scope)

    def sync():
        try:
            backfill(worker, scope, retry=retry)
        finally:
            worker._recovering = frozenset()

    worker._recovery_thread = threading.Thread(target=sync, daemon=True, name="history-recovery")
    worker._recovery_thread.start()


def _watch(worker, args, diagnostics):
    root, registry = worker.root, worker.registry
    print("Shad/Rubika AI Engine V6 · LightGBM + CatBoost + River · rolling 10-step forecast · Collector V4 read-only")
    last_signature: tuple[Any, ...] | None = None
    failed_signature: tuple[Any, ...] | None = None
    retry_after_monotonic = 0.0
    last_idle_heartbeat_monotonic = 0.0
    worker._recovering = frozenset()
    if not args.once:
        _start_recovery(worker, SERIES)
    last_recovering = None
    repair = ()
    fresh_slots = {}
    next_repair = time.monotonic() + 120
    while True:
        try:
            signature = _source_watch_signature(registry, root)
            now_ms = int(time.time()*1000)
            expired = {sid for sid, slot in fresh_slots.items()
                       if not is_current(slot, now_ms, *timing(registry[sid]))}
            if repair and not args.once and not worker._recovery_thread.is_alive() and time.monotonic() >= next_repair:
                _start_recovery(worker, repair, retry=True)
                next_repair = time.monotonic() + 120
                repair = ()
                last_signature = None
            recovering = worker._recovering
            if (signature != last_signature or expired or recovering != last_recovering or
                    (worker._fit.done() if worker._fit is not None else worker._training_reason() is not None)
                    or worker.report_path.exists() and worker.report_path.stat().st_mtime_ns != getattr(worker, "_seen_report", None)):
                if signature == failed_signature and time.monotonic() < retry_after_monotonic:
                    _publish_watch_heartbeat(worker, signature, state="retry_wait")
                    diagnostics.snapshot(worker._read_worker_status())
                else:
                    try:
                        report_time = worker.report_path.stat().st_mtime_ns if worker.report_path.exists() else None
                        unchanged = set()
                        if last_signature and report_time == getattr(worker, "_seen_report", None):
                            unchanged = {entry[0] for entry, old in zip(signature, last_signature)
                                         if entry == old and entry[1] != "unavailable"}
                        unchanged.difference_update(last_recovering or ())
                        unchanged.difference_update(expired)
                        worker._seen_report = report_time
                        result = worker.cycle(unchanged)
                        last_recovering = recovering
                        fresh_slots = {sid: state["latest_timestamp_ms"] for sid, state in result["series"].items()
                                       if state.get("status") in {"ready", "partial"} and state.get("latest_timestamp_ms")}
                        repair = tuple(sid for sid, state in result["series"].items()
                                       if state.get("status") in {"waiting_for_contiguous_source",
                                                                  "insufficient_history", "source_stale"})
                        # A read failure is not a successful consumption of the revision.
                        retry_read = bool(getattr(worker, "_read_failures", {}))
                        last_signature = None if retry_read else signature
                        failed_signature = signature if retry_read else None
                        retry_after_monotonic = time.monotonic()+12 if retry_read else 0.
                        result["heartbeat_timestamp_ms"] = int(time.time() * 1000)
                        result["last_source_check_ms"] = result["heartbeat_timestamp_ms"]
                        result["source_watch_status"] = "source_retry" if retry_read else "source_changed_and_processed"
                        signature_text = json.dumps(signature, ensure_ascii=False, sort_keys=True, default=str)
                        result["source_signature_hash"] = hashlib.sha256(signature_text.encode("utf-8")).hexdigest()
                        worker._write_worker_status(result)
                        logged = diagnostics.snapshot(result)
                        if args.once:
                            print(json.dumps(result, ensure_ascii=False, allow_nan=False))
                        elif logged or sys.stdout.isatty():
                            print(json.dumps({k:result.get(k) for k in ("timestamp_ms","status","signal_status","auto_training")}))
                    except Exception as exc:
                        diagnostics.error("processing_cycle", exc)
                        failed_signature = signature
                        retry_after_monotonic = time.monotonic() + max(15, args.interval * 2)
                        _publish_watch_heartbeat(
                            worker, signature, state="cycle_error",
                            error=f"{type(exc).__name__}: {exc}",
                        )
                        if args.once or sys.stdout.isatty():
                            print(json.dumps({"status": "error", "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False))
            else:
                # Poll source every interval, but do not rewrite the same JSON
                # status every ten seconds when no observations have arrived.
                now_monotonic = time.monotonic()
                if args.once or now_monotonic - last_idle_heartbeat_monotonic >= 30.0:
                    _publish_watch_heartbeat(worker, signature, state="watching_for_source_revision")
                    last_idle_heartbeat_monotonic = now_monotonic
                if not args.once:
                    diagnostics.snapshot(worker._read_worker_status())
                if args.once:
                    print(json.dumps({"status": "no_new_source_data", "source_signature": signature}, ensure_ascii=False, default=str))
            if args.once:
                return "once_complete" if failed_signature is None else "once_failed"
        except KeyboardInterrupt:
            return "interrupted"
        except Exception as exc:
            diagnostics.error("source_watch", exc)
            _publish_watch_heartbeat(
                worker, last_signature, state="source_check_error",
                error=f"{type(exc).__name__}: {exc}",
            )
            print(json.dumps({"status": "error", "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False))
            if args.once:
                return "once_failed"
        time.sleep(max(5, args.interval))


if __name__ == "__main__":
    main()
