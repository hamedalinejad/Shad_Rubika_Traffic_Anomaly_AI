from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from ai_engine.durable import replace as durable_replace
import shutil
import time
import uuid
from pathlib import Path

import numpy as np
from typing import Any

import joblib

from collector_v4.baseline_source import ROOT, load_v4_registry
from ai_engine.dual_models import ENGINE_VERSION, MODEL_VERSION, FROZEN_SHADOW_SCHEMA, train_one_series
from ai_engine.model import FEATURE_VERSION, STEP_MS
from ai_engine.weekly import WEEK, slot as time_slot
from ai_engine.dual_state import DualStateStore
from ai_engine.state import AIStateStore
from ai_engine.train_shadow import SERIES, canonical_rows
from ai_engine.graph_config import config
from ai_engine.contracts import graph_name_for_series


def _quantile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return float(ordered[lower])
    fraction = position - lower
    return float(ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction)


def _safe_distribution(values: np.ndarray) -> dict[str, Any]:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not len(values):
        return {"n": 0}
    q = np.quantile(values, [0.001, 0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 0.999])
    mean = float(np.mean(values))
    std = float(np.std(values))
    centered = values - mean
    if std > 1e-12:
        skew = float(np.mean(centered ** 3) / (std ** 3))
        kurtosis_excess = float(np.mean(centered ** 4) / (std ** 4) - 3.0)
    else:
        skew = kurtosis_excess = 0.0
    labels = ("p001", "p01", "p05", "p10", "p25", "p50", "p75", "p90", "p95", "p99", "p999")
    return {
        "n": int(len(values)), "min": round(float(np.min(values)), 6),
        **{label: round(float(value), 6) for label, value in zip(labels, q)},
        "max": round(float(np.max(values)), 6), "mean": round(mean, 6), "std_population": round(std, 6),
        "coefficient_of_variation": round(std / abs(mean), 6) if abs(mean) > 1e-12 else None,
        "skewness": round(skew, 6), "excess_kurtosis": round(kurtosis_excess, 6),
    }


def _timestamp_lag_diagnostics(timestamps: np.ndarray, log_values: np.ndarray,
                               lags: tuple[int, ...]) -> dict[str, Any]:
    lookup = {int(ts): float(value) for ts, value in zip(timestamps, log_values)}
    result: dict[str, Any] = {}
    for lag in lags:
        offset = int(lag) * STEP_MS
        left: list[float] = []
        right: list[float] = []
        for ts, value in zip(timestamps, log_values):
            previous = lookup.get(int(ts) - offset)
            if offset >= WEEK and time_slot(int(ts)) != time_slot(int(ts)-offset):
                continue
            if previous is not None and math.isfinite(float(previous)) and math.isfinite(float(value)):
                left.append(float(previous))
                right.append(float(value))
        if len(left) < 20:
            result[str(lag)] = {"pairs": len(left), "pearson_r": None, "median_abs_log_delta": None}
            continue
        a, b = np.asarray(left), np.asarray(right)
        corr = float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 1e-12 and np.std(b) > 1e-12 else None
        delta = np.abs(b - a)
        result[str(lag)] = {
            "pairs": int(len(a)), "pearson_r": round(corr, 6) if corr is not None and math.isfinite(corr) else None,
            "median_abs_log_delta": round(float(np.median(delta)), 6),
            "p90_abs_log_delta": round(float(np.quantile(delta, 0.90)), 6),
        }
    return result


def _time_of_week_profile(timestamps: np.ndarray, log_values: np.ndarray) -> dict[str, Any]:
    """Summarize every observed recurrence of the exact weekly slot."""
    buckets: dict[int, list[float]] = {}
    for timestamp, value in zip(timestamps, log_values):
        weekday, minute = time_slot(int(timestamp))
        slot = int(weekday) * 720 + int(minute // 2)
        buckets.setdefault(slot, []).append(float(value))
    profile: list[list[float | int]] = []
    for slot, raw in sorted(buckets.items()):
        if len(raw) < 3:
            continue
        values = np.asarray(raw, dtype=np.float64)
        q10, q25, q50, q75, q90 = np.quantile(values, [0.10, 0.25, 0.50, 0.75, 0.90])
        mad = float(np.median(np.abs(values - q50)))
        # [weekday_slot_index, n, p10, p25, p50, p75, p90, MAD] in log1p units.
        profile.append([slot, int(len(values)), *[round(float(x), 5) for x in (q10, q25, q50, q75, q90, mad)]])
    return {
        "timezone": "Asia/Tehran", "slot_minutes": 2, "weekday_count": 7,
        "slots_per_week": 5040, "minimum_repetitions": 3,
        "index_decode": "weekday=index//720, minute_of_day=(index%720)*2+1, Python Monday=0..Sunday=6",
        "encoding": "[weekday*720+minute_of_day//2,n,p10,p25,p50,p75,p90,MAD] in log1p units",
        "populated_slots": len(profile), "profile": profile,
    }


def _source_diagnostics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    timestamps = np.asarray([int(row["timestamp_ms"]) for row in rows], dtype=np.int64)
    values = np.asarray([float(row["value"]) for row in rows], dtype=np.float64)
    finite_mask = np.isfinite(values) & (values >= 0)
    valid_ts, valid_values = timestamps[finite_mask], values[finite_mask]
    diffs = np.diff(timestamps) if len(timestamps) > 1 else np.asarray([], dtype=np.int64)
    expected = (max(0, (int(timestamps[-1]) - int(timestamps[0])) // STEP_MS + 1) if len(timestamps) else 0)
    missing = max(0, expected - len(valid_ts))
    log_values = np.log1p(valid_values)
    # Use exact adjacent canonical slots only. A gap must not masquerade as a one-step change.
    if len(valid_values) > 1:
        pair_mask = np.diff(valid_ts) == STEP_MS
        previous_raw = valid_values[:-1][pair_mask]
        current_raw = valid_values[1:][pair_mask]
        previous_log = log_values[:-1][pair_mask]
        current_log = log_values[1:][pair_mask]
        delta_raw = current_raw - previous_raw
        delta_log = current_log - previous_log
        relative_delta_pct = np.divide(delta_raw, np.maximum(np.abs(previous_raw), 1.0)) * 100.0
    else:
        previous_raw = current_raw = np.asarray([], dtype=np.float64)
        delta_raw = delta_log = relative_delta_pct = np.asarray([], dtype=np.float64)
    unchanged = np.isclose(delta_raw, 0.0, atol=0.0, rtol=0.0)
    longest_flatline = 0
    current_flatline = 0
    for same in unchanged:
        current_flatline = current_flatline + 1 if bool(same) else 0
        longest_flatline = max(longest_flatline, current_flatline)
    extreme_indices = np.argsort(np.abs(delta_log))[-12:][::-1] if len(delta_log) else []
    extremes = []
    for index in extreme_indices:
        prior = float(previous_raw[index])
        current = float(current_raw[index])
        extremes.append({
            "target_timestamp_ms": int(valid_ts[np.flatnonzero(np.diff(valid_ts) == STEP_MS)[index] + 1]),
            "delta_log1p": round(float(delta_log[index]), 6),
            "relative_change_pct": round(float(relative_delta_pct[index]), 4),
            "direction": "up" if delta_log[index] > 0 else "down" if delta_log[index] < 0 else "flat",
            "previous_raw": round(prior, 3), "current_raw": round(current, 3),
        })
    raw_stats = _safe_distribution(valid_values)
    log_stats = _safe_distribution(log_values)
    delta_stats = {
        "adjacent_valid_pairs": int(len(delta_log)),
        "log1p_delta": _safe_distribution(delta_log),
        "relative_change_pct": _safe_distribution(relative_delta_pct),
        "unchanged_pair_count": int(np.sum(unchanged)),
        "unchanged_pair_pct": round(float(np.mean(unchanged) * 100), 4) if len(unchanged) else None,
        "longest_flatline_steps": int(longest_flatline),
        "largest_absolute_changes": extremes,
    }
    return {
        "rows": int(len(rows)), "valid_rows": int(len(valid_values)),
        "expected_canonical_slots": int(expected), "missing_slots_estimate": int(missing),
        "slot_coverage_pct": round(len(valid_ts) / expected * 100, 4) if expected else None,
        "start_timestamp_ms": int(timestamps[0]) if len(timestamps) else None,
        "end_timestamp_ms": int(timestamps[-1]) if len(timestamps) else None,
        "span_days": round((int(timestamps[-1]) - int(timestamps[0])) / 86_400_000, 4) if len(timestamps) > 1 else 0.0,
        "gap_count": int(np.sum(diffs != STEP_MS)),
        "gap_gt_2min_count": int(np.sum(diffs > STEP_MS)),
        "interval_ms": {
            "min": int(np.min(diffs)) if len(diffs) else None,
            "p50": _quantile([float(x) for x in diffs], 0.50),
            "p95": _quantile([float(x) for x in diffs], 0.95),
            "max": int(np.max(diffs)) if len(diffs) else None,
        },
        "value_distribution_raw": raw_stats,
        "value_distribution_log1p": log_stats,
        "delta_diagnostics": delta_stats,
        "timestamp_exact_autocorrelation_log1p": _timestamp_lag_diagnostics(
            valid_ts, log_values, (1, 2, 3, 5, 10, 15, 30, 60, 5040, 10080, 15120, 20160, 25200, 30240)
        ),
        "time_of_week_2m_profile_log1p": _time_of_week_profile(valid_ts, log_values),
        "negative_or_nonfinite_excluded": int(len(rows) - len(valid_values)),
        "diagnostic_note": "All temporal correlations use exact timestamp joins; missing slots are never row-shifted or interpolated.",
    }


_TRAINING_PEAK_RSS_BYTES = 0


def _training_rss_bytes() -> int | None:
    try:
        from ai_engine.diagnostic_log import _process_memory_bytes
        return _process_memory_bytes()
    except Exception:
        return None


def _write_progress(path: Path | None, **values: Any) -> None:
    global _TRAINING_PEAK_RSS_BYTES
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    rss = _training_rss_bytes()
    if rss is not None:
        _TRAINING_PEAK_RSS_BYTES = max(_TRAINING_PEAK_RSS_BYTES, int(rss))
    payload = {"updated_at_ms": int(time.time() * 1000),
               "runtime": {"process_cpu_seconds": round(time.process_time(), 3),
                           "rss_bytes": rss, "peak_rss_bytes": _TRAINING_PEAK_RSS_BYTES,
                           "thread_count": __import__("threading").active_count(),
                           "cpu_count_logical": os.cpu_count()},
               **values}
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    durable_replace(tmp, path)


def train_all(days: int = 100, root: Path = ROOT, progress_file: Path | None = None,
              *, series_ids=None) -> dict[str, Any]:
    scope = SERIES if series_ids is None else tuple(series_ids)
    if not scope or len(set(scope)) != len(scope) or set(scope) - set(SERIES):
        raise ValueError("Invalid training series selection")
    from ai_engine.generation_lock import generation_lock
    with generation_lock(Path(root) / "data" / "ai_engine" / "trainer", wait_seconds=0):
        with generation_lock(Path(root)/"data"/"training_queue",wait_seconds=3600):
            from ai_engine.adaptive import memory_guard
            memory_guard()
            return _train_all(days, root, progress_file, scope)


def _train_all(days, root, progress_file, scope=SERIES):
    global _TRAINING_PEAK_RSS_BYTES
    _TRAINING_PEAK_RSS_BYTES = 0
    if not 30 <= int(days) <= 365:
        raise ValueError("days must be between 30 and 365")
    started_ms = int(time.time() * 1000)
    process_cpu_started = time.process_time()
    _write_progress(progress_file, status="running", phase="validating_source", percent=2,
                    days=int(days), message="Validating Collector V4 source")
    registry = load_v4_registry(root)
    unavailable = {}
    source_diagnostics = {}
    data_load_seconds: dict[str, float] = {}
    output = root / "data" / "ai_engine"
    output.mkdir(parents=True, exist_ok=True)
    generation_id = uuid.uuid4().hex
    staging = output / ".dual_training_staging"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)
    results = []
    historical_rows_by_series: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for index, sid in enumerate(scope):
        series_base = 5 + index * 91 / len(scope)
        _write_progress(progress_file, status="running", phase="loading_history", percent=int(series_base),
                        days=int(days), current_series=sid, completed_series=index,
                        message=f"Loading {sid} from Collector V4")
        read_started = time.perf_counter()
        try:
            window = min(days, config.profile(sid).training_window_days)
            own = canonical_rows(registry[sid], window, root, bounded_read=True)
        except Exception as exc:
            unavailable[sid] = str(exc)[:180]
            continue
        finally:
            data_load_seconds[sid] = round(time.perf_counter() - read_started, 3)
        if not own:
            unavailable[sid] = unavailable.get(sid, "No eligible points")
            continue
        candidates = config.profile(sid).tree_models

        def model_progress(model_key: str, state: str, current: int = 0, total: int = 1) -> None:
            fraction = max(0.0, min(1.0, float(current) / max(1, total)))
            if model_key == "preparing":
                progress = 5 * fraction
            else:
                progress = 5 + 84 * (candidates.index(model_key) + fraction) / len(candidates)
            _write_progress(progress_file, status="running", phase=f"{model_key}_{state}",
                            percent=int(series_base + progress / len(scope)), days=window, current_series=sid,
                            current_model=model_key if model_key != "preparing" else "feature_preparation",
                            current_iteration=int(current), total_iterations=int(total),
                            completed_series=index,
                            message=(f"Preparing features for {sid}" if model_key == "preparing" else
                                     f"Training {model_key} for {sid}: {current}/{total}" if state == "progress" else
                                     f"{state.title()} {model_key} for {sid}"))
        try:
            source_diagnostics[sid] = _source_diagnostics(own)
            from collector_v4.grid import source_breaks
            gap = config.profile(sid).max_sample_gap_seconds
            breaks = source_breaks(own, gap)
            if gap:
                source_diagnostics[sid].update(gap_count=len(breaks), max_sample_gap_seconds=gap,
                    empty_model_slots=source_diagnostics[sid].pop("missing_slots_estimate", None))
            result = train_one_series(
                sid, [int(r["timestamp_ms"]) for r in own], [float(r["value"]) for r in own],
                [], [], staging,
                progress_callback=model_progress,
                breaks=breaks, observations=own if gap else None,
                model_generation_id=generation_id,
            )
        except Exception as exc:
            unavailable[sid] = f"{type(exc).__name__}: {exc}"[:240]
            continue
        finally:
            del own
        if not isinstance(result, dict) or result.get("series_id") != sid:
            raise ValueError(f"{sid}: training result has an invalid series identity")
        result["graph_name"] = (registry.get(sid) or {}).get("graph_name") or graph_name_for_series(sid) or sid
        models = result.get("models")
        winner = result.get("winner_by_selection_pinball") or result.get("winner_by_holdout_pinball")
        if not isinstance(models, dict) or set(models) != set(config.profile(sid).tree_models) or winner not in models:
            raise ValueError(f"{sid}: invalid training result: expected configured models and a selected candidate")
        for key, meta in models.items():
            if not isinstance(meta, dict) or not meta.get("model_file"):
                raise ValueError(f"{sid}/{key}: missing trained model metadata")
            start = meta.get("holdout_start_timestamp_ms")
            end = meta.get("holdout_end_timestamp_ms")
            if not isinstance(start, int) or not isinstance(end, int) or not 0 < start <= end:
                raise ValueError(f"{sid}/{key}: invalid holdout timestamps")
        holdout_predictions = result.pop("_holdout_predictions", None)
        if not isinstance(holdout_predictions, dict) or any(
            not isinstance(holdout_predictions.get(key), list) for key in result["models"]
        ):
            raise ValueError(f"{sid}: missing per-model holdout predictions")
        historical_rows_by_series[sid] = holdout_predictions
        result["historical_replay"] = {
            "winner_model_key": winner,
            "model_points_persisted": {},
            "start_timestamp_ms": min(int(meta["holdout_start_timestamp_ms"]) for meta in result["models"].values()),
            "end_timestamp_ms": max(int(meta["holdout_end_timestamp_ms"]) for meta in result["models"].values()),
            "method": "strict_chronological_holdout_for_each_candidate_no_future_features",
        }
        result["training_window_days"] = min(days, config.profile(sid).training_window_days)
        results.append(result)
        _write_progress(progress_file, status="running", phase="series_complete", percent=5 + (index + 1) * 91 // len(scope),
                        days=int(days), current_series=sid, completed_series=index + 1,
                        message=f"Completed {sid}")

    if not results:
        raise RuntimeError(f"No trainable series: {unavailable}")
    # Validate all staged artifacts before publishing an immutable generation.
    # The report pointer is atomically replaced only after the generation directory
    # is complete, so an interrupted publish leaves the previous generation usable.
    _write_progress(progress_file, status="running", phase="publishing_models", percent=96,
                    days=int(days), completed_series=len(results), model_generation_id=generation_id,
                    message="Validating available per-signal model pairs")
    for result in results:
        sid = result["series_id"]
        for model_key in result["models"]:
            model_name = result["models"][model_key]["model_file"]
            source_model = staging / model_name
            if not source_model.is_file():
                raise RuntimeError(f"Staged model is missing: {model_name}")
            payload = joblib.load(source_model)
            if (not isinstance(payload, dict)
                    or not config.profile(sid).matches(payload)
                    or payload.get("model_generation_id") != generation_id
                    or payload.get("series_id") != sid
                    or payload.get("model_key") != model_key
                    or int(payload.get("model_version", -1)) != MODEL_VERSION
                    or int(payload.get("feature_version", -1)) != result["feature_version"]):
                raise RuntimeError(f"Staged model identity mismatch: {model_name}")

    generations = output / "generations"
    generations.mkdir(parents=True, exist_ok=True)
    generation_dir = generations / generation_id
    if generation_dir.exists():
        raise RuntimeError(f"Model generation already exists: {generation_id}")
    durable_replace(staging, generation_dir)
    for result in results:
        for model_key in result["models"]:
            model_meta = result["models"][model_key]
            filename = model_meta["model_file"]
            model_meta["model_file"] = f"generations/{generation_id}/{filename}"
            artifact_path = generation_dir / filename
            model_meta["artifact_size_bytes"] = int(artifact_path.stat().st_size)
            digest = hashlib.sha256()
            with artifact_path.open("rb") as artifact_file:
                for chunk in iter(lambda: artifact_file.read(1024 * 1024), b""):
                    digest.update(chunk)
            model_meta["artifact_sha256"] = digest.hexdigest()
            model_meta["model_generation_id"] = generation_id
        result["model_generation_id"] = generation_id

    # Build entirely separate ledgers. River corrections are valid only for
    # their own fitted weights. Retain the old learner with its generation.
    online = generation_dir / "online"
    online.mkdir(exist_ok=True)
    comparison_state = DualStateStore(online / "dual_comparison_v5.sqlite")
    selected_state = AIStateStore(online / "ai_state_v5.sqlite")
    for result in results:
        sid = result["series_id"]
        for model_key in result["models"]:
            comparison_state.set_trained(sid, model_key, int(result["trained_at_ms"]))
    for result in results:
        sid = result["series_id"]
        model_rows = historical_rows_by_series.get(sid, {})
        for model_key in result["models"]:
            persisted = comparison_state.upsert_historical_holdout(
                sid, model_key, model_rows.get(model_key, [])
            )
            result["historical_replay"]["model_points_persisted"][model_key] = int(persisted)
        winner = result["historical_replay"]["winner_model_key"]
        selected_state.upsert_historical_holdout(sid, model_rows.get(winner, []))
        selected_state.set_model_state(sid, trained_at_ms=int(result["trained_at_ms"]), clear_drift=True)
    shutil.rmtree(staging, ignore_errors=True)

    report = {
        "graph_names": {item["series_id"]: item.get("graph_name")
                        for item in results if item.get("series_id")},
        "engine": "Shad/Rubika Dual Candidate + River Online Residual Learning",
        "engine_version": ENGINE_VERSION, "model_version": MODEL_VERSION, "feature_version": FEATURE_VERSION, "status": "ready_for_shadow",
        "model_generation_id": generation_id,
        "source": "collector_v4_hot_cold_sqlite_read_only",
        "training_window_days": int(days), "trained_at_ms": int(time.time() * 1000),
        "training_window_semantics": "current bounded Collector V4 source window; feature context and fit window are not independently configurable in this production path",
        "training_elapsed_seconds": round((time.time() * 1000 - started_ms) / 1000, 3),
        "training_process_cpu_seconds": round(time.process_time() - process_cpu_started, 3),
        "training_runtime": {
            "end_rss_bytes": _training_rss_bytes(), "peak_rss_bytes": _TRAINING_PEAK_RSS_BYTES or None,
            "thread_count": __import__("threading").active_count(), "cpu_count_logical": os.cpu_count(),
            "configured_model_threads": __import__("ai_engine.dual_models", fromlist=["TRAIN_THREADS"]).TRAIN_THREADS,
        },
        "data_load_seconds": data_load_seconds,
        "source_diagnostics": source_diagnostics,
        "series": list(results), "training_scope": list(scope), "refresh_failures": {},
        "artifact_integrity": {
            sid: {key: {"size_bytes": result["models"][key].get("artifact_size_bytes"),
                        "sha256": result["models"][key].get("artifact_sha256")}
                  for key in result["models"]}
            for sid, result in ((item["series_id"], item) for item in results)
        },
        "comparison_policy": "Separate validation, calibration and untouched holdout. Shad/Rubika and WAN use guarded validation with a 2% switching margin and paired processed non-impulse live forecasts with a 3% margin.",
        "river_policy": "separate online residual learner for each series/model; update only after the actual arrives; impulse samples excluded; residual target clipped to +/-0.15 log units; schema v3 persists the last applied target timestamp for crash-safe recovery",
        "forecast_policy": "10-step recursive rolling horizon per candidate; every cycle refreshes all still-future targets from the newest actual origin; settled targets are immutable",
        "series_policy": "own_signal_only", "unavailable": unavailable,
        "river_seed_source": "calibration",
        "chart_policy": "LightGBM and CatBoost holdout/live curves are persisted and returned independently; River is a residual correction layer, not a third absolute-value predictor",
        "feature_policy": "Per-graph selection from canonical own-signal features: six raw weekly lags, scaled shape and growth, causal live trend, guard state and anchor",
        "calibration_policy": "rolling 7-day conformal padding per candidate using settled non-impulse forecasts at the graph sample threshold; otherwise use offline pads",
    }
    path = output / "dual_training_report.json"
    temp = path.with_suffix(".json.tmp")
    from ai_engine.generation_lock import generation_lock
    previous = {}
    report["isolated_state"] = True
    with generation_lock(output, wait_seconds=120):
        if path.exists():
            old = path.read_bytes()
            try:
                previous = json.loads(old)
            except ValueError:
                previous = {}
            if previous.get('status') == 'ready_for_shadow':
                updated = {item["series_id"] for item in results}
                untouched = [r for r in previous.get("series", [])
                             if r["series_id"] in SERIES and r["series_id"] not in updated]
                compatible = (previous.get("model_version") == MODEL_VERSION
                              and previous.get("feature_version") == FEATURE_VERSION)
                if untouched and not compatible:
                    raise RuntimeError("Incompatible generation requires a full training run")
                if compatible:
                    from ai_engine.adaptive import retain_compatible
                    from ai_engine.generation_state import carry_series
                    retain_compatible(output,previous,online,results)
                    carry_series(output, previous, report, untouched, comparison_state, selected_state)
                    for item in untouched:
                        sid = item["series_id"]
                        if sid in unavailable:
                            report["refresh_failures"][sid] = unavailable.pop(sid)
                    for sid, reason in previous.get("unavailable", {}).items():
                        if sid in SERIES and sid not in scope:
                            unavailable[sid] = reason
                    for sid, reason in previous.get("refresh_failures", {}).items():
                        if sid in SERIES and sid not in scope:
                            report["refresh_failures"][sid] = reason
                (generation_dir / 'previous_report.json').write_bytes(old)
                from collector_v4.storage import write_json_atomic
                write_json_atomic(output/'last_good.json',previous)
                if (previous.get("model_version"), previous.get("feature_version")) == FROZEN_SHADOW_SCHEMA:
                    report["shadow_generation"] = previous.get("model_generation_id")
                elif previous.get("shadow_generation"):
                    report["shadow_generation"] = previous["shadow_generation"]
        with temp.open('w', encoding='utf8') as stream:
            json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        shutil.copyfile(temp, generation_dir / 'report.json')
        durable_replace(temp,path)
    # Diagnostics are best-effort and must never fail an otherwise successful model publish.
    try:
        from ai_engine.diagnostic_log import DiagnosticLog
        DiagnosticLog(output, worker_session=False).training_completed(report)
    except Exception as diagnostic_exc:
        print(f"AI training diagnostics unavailable; training remains successful: {type(diagnostic_exc).__name__}: {diagnostic_exc}", flush=True)
    # Keep the active and one previous immutable generation for rollback/debugging.
    protected = {generation_id, previous.get("model_generation_id"), report.get("shadow_generation")}
    for snapshot in (report, previous):
        protected.update(r.get("model_generation_id") for r in snapshot.get("series", []))
    for old_generation in generations.iterdir():
        if old_generation.is_dir() and old_generation.name not in protected and (old_generation / 'report.json').is_file():
            shutil.rmtree(old_generation, ignore_errors=True)
    _write_progress(progress_file, status="completed", phase="completed", percent=100,
                    days=int(days), completed_series=len(results), series_results=results,
                    trained_at_ms=report["trained_at_ms"], elapsed_seconds=round((time.time() * 1000 - started_ms) / 1000, 2),
                     message=f"Published {len(results)} of {len(scope)} requested series")
    return report


def main():
    parser = argparse.ArgumentParser(description="Train LightGBM and CatBoost on identical Collector V4 time splits")
    parser.add_argument("--days", type=int, default=100)
    parser.add_argument("--root", default=str(ROOT))
    parser.add_argument("--progress-file", default="")
    args = parser.parse_args()
    progress_file = Path(args.progress_file).resolve() if args.progress_file else None
    try:
        report = train_all(args.days, Path(args.root).resolve(), progress_file)
        print(json.dumps(report, indent=2, ensure_ascii=False))
    except Exception as exc:
        _write_progress(progress_file, status="failed", phase="failed", percent=0,
                        days=int(args.days), error=f"{type(exc).__name__}: {exc}",
                        message="Training failed")
        raise


if __name__ == "__main__":
    main()
