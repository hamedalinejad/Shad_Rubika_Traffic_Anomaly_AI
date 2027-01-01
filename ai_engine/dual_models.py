from __future__ import annotations

import json
import math
import os
from ai_engine.durable import replace as durable_replace
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np

from ai_engine.model import (
    FEATURE_VERSION, QUANTILES, STEP_MS,
    FEATURE_GROUPS, FEATURE_NAMES, FEATURE_INDEX, _feature_vector, _irregular_feature_vector,
    _finite_sample_quantile, _local_calendar, _mean_pinball_loss, build_feature_rows,
    feature_formula_config,
)
from ai_engine.graph_config import Profile, config

from ai_engine.feature_schema import feature_groups
from ai_engine.contracts import (
    DUAL_ENGINE_VERSION as ENGINE_VERSION, DUAL_MODEL_VERSION as MODEL_VERSION,  # noqa: F401 - public contracts
    SHAD_SERIES, FROZEN_SHADOW_SCHEMA, TREE_MODELS as MODEL_KEYS,  # noqa: F401
)
try:
    _requested_threads = int(os.environ.get("SHADRUBIKA_AI_THREADS", "4"))
except (TypeError, ValueError):
    _requested_threads = 4
TRAIN_THREADS = max(1, min(_requested_threads, max(1,(os.cpu_count() or 2)//2)))
LIGHTGBM_PARAMS = {
    "objective": "quantile", "n_estimators": 180, "learning_rate": 0.045,
    "max_depth": 5, "num_leaves": 15, "min_child_samples": 35,
    "subsample": 0.85, "subsample_freq": 1, "colsample_bytree": 0.90,
    "reg_lambda": 2.0, "random_state": 42, "verbosity": -1,
    "deterministic": True, "force_col_wise": True,
}
CATBOOST_PARAMS = {
    "iterations": 180, "depth": 5, "learning_rate": 0.045,
    "l2_leaf_reg": 4.0, "random_seed": 42, "verbose": False,
    "allow_writing_files": False,
}
SELECTION_HYSTERESIS = 0.02


def model_artifact_path(output: Path, series_id: str, model_key: str,
                        report: dict[str, Any] | None = None) -> Path:
    """Resolve a candidate artifact from its report, with legacy flat-file fallback."""
    if report:
        series_items = report.get("series")
        if not isinstance(series_items, list):
            series_items = []
        series_report = next(
            (item for item in series_items if isinstance(item, dict) and item.get("series_id") == series_id),
            None,
        )
        model_map = (series_report or {}).get("models") or {}
        model_meta = model_map.get(model_key, {}) if isinstance(model_map, dict) else {}
        relative = model_meta.get("model_file")
        if relative:
            candidate = (Path(output) / str(relative)).resolve()
            root = Path(output).resolve()
            if candidate == root or root not in candidate.parents:
                raise ValueError(f"Model artifact path escapes AI output directory: {relative}")
            return candidate
    return Path(output) / f"{series_id.lower()}_{model_key}_v4.joblib"


def split_counts(n: int, profile: Profile = Profile(), *, guarded: bool = False) -> tuple[int, int, int]:
    """Reserve a wider validation/calibration window for guard-filtered series."""
    holdout = min(max(profile.holdout_slots, n // 10), max(500, n // 4))
    reserve_divisor = 10 if guarded else 20
    reserve_cap_divisor = 6 if guarded else 8
    calibration = min(
        max(profile.calibration_slots, n // reserve_divisor),
        max(300, n // reserve_cap_divisor),
    )
    budget = n - profile.min_train_rows
    if budget < holdout + calibration:
        calibration = max(300, min(calibration, budget - 500))
        holdout = max(500, budget - calibration)
    return n - calibration - holdout, calibration, holdout


def _project(X, names):
    """Keep causal anchors and evaluation baselines outside estimator inputs."""
    if names == FEATURE_NAMES:
        return X[:, :len(FEATURE_NAMES)]
    return X[:, [FEATURE_INDEX[n] for n in names]]


def _fit_candidate(fit, key, X, y, progress, weights, profile):
    names = profile.feature_names
    fitted = fit(_project(X, names), y - _anchors(X), progress,
                 weights=weights, params=dict(getattr(profile, key)))
    if names == FEATURE_NAMES and X.shape[1] == len(FEATURE_NAMES):
        return fitted
    return {"columns": names, "estimator": fitted}


def _fit_size(train_y: np.ndarray) -> int:
    """Same level-shift policy at live and simulated training cutoffs."""
    recent = 28 * 720
    if len(train_y) > recent and abs(np.median(train_y[-5040:])-np.median(train_y[-recent:-5040])) > .18:
        return recent
    return len(train_y)


def _training_weights(y: np.ndarray, timestamps: np.ndarray, context=None) -> np.ndarray:
    """Only training targets participate. Preserve sustained changes and daily ramps."""
    age_days = (timestamps[-1] - timestamps) / 86_400_000
    weights = .4 + .6 * np.exp2(-age_days/28.)
    if context is not None:
        multipliers = [context.weight(int(t), int(timestamps[-1])) for t in timestamps]
        return ((weights/weights.mean())*multipliers).astype(np.float32)
    # An isolated impulse has opposite edges and returns near its prior level.
    # Do not down-weight the same movement in evaluation or in coverage reports.
    for size in (1, 2):
        before, after = y[:-size-1], y[size+1:]
        inside = np.lib.stride_tricks.sliding_window_view(y[1:-1], size)
        delta = inside - before[:, None]
        contiguous = timestamps[size+1:] - timestamps[:-size-1] == (size+1)*STEP_MS
        jump = np.min(np.abs(delta), axis=1)
        same_side = np.all(delta > 0, axis=1) | np.all(delta < 0, axis=1)
        isolated = contiguous & same_side & (jump > .08) & (np.abs(after-before) < .20*jump)
        indices = np.flatnonzero(isolated) + 1
        for offset in range(size):
            weights[indices+offset] = np.minimum(weights[indices+offset], .25)
    return (weights / weights.mean()).astype(np.float32)


def _fit_lightgbm(X: np.ndarray, y: np.ndarray, progress: Callable[[int, int], None] | None = None, *, weights=None, params=None) -> dict[str, Any]:
    from lightgbm import LGBMRegressor
    import pandas as pd

    # Use stable feature names in both fit and predict paths to avoid
    # sklearn/LightGBM feature-name warnings on every live inference.
    feature_columns = [f"f{i}" for i in range(X.shape[1])]
    train_frame = pd.DataFrame(X, columns=feature_columns)
    fitted: dict[str, Any] = {}
    for q_index, q in enumerate(QUANTILES):
        model = LGBMRegressor(
            **{**LIGHTGBM_PARAMS, **(params or {})}, alpha=float(q), n_jobs=TRAIN_THREADS,
        )
        callback = None
        if progress is not None:
            last_reported = [-1]
            def callback(env):
                current = int(env.iteration) + 1
                total = int(env.end_iteration)
                if current == total or current - last_reported[0] >= 10:
                    last_reported[0] = current
                    progress(q_index * total + current, len(QUANTILES) * total)
                return False
            callback.order = 10
            callback.before_iteration = False
        model.fit(train_frame, y, sample_weight=weights, callbacks=[callback] if callback is not None else None)
        fitted[str(q)] = model
    return fitted


def _fit_catboost(X: np.ndarray, y: np.ndarray, progress: Callable[[int, int], None] | None = None, *, weights=None, params=None) -> Any:
    from catboost import CatBoostRegressor

    alpha = ",".join(str(float(q)) for q in QUANTILES)
    model = CatBoostRegressor(
        **{**CATBOOST_PARAMS, **(params or {})}, loss_function=f"MultiQuantile:alpha={alpha}",
        thread_count=TRAIN_THREADS,
    )
    callbacks = []
    if progress is not None:
        class _ProgressCallback:
            def after_iteration(self, info):
                total = int((params or {}).get("iterations", CATBOOST_PARAMS["iterations"]))
                current = int(info.iteration)
                if current == total or current % 10 == 0:
                    progress(current, total)
                # CatBoost callbacks return True to continue; False stops training.
                return True
        callbacks.append(_ProgressCallback())
    model.fit(X, y, sample_weight=weights, verbose=False, callbacks=callbacks or None)
    return model


def _anchors(X: np.ndarray) -> np.ndarray:
    from ai_engine.feature_schema import NATIVE_NAMES
    if X.shape[1] in (len(FEATURE_NAMES), len(NATIVE_NAMES)):
        return X[:, FEATURE_INDEX["guarded_anchor"]]
    if X.shape[1] == 44:  # Frozen v11 schema.
        return X[:, -1]
    raise ValueError(f"Unknown tree feature width: {X.shape[1]}")


def predict_quantiles(model_key: str, models: Any, X: np.ndarray,
                      diagnostics: dict[str, Any] | None = None) -> dict[float, np.ndarray]:
    anchors = _anchors(X)
    if isinstance(models, dict) and "estimator" in models:
        X = _project(X, models["columns"])
        models = models["estimator"]
    # Single-row recursive inference should never start a machine-wide pool.
    threads = 1 if len(X) == 1 else TRAIN_THREADS
    if model_key == "lightgbm":
        import pandas as pd
        frame = pd.DataFrame(X, columns=[f"f{i}" for i in range(X.shape[1])])
        matrix = np.column_stack([
            np.asarray(models[str(q)].predict(frame, num_threads=threads), dtype=np.float64) for q in QUANTILES
        ])
    elif model_key == "catboost":
        matrix = np.asarray(models.predict(X, thread_count=threads), dtype=np.float64)
        if matrix.ndim == 1:
            matrix = matrix.reshape(-1, len(QUANTILES))
        if matrix.shape[1] != len(QUANTILES):
            raise ValueError(f"CatBoost MultiQuantile returned unexpected shape {matrix.shape}")
    else:
        raise ValueError(f"Unsupported model: {model_key}")
    # Quantile crossing can occur; record it before enforcing monotonic order.
    if diagnostics is not None:
        crossing = np.diff(matrix, axis=1) < 0
        diagnostics.update({
            "rows": int(matrix.shape[0]),
            "rows_with_crossing": int(np.sum(np.any(crossing, axis=1))),
            "pair_crossings": int(np.sum(crossing)),
            "crossing_row_pct": float(np.mean(np.any(crossing, axis=1)) * 100) if matrix.shape[0] else 0.0,
        })
    # Both tree families fit deviations around a causal, robust local anchor.
    # Restore log levels here for every caller, including replay and River.
    matrix = matrix + anchors[:, None].astype(np.float64)
    if diagnostics is not None:
        diagnostics["clipped_values"] = int(np.sum(matrix < 0))
    np.maximum(matrix, 0., out=matrix)
    if diagnostics is not None:
        restored = np.diff(matrix, axis=1) < 0
        diagnostics["rows_with_crossing_before_sort"] = int(np.any(restored, axis=1).sum())
        diagnostics["pair_crossings_before_sort"] = int(restored.sum())
    matrix.sort(axis=1)
    return {q: matrix[:, i] for i, q in enumerate(QUANTILES)}


def _bucket_metrics(actual_log: np.ndarray, predicted_log: np.ndarray,
                    lower50: np.ndarray, upper50: np.ndarray,
                    lower80: np.ndarray, upper80: np.ndarray,
                    timestamps_ms: np.ndarray) -> dict[str, Any]:
    """Conditional model quality by calendar buckets, including exact 2-minute slot-of-day."""
    actual_raw = np.maximum(0.0, np.expm1(actual_log))
    predicted_raw = np.maximum(0.0, np.expm1(predicted_log))
    groups: dict[str, dict[str, Any]] = {
        "weekday": {}, "hour": {}, "weekday_hour": {}, "slot_of_day_2m": {},
    }
    keys: dict[str, list[int]] = {name: [] for name in groups}
    for ts in timestamps_ms:
        minute, dow = _local_calendar(int(ts))
        hour = int(minute // 60)
        keys["weekday"].append(int(dow))
        keys["hour"].append(hour)
        keys["weekday_hour"].append(int(dow) * 24 + hour)
        keys["slot_of_day_2m"].append(int(minute // 2))
    minimum_n = {"weekday": 20, "hour": 20, "weekday_hour": 10, "slot_of_day_2m": 5}
    for group_name, group_keys in keys.items():
        values = np.asarray(group_keys, dtype=np.int32)
        for key in np.unique(values):
            mask = values == key
            n = int(np.sum(mask))
            if n < minimum_n[group_name]:
                continue
            actual = actual_raw[mask]
            predicted = predicted_raw[mask]
            error = predicted - actual
            denominator = float(np.sum(np.abs(actual)))
            relative = np.divide(np.abs(error), np.abs(actual),
                                 out=np.where(np.abs(error) <= 1e-12, 0.0, np.inf),
                                 where=np.abs(actual) > 1e-12)
            inside50 = (actual_log[mask] >= lower50[mask]) & (actual_log[mask] <= upper50[mask])
            inside80 = (actual_log[mask] >= lower80[mask]) & (actual_log[mask] <= upper80[mask])
            groups[group_name][str(int(key))] = {
                "n": n,
                "wape_pct": float(np.sum(np.abs(error)) / denominator * 100) if denominator > 1e-12 else None,
                "bias_pct": float(np.sum(error) / denominator * 100) if denominator > 1e-12 else None,
                "hit5_pct": float(np.mean(relative <= 0.05) * 100),
                "hit10_pct": float(np.mean(relative <= 0.10) * 100),
                "coverage50_pct": float(np.mean(inside50) * 100),
                "coverage80_pct": float(np.mean(inside80) * 100),
                "lower_miss50_pct": float(np.mean(actual_log[mask] < lower50[mask]) * 100),
                "upper_miss50_pct": float(np.mean(actual_log[mask] > upper50[mask]) * 100),
                "mean_width50_log": float(np.mean(upper50[mask] - lower50[mask])),
                "mean_width80_log": float(np.mean(upper80[mask] - lower80[mask])),
            }
    return groups


def _autocorrelation(values: np.ndarray, lags: tuple[int, ...]) -> dict[str, Any]:
    values = np.asarray(values, dtype=np.float64)
    result: dict[str, Any] = {}
    for lag in lags:
        if len(values) <= lag + 2:
            continue
        left, right = values[:-lag], values[lag:]
        mask = np.isfinite(left) & np.isfinite(right)
        if int(mask.sum()) < 20:
            continue
        a, b = left[mask], right[mask]
        if float(np.std(a)) <= 1e-12 or float(np.std(b)) <= 1e-12:
            corr = None
        else:
            corr = float(np.corrcoef(a, b)[0, 1])
        result[str(lag)] = {"pairs": int(mask.sum()), "pearson_r": round(corr, 6) if corr is not None and math.isfinite(corr) else None}
    return result


def _interval_score(actual: np.ndarray, lower: np.ndarray, upper: np.ndarray, alpha: float) -> float:
    width = upper - lower
    below = np.maximum(lower - actual, 0.0)
    above = np.maximum(actual - upper, 0.0)
    return float(np.mean(width + (2.0 / alpha) * (below + above))) if len(actual) else float("nan")


def _metrics(actual: np.ndarray, predictions: dict[float, np.ndarray],
             calibration_actual: np.ndarray,
             calibration_predictions: dict[float, np.ndarray],
             timestamps_ms: np.ndarray | None = None,
             naive_prediction_log: np.ndarray | None = None,
             baseline_predictions_log: dict[str, np.ndarray] | None = None) -> tuple[dict[str, Any], float, float]:
    score50 = np.maximum.reduce((
        calibration_predictions[0.25] - calibration_actual,
        calibration_actual - calibration_predictions[0.75],
        np.zeros_like(calibration_actual),
    ))
    score80 = np.maximum.reduce((
        calibration_predictions[0.10] - calibration_actual,
        calibration_actual - calibration_predictions[0.90],
        np.zeros_like(calibration_actual),
    ))
    pad50 = _finite_sample_quantile(score50, 0.50)
    pad80 = _finite_sample_quantile(score80, 0.80)

    lower50, upper50 = predictions[0.25] - pad50, predictions[0.75] + pad50
    lower80, upper80 = predictions[0.10] - pad80, predictions[0.90] + pad80
    median = predictions[0.50]
    scale = np.maximum((predictions[0.90] - predictions[0.10]) / 2.563, 0.015)
    z = (actual - median) / scale
    actual_raw = np.maximum(0.0, np.expm1(actual))
    median_raw = np.maximum(0.0, np.expm1(median))
    raw_error = median_raw - actual_raw
    log_error = median - actual
    actual_sum = float(np.sum(np.abs(actual_raw)))
    relative = np.divide(np.abs(raw_error), np.abs(actual_raw),
                         out=np.where(np.abs(raw_error) <= 1e-12, 0.0, np.inf),
                         where=np.abs(actual_raw) > 1e-12)
    inside50 = (actual >= lower50) & (actual <= upper50)
    inside80 = (actual >= lower80) & (actual <= upper80)
    pinball_by_quantile = {}
    for q in QUANTILES:
        error = actual - predictions[q]
        pinball_by_quantile[str(q)] = float(np.mean(np.maximum(q * error, (q - 1.0) * error)))
    signed_log_quantiles = np.quantile(log_error, [0.01, 0.10, 0.50, 0.90, 0.99]) if len(log_error) else np.full(5, np.nan)
    abs_raw_quantiles = np.quantile(np.abs(raw_error), [0.50, 0.90, 0.95, 0.99]) if len(raw_error) else np.full(4, np.nan)
    metrics: dict[str, Any] = {
        "n": int(len(actual)),
        "mae_log1p": float(np.mean(np.abs(log_error))),
        "rmse_log1p": float(np.sqrt(np.mean(log_error ** 2))),
        "mae_raw": float(np.mean(np.abs(raw_error))),
        "rmse_raw": float(np.sqrt(np.mean(raw_error ** 2))),
        "wape_pct": float(np.sum(np.abs(raw_error)) / actual_sum * 100) if actual_sum > 1e-12 else None,
        "bias_pct": float(np.sum(raw_error) / actual_sum * 100) if actual_sum > 1e-12 else None,
        "underprediction_pct": float(np.mean(raw_error < 0) * 100),
        "overprediction_pct": float(np.mean(raw_error > 0) * 100),
        "hit5_pct": float(np.mean(relative <= 0.05) * 100),
        "hit10_pct": float(np.mean(relative <= 0.10) * 100),
        "abs_error_raw_p50_p90_p95_p99": [round(float(x), 6) for x in abs_raw_quantiles],
        "signed_error_log1p_p01_p10_p50_p90_p99": [round(float(x), 6) for x in signed_log_quantiles],
        "residual_autocorrelation_log1p": _autocorrelation(log_error, (1, 2, 5, 15, 30, 60)),
        "mean_pinball_loss": _mean_pinball_loss(actual, predictions),
        "pinball_by_quantile": pinball_by_quantile,
        "coverage_50": float(np.mean(inside50)),
        "coverage_80": float(np.mean(inside80)),
        "coverage50_lower_miss_pct": float(np.mean(actual < lower50) * 100),
        "coverage50_upper_miss_pct": float(np.mean(actual > upper50) * 100),
        "coverage80_lower_miss_pct": float(np.mean(actual < lower80) * 100),
        "coverage80_upper_miss_pct": float(np.mean(actual > upper80) * 100),
        "interval_score_50_log1p": _interval_score(actual, lower50, upper50, 0.50),
        "interval_score_80_log1p": _interval_score(actual, lower80, upper80, 0.20),
        "mean_width_50_log1p": float(np.mean(upper50 - lower50)),
        "mean_width_80_log1p": float(np.mean(upper80 - lower80)),
        "mean_width_50_raw": float(np.mean(np.maximum(0.0, np.expm1(upper50)) - np.maximum(0.0, np.expm1(lower50)))),
        "mean_width_80_raw": float(np.mean(np.maximum(0.0, np.expm1(upper80)) - np.maximum(0.0, np.expm1(lower80)))),
        "mean_abs_z": float(np.mean(np.abs(z))),
        "calibration_score50_p50_log": float(np.quantile(score50, 0.50)) if len(score50) else None,
        "calibration_score80_p80_log": float(np.quantile(score80, 0.80)) if len(score80) else None,
        "calibration_score50_n": int(len(score50)),
        "calibration_score80_n": int(len(score80)),
    }
    baselines = dict(baseline_predictions_log or {})
    if naive_prediction_log is not None and "persistence_last_observation" not in baselines:
        baselines["persistence_last_observation"] = np.asarray(naive_prediction_log, dtype=np.float64)
    baseline_comparison: dict[str, Any] = {}
    for baseline_name, baseline_log in baselines.items():
        baseline_log = np.asarray(baseline_log, dtype=np.float64)
        if len(baseline_log) != len(actual):
            continue
        valid = np.isfinite(baseline_log) & np.isfinite(actual)
        if not np.any(valid):
            baseline_comparison[baseline_name] = {"n": 0, "status": "no_valid_baseline_samples"}
            continue
        baseline_raw = np.maximum(0.0, np.expm1(baseline_log[valid]))
        subset_actual = actual_raw[valid]
        baseline_error = baseline_raw - subset_actual
        subset_denominator = float(np.sum(np.abs(subset_actual)))
        baseline_wape = float(np.sum(np.abs(baseline_error)) / subset_denominator * 100) if subset_denominator > 1e-12 else None
        model_subset_error = median_raw[valid] - subset_actual
        model_subset_wape = float(np.sum(np.abs(model_subset_error)) / subset_denominator * 100) if subset_denominator > 1e-12 else None
        baseline_relative = np.divide(np.abs(baseline_error), np.abs(subset_actual),
                                      out=np.where(np.abs(baseline_error) <= 1e-12, 0.0, np.inf),
                                      where=np.abs(subset_actual) > 1e-12)
        baseline_comparison[baseline_name] = {
            "n": int(np.sum(valid)), "wape_pct": baseline_wape,
            "mae_raw": float(np.mean(np.abs(baseline_error))),
            "bias_pct": float(np.sum(baseline_error) / subset_denominator * 100) if subset_denominator > 1e-12 else None,
            "hit5_pct": float(np.mean(baseline_relative <= 0.05) * 100),
            "hit10_pct": float(np.mean(baseline_relative <= 0.10) * 100),
            "model_wape_same_subset_pct": model_subset_wape,
            "model_improvement_vs_baseline_pct": (
                float((baseline_wape - model_subset_wape) / baseline_wape * 100)
                if baseline_wape is not None and baseline_wape > 1e-12 and model_subset_wape is not None else None
            ),
        }
    if baseline_comparison:
        metrics["baseline_comparison"] = baseline_comparison
        persistence = baseline_comparison.get("persistence_last_observation")
        if persistence and persistence.get("wape_pct") is not None:
            metrics["naive_wape_pct"] = persistence["wape_pct"]
            metrics["naive_mae_raw"] = persistence["mae_raw"]
            metrics["improvement_vs_naive_wape_pct"] = persistence.get("model_improvement_vs_baseline_pct")
    if timestamps_ms is not None and len(timestamps_ms) == len(actual):
        metrics["temporal_slices"] = _bucket_metrics(
            actual, median, lower50, upper50, lower80, upper80, timestamps_ms
        )
    return metrics, float(pad50), float(pad80)


def _feature_importance_summary(model_key: str, model: Any) -> dict[str, Any]:
    """Return within-model feature importance; values are not compared across libraries."""
    try:
        names = FEATURE_NAMES
        if isinstance(model, dict) and "estimator" in model:
            names, model = model["columns"], model["estimator"]
        if model_key == "lightgbm":
            importance = np.zeros(len(names), dtype=np.float64)
            for quantile_model in model.values():
                importance += np.asarray(quantile_model.booster_.feature_importance(importance_type="gain"), dtype=np.float64)
            method = "sum_lightgbm_gain_across_quantiles"
        else:
            importance = np.asarray(model.get_feature_importance(type="FeatureImportance"), dtype=np.float64)
            method = "catboost_feature_importance"
        if importance.size != len(names):
            return {"status": "unavailable", "reason": "feature_count_mismatch", "returned_count": int(importance.size)}
        total = float(np.sum(np.maximum(importance, 0.0)))
        normalized = importance / total * 100.0 if total > 0 else np.zeros_like(importance)
        order = np.argsort(normalized)[::-1]
        top = [{"feature": names[int(index)], "importance_pct": round(float(normalized[index]), 4)}
               for index in order[:15] if normalized[index] > 0]
        group_share = {}
        for group, (start, stop) in feature_groups(names).items():
            group_share[group] = round(float(sum(normalized[i] for i, n in enumerate(names) if start <= FEATURE_INDEX[n] < stop)), 4)
        return {
            "status": "ok", "method": method, "top_features": top,
            "zero_importance_features": int(np.sum(importance <= 0)),
            "group_importance_pct": group_share,
        }
    except Exception as exc:
        return {"status": "unavailable", "reason": f"{type(exc).__name__}: {exc}"[:160]}


def _weekly_missing(X, targets, source, names=FEATURE_NAMES):
    """Partition missing exact lags by timestamp, without guessing why a point was rejected."""
    from ai_engine.model import WEEK_SLOTS
    start, stop = FEATURE_GROUPS["exact_weekly_lags"]
    columns = [i for i in range(start, stop) if FEATURE_NAMES[i] in names]
    missing = ~np.isfinite(X[:, columns])
    required = np.asarray(targets)[:, None] - (np.asarray(columns)-start+1)*WEEK_SLOTS*STEP_MS
    warm = required < source[0]
    absent = missing & ~warm & ~np.isin(required, source)
    eligible = int((~warm).sum())
    return dict(warmup=int((missing & warm).sum()), absent_source=int(absent.sum()),
                unavailable_with_source=int((missing & ~warm & ~absent).sum()),
                eligible=eligible, missing_after_warmup_pct=round(100*int((missing & ~warm).sum())/eligible, 3)
                if eligible else None)


def _eligible_target_mask(context, timestamps: np.ndarray, cutoff_ms: int) -> tuple[np.ndarray, dict[str, int]]:
    """Keep unblocked/confirmed-trend targets and report every rejected label."""
    mask: list[bool] = []
    labels: dict[str, int] = {}
    for raw_timestamp in timestamps:
        timestamp = int(raw_timestamp)
        if timestamp not in context.blocked:
            label = "UNBLOCKED"
            allowed = True
        else:
            label = str(context.label(timestamp, int(cutoff_ms)) or "UNKNOWN")
            allowed = label == "EXPECTED_TREND"
        labels[label] = labels.get(label, 0) + 1
        mask.append(allowed)
    return np.asarray(mask, dtype=bool), dict(sorted(labels.items()))


def _feature_matrix_diagnostics(X: np.ndarray, y: np.ndarray, names=FEATURE_NAMES) -> dict[str, Any]:
    """Compact but rich diagnostics for feature availability, scale and target association."""
    X = np.asarray(_project(X, names), dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    missing = ~np.isfinite(X)
    per_feature: dict[str, Any] = {}
    correlations: list[tuple[float, str, float, int]] = []
    for index, feature in enumerate(names):
        column = X[:, index]
        mask = np.isfinite(column) & np.isfinite(y)
        values = column[mask]
        item: dict[str, Any] = {
            "missing_pct": round(float(np.mean(~np.isfinite(column)) * 100), 3) if len(column) else None,
            "finite_n": int(len(values)),
        }
        if len(values):
            q = np.quantile(values, [0.01, 0.50, 0.99])
            std = float(np.std(values))
            item.update({
                "min": round(float(np.min(values)), 6),
                "p01": round(float(q[0]), 6), "p50": round(float(q[1]), 6),
                "p99": round(float(q[2]), 6), "max": round(float(np.max(values)), 6),
                "mean": round(float(np.mean(values)), 6), "std": round(std, 6),
                "constant": bool(std <= 1e-12),
            })
            if len(values) >= 20 and std > 1e-12 and float(np.std(y[mask])) > 1e-12:
                corr = float(np.corrcoef(values, y[mask])[0, 1])
                if math.isfinite(corr):
                    correlations.append((abs(corr), feature, corr, len(values)))
        per_feature[feature] = item
    groups = {}
    for name, (start, stop) in feature_groups(names).items():
        indices = [i for i, n in enumerate(names) if start <= FEATURE_INDEX[n] < stop]
        block = X[:, indices]
        groups[name] = {
            "columns": len(indices),
            "missing_pct": round(float(np.mean(~np.isfinite(block)) * 100), 3) if block.size else None,
            "columns_with_missing": int(np.sum(np.any(~np.isfinite(block), axis=0))) if block.size else 0,
            "constant_columns": sum(bool(per_feature[names[i]].get("constant")) for i in indices),
        }
    finite_y = y[np.isfinite(y)]
    target_stats = {}
    if len(finite_y):
        q = np.quantile(finite_y, [0.01, 0.10, 0.50, 0.90, 0.99])
        target_stats = {
            "min": round(float(np.min(finite_y)), 6), "p01": round(float(q[0]), 6),
            "p10": round(float(q[1]), 6), "p50": round(float(q[2]), 6),
            "p90": round(float(q[3]), 6), "p99": round(float(q[4]), 6),
            "max": round(float(np.max(finite_y)), 6),
            "mean": round(float(np.mean(finite_y)), 6), "std": round(float(np.std(finite_y)), 6),
        }
    correlations.sort(reverse=True)
    return {
        "rows": int(X.shape[0]), "columns": int(X.shape[1]),
        "overall_missing_pct": round(float(np.mean(missing) * 100), 4) if X.size else None,
        "feature_group_missing_pct": groups,
        "feature_missing_pct": {key: value["missing_pct"] for key, value in per_feature.items()},
        "feature_distribution": per_feature,
        "top_abs_feature_target_correlations": [
            {"feature": name, "pearson_r": round(corr, 6), "abs_r": round(abs_corr, 6), "n": n}
            for abs_corr, name, corr, n in correlations[:20]
        ],
        "target_log1p": target_stats,
        "diagnostic_note": "Feature-target Pearson correlations are descriptive only, not causal importance; tree importance is recorded separately.",
    }


def train_one_series(series_id: str, timestamps_ms: list[int], values: list[float],
                     peer_timestamps_ms: list[int], peer_values: list[float],
                     output: Path,
                     progress_callback: Callable[..., None] | None = None,
                     model_generation_id: str | None = None, *, breaks=(), observations=None) -> dict[str, Any]:
    profile = config.profile(series_id)
    generation_id = str(model_generation_id or uuid.uuid4().hex)
    training_started = time.perf_counter()
    feature_started = time.perf_counter()
    if progress_callback:
        progress_callback("preparing", "started", 0, 1)
    from ai_engine.normal_context import build_context
    context = build_context(timestamps_ms, values, breaks=breaks if profile.max_sample_gap_seconds else None,
                            observations=observations)
    irregular = bool(profile.max_sample_gap_seconds)
    guarded = series_id in SHAD_SERIES or irregular
    X, y, target_ts, _actual_values = build_feature_rows(
        timestamps_ms, values, peer_timestamps_ms, peer_values,
        context=context, max_gap_seconds=profile.max_sample_gap_seconds, breaks=breaks,
        irregular=irregular,
        progress_callback=(lambda current, total: progress_callback("preparing", "progress", current, total))
        if progress_callback else None,
    )
    feature_elapsed_seconds = time.perf_counter() - feature_started
    if progress_callback:
        progress_callback("preparing", "completed", len(y), len(timestamps_ms))
    possible_targets = max(0, len(timestamps_ms) - (1 if profile.max_sample_gap_seconds else 61))
    skipped = possible_targets - len(y)

    # Strict chronological split shared by both algorithms: train -> validation ->
    # conformal calibration -> untouched final holdout.
    calibration_start, _, holdout_n = split_counts(
        len(y), profile, guarded=(series_id in SHAD_SERIES or bool(profile.max_sample_gap_seconds))
    )
    test_start = len(y) - holdout_n
    if calibration_start < profile.min_train_rows:
        raise ValueError(
            f"{series_id}: need {profile.min_train_rows + 300 + 500} eligible targets including validation, "
            f"calibration and holdout; got {len(y)} of {possible_targets} observed targets "
            f"({skipped} lack an observed one-step pair or enough input history)"
        )

    train_X, train_y = X[:calibration_start], y[:calibration_start]
    validation_n = max(1, (test_start - calibration_start) // 2)
    validation_X = X[calibration_start:calibration_start + validation_n]
    validation_y = y[calibration_start:calibration_start + validation_n]
    calibration_X = X[calibration_start + validation_n:test_start]
    calibration_y = y[calibration_start + validation_n:test_start]
    if len(calibration_y) < 60:
        raise ValueError(f"{series_id}: insufficient conformal calibration rows after validation split "
                         f"({len(calibration_y)}/60 minimum)")
    test_X, test_y = X[test_start:], y[test_start:]
    validation_ts = target_ts[calibration_start:calibration_start + validation_n]
    cal_ts = target_ts[calibration_start + validation_n:test_start]
    eligible = np.ones(validation_n, dtype=bool)
    calibration_mask = np.ones(len(calibration_y), dtype=bool)
    validation_labels: dict[str, int] = {"UNGUARDED": len(validation_ts)}
    calibration_labels: dict[str, int] = {"UNGUARDED": len(cal_ts)}
    calibration_scope = "all_targets"
    if guarded:
        eligible, validation_labels = _eligible_target_mask(context, validation_ts, int(validation_ts[-1]))
        calibration_mask, calibration_labels = _eligible_target_mask(context, cal_ts, int(cal_ts[-1]))
        if eligible.sum() < 60:
            raise ValueError(
                f"{series_id}: fewer than 60 eligible validation targets "
                f"({int(eligible.sum())}/{len(validation_ts)}; blocked={len(validation_ts)-int(eligible.sum())}; "
                f"window_ms={int(validation_ts[0])}..{int(validation_ts[-1])}; labels={validation_labels})"
            )
        if calibration_mask.sum() < 60:
            raise ValueError(
                f"{series_id}: insufficient eligible calibration targets "
                f"({int(calibration_mask.sum())}/{len(cal_ts)}; blocked={len(cal_ts)-int(calibration_mask.sum())}; "
                f"window_ms={int(cal_ts[0])}..{int(cal_ts[-1])}; labels={calibration_labels})"
            )
        calibration_scope = "eligible_targets"
        if irregular:
            adjacent = calibration_mask & np.array([int(t)-STEP_MS in context.raw for t in cal_ts])
            adjacent_n = int(adjacent.sum())
            if adjacent_n >= 60:
                calibration_mask = adjacent
                calibration_scope = "one_step"
            else:
                calibration_scope = "next_observation"
    output.mkdir(parents=True, exist_ok=True)
    models_by_key: dict[str, Any] = {}
    model_fit_seconds: dict[str, float] = {}
    # Only the fitting partition determines the training window and labels.
    size = _fit_size(train_y)
    shifted = size < len(train_y)
    weights = _training_weights(train_y[-size:], target_ts[calibration_start-size:calibration_start], context)
    for model_key, fit_model in (("lightgbm", _fit_lightgbm), ("catboost", _fit_catboost)):
        if model_key not in profile.tree_models:
            continue
        fit_started = time.perf_counter()
        if progress_callback:
            progress_callback(model_key, "started", 0, 1)
        def iteration_progress(current: int, total: int, key: str = model_key) -> None:
            if progress_callback:
                progress_callback(key, "progress", current, total)
        models_by_key[model_key] = _fit_candidate(
            fit_model, model_key, train_X[-size:], train_y[-size:], iteration_progress, weights, profile)
        model_fit_seconds[model_key] = round(time.perf_counter() - fit_started, 3)
        if progress_callback:
            progress_callback(model_key, "completed", 1, 1)

    results: dict[str, Any] = {}
    holdout_predictions: dict[str, list[dict[str, Any]]] = {}
    selection_losses: dict[str, float] = {}
    incumbent = output.parent / "dual_training_report.json"
    old_report = json.loads(incumbent.read_text(encoding="utf8")) if incumbent.is_file() else {}
    previous_winner = None
    for key in profile.tree_models:
        model = models_by_key[key]
        quantile_crossing: dict[str, Any] = {}
        validation_crossing: dict[str, Any] = {}
        calibration_crossing: dict[str, Any] = {}
        validation_q = predict_quantiles(key, model, validation_X, validation_crossing)
        decision = "initial"
        comparison = {}
        prior = None
        if old_report:
            previous = model_artifact_path(output.parent, series_id, key, old_report)
            if previous.is_file():
                try:
                    from ai_engine.generation_state import verify_candidate
                    verify_candidate(previous,old_report,series_id,key)
                    prior = joblib.load(previous)
                except Exception as exc:
                    decision = "replace_invalid"
                    print("Incumbent unavailable",series_id,key,type(exc).__name__,flush=True)
        if (prior and profile.matches(prior) and prior.get("feature_version")==FEATURE_VERSION and prior.get("model_version")==MODEL_VERSION
                and prior.get("series_id")==series_id and prior.get("model_key")==key):
            # Only compare on targets after the incumbent's selection window.
            cutoff = prior.get("comparison_end_ms", prior.get("selection_end_ms",prior.get("validation_end_timestamp_ms",0)))
            if guarded and any(
                item.get("series_id") == series_id and item.get("winner_by_selection_pinball") == key
                for item in old_report.get("series", [])
            ):
                previous_winner = key
            mask = eligible & (validation_ts > max(cutoff,prior["training_cutoff_timestamp_ms"]))
            if prior["training_cutoff_timestamp_ms"] >= target_ts[calibration_start]:
                raise ValueError("History does not advance the previous training cutoff")
            prior_crossing = {}
            old_q = predict_quantiles(key,prior["models"],validation_X,prior_crossing)
            def score(q):
                return _mean_pinball_loss(validation_y[mask],{k:v[mask] for k,v in q.items()})
            def center_error(q):
                return np.mean(np.abs(np.expm1(q[.5][mask]) - np.expm1(validation_y[mask])))
            comparison = {"fresh_targets": int(mask.sum()), "previous_cutoff_ms": int(cutoff)}
            if comparison["fresh_targets"] >= 60:
                comparison.update(candidate_pinball=float(score(validation_q)), previous_pinball=float(score(old_q)),
                                  candidate_mae=float(center_error(validation_q)), previous_mae=float(center_error(old_q)))
            if (comparison["fresh_targets"] < 60 or comparison["candidate_pinball"] >= .995*comparison["previous_pinball"]
                    or comparison["candidate_mae"] > 1.01*comparison["previous_mae"]):
                model, validation_q, decision = prior["models"],old_q,"retained"
                validation_crossing = prior_crossing
                comparison["reason"] = ("insufficient_fresh_targets" if comparison["fresh_targets"] < 60
                                        else "pinball_or_mae_threshold")
            else:
                decision = "promoted"
        selection_losses[key] = _mean_pinball_loss(
            validation_y[eligible], {q: v[eligible] for q, v in validation_q.items()})
        validation_y_eligible = validation_y[eligible]
        validation_q_eligible = {q: values[eligible] for q, values in validation_q.items()}
        validation_actual_raw = np.maximum(0.0, np.expm1(validation_y_eligible))
        validation_median_raw = np.maximum(0.0, np.expm1(validation_q_eligible[0.50]))
        validation_error_raw = validation_median_raw - validation_actual_raw
        validation_denominator = float(np.sum(np.abs(validation_actual_raw)))
        validation_relative = np.divide(
            np.abs(validation_error_raw), np.abs(validation_actual_raw),
            out=np.where(np.abs(validation_error_raw) <= 1e-12, 0.0, np.inf),
            where=np.abs(validation_actual_raw) > 1e-12,
        )
        validation_metrics = {
            "n": int(eligible.sum()),
            "total_n": int(len(validation_y)),
            "eligible_n": int(eligible.sum()),
            "blocked_n": int(len(validation_y) - int(eligible.sum())),
            "eligible_pct": round(float(eligible.mean() * 100), 3) if len(eligible) else None,
            "selection_mean_pinball_loss": float(selection_losses[key]),
            "mae_raw": float(np.mean(np.abs(validation_error_raw))),
            "rmse_raw": float(np.sqrt(np.mean(validation_error_raw ** 2))),
            "wape_pct": float(np.sum(np.abs(validation_error_raw)) / validation_denominator * 100)
                if validation_denominator > 1e-12 else None,
            "bias_pct": float(np.sum(validation_error_raw) / validation_denominator * 100)
                if validation_denominator > 1e-12 else None,
            "underprediction_pct": float(np.mean(validation_error_raw < 0) * 100),
            "overprediction_pct": float(np.mean(validation_error_raw > 0) * 100),
            "hit5_pct": float(np.mean(validation_relative <= 0.05) * 100),
            "hit10_pct": float(np.mean(validation_relative <= 0.10) * 100),
            "pinball_by_quantile": {
                str(q): float(np.mean(np.maximum(
                    q * (validation_y_eligible - validation_q_eligible[q]),
                    (q - 1.0) * (validation_y_eligible - validation_q_eligible[q]),
                )))
                for q in QUANTILES
            },
        }
        cal_q = predict_quantiles(key, model, calibration_X, calibration_crossing)
        test_q = predict_quantiles(key, model, test_X, quantile_crossing)
        ordered_source_ts = np.sort(np.asarray(timestamps_ms, dtype=np.int64))

        def _source_before(timestamp: int) -> int | None:
            position = int(np.searchsorted(ordered_source_ts, int(timestamp), side="left"))
            return int(ordered_source_ts[position - 1]) if position > 0 else None

        if irregular:
            persistence_rows = []
            for timestamp in target_ts[test_start:]:
                prior_stamp = _source_before(int(timestamp))
                persistence_rows.append(context.raw.get(prior_stamp, math.nan))
            persistence = np.asarray(persistence_rows, dtype=np.float64)
        else:
            persistence = np.array([context.raw[int(t)-STEP_MS] for t in target_ts[test_start:]])
        metrics, pad50, pad80 = _metrics(
            test_y, test_q, calibration_y[calibration_mask],
            {q: v[calibration_mask] for q, v in cal_q.items()}, target_ts[test_start:],
            naive_prediction_log=persistence,
            baseline_predictions_log={
                "persistence_last_observation": persistence,
                "guarded_last_input": test_X[:, FEATURE_INDEX["lag_1"]].astype(np.float64),
                "weekly_scaled_expected": test_X[:, FEATURE_INDEX["weekly_scaled_expected"]].astype(np.float64),
                "same_time_last_week": test_X[:, FEATURE_INDEX["lag_exact_slot_1w"]].astype(np.float64),
                "weekly_weighted_mean": test_X[:, FEATURE_INDEX["weekly_weighted_mean"]].astype(np.float64),
                "weekly_median": test_X[:, FEATURE_INDEX["weekly_median"]].astype(np.float64),
            },
        )
        sigma = np.maximum((test_q[0.90] - test_q[0.10]) / 2.563, 0.015)
        lower50 = test_q[0.25] - pad50
        upper50 = test_q[0.75] + pad50
        lower80 = test_q[0.10] - pad80
        upper80 = test_q[0.90] + pad80
        if guarded:
            metrics["calibration_total_n"] = int(len(calibration_mask))
            metrics["calibration_eligible_n"] = int(calibration_mask.sum())
            metrics["calibration_blocked_n"] = int(len(calibration_mask) - int(calibration_mask.sum()))
            metrics["calibration_scope"] = calibration_scope
        if irregular:
            stamps = target_ts[test_start:]
            steps = (stamps - ordered_source_ts[np.searchsorted(ordered_source_ts, stamps)-1]) // STEP_MS
            horizons = {}
            for h in np.unique(steps):
                subset = steps == h
                actual = _actual_values[test_start:][subset]
                model_error = float(np.abs(np.expm1(test_q[.5][subset])-actual).sum())
                naive_error = float(np.abs(np.expm1(persistence[subset])-actual).sum())
                total = float(actual.sum())
                horizons[str(int(h))] = dict(
                    n=int(subset.sum()), wape_pct=100*model_error/total if total else None,
                    persistence_wape_pct=100*naive_error/total if total else None,
                    coverage_80=float(np.mean((lower80[subset] <= test_y[subset]) &
                                              (test_y[subset] <= upper80[subset]))))
        replay_rows: list[dict[str, Any]] = []
        for row_index, target_timestamp in enumerate(target_ts[test_start:]):
            actual_log = float(test_y[row_index])
            replay_origin = (_source_before(int(target_timestamp)) if irregular else None) or (int(target_timestamp) - STEP_MS)
            replay_rows.append({
                "target_timestamp_ms": int(target_timestamp),
                "forecast_origin_ms": int(replay_origin),
                "expected_log": float(test_q[0.50][row_index]),
                "lower_50_log": float(lower50[row_index]),
                "upper_50_log": float(upper50[row_index]),
                "lower_80_log": float(lower80[row_index]),
                "upper_80_log": float(upper80[row_index]),
                "model_z": float((actual_log - float(test_q[0.50][row_index])) / float(sigma[row_index])),
                "actual": float(_actual_values[test_start + row_index]),
                "model_version": MODEL_VERSION,
            })
        holdout_predictions[key] = replay_rows
        payload = {
            "model_key": key, "models": model, "profile_id": profile.fingerprint, "model_version": MODEL_VERSION,
            "feature_version": FEATURE_VERSION, "series_id": series_id,
            "model_generation_id": generation_id,
            "quantiles": list(QUANTILES), "pad50_log": pad50, "pad80_log": pad80,
            "training_config": {
                "weights": "normalized (0.4 + 0.6 * 2^(-age_days/28)) times adaptive state weight at fitting cutoff",
                "lightgbm": {**LIGHTGBM_PARAMS, **dict(profile.lightgbm), "alpha": "per_quantile", "n_jobs": TRAIN_THREADS},
                "catboost": {**CATBOOST_PARAMS, **dict(profile.catboost), "loss_function": "MultiQuantile", "thread_count": TRAIN_THREADS},
                "train_threads": TRAIN_THREADS, "quantiles": list(QUANTILES),
                "feature_formula": feature_formula_config(profile.feature_names, irregular=irregular),
            },
            "trained_at_ms": int(time.time() * 1000),
            "training_cutoff_timestamp_ms": int(target_ts[calibration_start - 1]),
            "training_rows": int(calibration_start),
            "validation_rows": int(len(validation_y)),
            "calibration_rows": int(len(calibration_y)),
            "holdout_rows": int(len(y) - test_start),
            "source_start_timestamp_ms": int(timestamps_ms[0]),
            "source_end_timestamp_ms": int(timestamps_ms[-1]),
            "training_start_timestamp_ms": int(target_ts[0]),
            "training_end_timestamp_ms": int(target_ts[calibration_start - 1]),
            "validation_start_timestamp_ms": int(target_ts[calibration_start]),
            "validation_end_timestamp_ms": int(target_ts[calibration_start + validation_n - 1]),
            "calibration_start_timestamp_ms": int(target_ts[calibration_start + validation_n]),
            "calibration_end_timestamp_ms": int(target_ts[test_start - 1]),
            "holdout_start_timestamp_ms": int(target_ts[test_start]),
            "holdout_end_timestamp_ms": int(target_ts[-1]),
            "source_rows": int(len(timestamps_ms)),
            "feature_rows": int(len(y)),
        }
        if decision=="retained":
            for field in ("training_rows","training_start_timestamp_ms","training_end_timestamp_ms","training_cutoff_timestamp_ms"):
                payload[field] = prior[field]
        else:
            payload.update(training_rows=size, training_start_timestamp_ms=int(target_ts[calibration_start-size]))
        payload.update(decision=decision,selection_end_ms=int(target_ts[calibration_start+validation_n-1]))
        payload["comparison_end_ms"] = (comparison["previous_cutoff_ms"]
            if comparison.get("reason") == "insufficient_fresh_targets" else payload["selection_end_ms"])
        from ai_engine.adaptive import seed
        seed_path = output/"online"/f"river_{series_id.lower()}_{key}_v5.joblib"
        seed_ts = target_ts[calibration_start+validation_n:test_start]
        residual = calibration_y-cal_q[.50]
        if irregular:
            residual[np.array([int(t)-STEP_MS not in context.raw for t in seed_ts])] = np.nan
        residual[np.array([int(t) in context.blocked and context.label(int(t), int(seed_ts[-1])) != "EXPECTED_TREND"
                           for t in seed_ts],dtype=bool)] = np.nan
        payload["river_gain"] = seed(seed_path, _project(calibration_X, profile.feature_names), residual, seed_ts)
        model_path = output / f"{series_id.lower()}_{key}_v4.joblib"
        fd, tmp_name = tempfile.mkstemp(prefix=f".{model_path.name}.", suffix=".tmp", dir=output)
        os.close(fd)
        try:
            joblib.dump(payload, tmp_name, compress=3)
            durable_replace(tmp_name, model_path)
        finally:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
        results[key] = {
            **({"holdout_by_horizon_steps": horizons,
                "calibration_scope": "one_step" if adjacent.sum() >= 60 else "next_observation"}
               if irregular else {}),
            "model_file": model_path.name, "metrics": metrics, "decision":decision, "river_gain":payload["river_gain"],
            "skipped_gap_targets": skipped,
            "feature_coverage_pct": round(100 * len(y) / possible_targets, 2),
            "validation_metrics": validation_metrics,
            "promotion_comparison": comparison,
            "fit_seconds": model_fit_seconds.get(key),
            "quantile_crossing": {
                "validation": validation_crossing, "calibration": calibration_crossing,
                "holdout": quantile_crossing,
                "policy": "count residual crossings, restore anchor, clip at zero, recount before ascending sort",
            },
            "feature_importance": _feature_importance_summary(key, model),
            "model_parameters": ({**LIGHTGBM_PARAMS, **dict(profile.lightgbm), "n_jobs": TRAIN_THREADS, "quantile_models": len(QUANTILES)}
                                 if key == "lightgbm" else
                                 {**CATBOOST_PARAMS, **dict(profile.catboost), "thread_count": TRAIN_THREADS, "loss_function": "MultiQuantile"}),
            "model_generation_id": generation_id,
            "training_cutoff_timestamp_ms": payload["training_cutoff_timestamp_ms"],
            "training_start_timestamp_ms": payload["training_start_timestamp_ms"],
            "training_end_timestamp_ms": payload["training_end_timestamp_ms"],
            "validation_rows": int(len(validation_y)),
            "validation_eligible_rows": int(eligible.sum()),
            "validation_blocked_rows": int(len(validation_y) - int(eligible.sum())),
            "calibration_eligible_rows": int(calibration_mask.sum()),
            "calibration_blocked_rows": int(len(calibration_mask) - int(calibration_mask.sum())),
            "calibration_scope": calibration_scope,
            "validation_start_timestamp_ms": int(target_ts[calibration_start]),
            "validation_end_timestamp_ms": int(target_ts[calibration_start + validation_n - 1]),
            "calibration_start_timestamp_ms": int(target_ts[calibration_start + validation_n]),
            "calibration_end_timestamp_ms": int(target_ts[test_start - 1]),
            "feature_version": FEATURE_VERSION,
            "model_version": MODEL_VERSION,
            "quantiles": list(QUANTILES),
            "source_rows": int(len(timestamps_ms)),
            "feature_rows": int(len(y)),
            "pad50_log": pad50, "pad80_log": pad80,
            "training_rows": payload["training_rows"],
            "calibration_rows": int(len(calibration_y)),
            "holdout_rows": int(len(y) - test_start),
            "selection_mean_pinball_loss": float(selection_losses[key]),
            "holdout_start_timestamp_ms": int(target_ts[test_start]),
            "holdout_end_timestamp_ms": int(target_ts[-1]),
        }

    # Candidate selection uses a dedicated earlier validation slice. The final
    # chronological holdout remains untouched for final out-of-sample reporting.
    best_winner = min(profile.tree_models, key=lambda key: selection_losses[key])
    winner = best_winner
    if previous_winner is None:
        selection_reason = "minimum_validation_pinball"
    elif previous_winner == best_winner:
        selection_reason = "incumbent_leads_validation"
    elif selection_losses[best_winner] < selection_losses[previous_winner] * (1.0 - SELECTION_HYSTERESIS):
        selection_reason = "challenger_exceeds_hysteresis_margin"
    else:
        winner = previous_winner
        selection_reason = "incumbent_within_hysteresis_margin"
    holdout_losses = {key: results[key]["metrics"]["mean_pinball_loss"] for key in profile.tree_models}
    holdout_best = min(holdout_losses.values())
    leaders = [key for key, loss in holdout_losses.items() if loss == holdout_best]
    return {
        "series_id": series_id, "status": "ready", "model_version": MODEL_VERSION,
        "feature_version": FEATURE_VERSION, "model_generation_id": generation_id,
        "profile_id": profile.fingerprint, "feature_names": list(profile.feature_names),
        "source_rows": len(timestamps_ms),
        "source_start_timestamp_ms": int(timestamps_ms[0]) if timestamps_ms else None,
        "source_end_timestamp_ms": int(timestamps_ms[-1]) if timestamps_ms else None,
        "feature_rows": len(y), "trained_at_ms": int(time.time() * 1000),
        "training_diagnostics": {
            "candidate_fit": {"rows": int(size), "level_shift": bool(shifted),
                              "protected_targets": sum(context.weight(int(t), int(target_ts[calibration_start-1])) < 1
                                                       for t in target_ts[calibration_start-size:calibration_start]),
                              "start_ms": int(target_ts[calibration_start-size]),
                              "end_ms": int(target_ts[calibration_start-1])},
            "feature_preparation_seconds": round(feature_elapsed_seconds, 3),
            "model_fit_seconds": model_fit_seconds,
            "total_series_training_seconds": round(time.perf_counter() - training_started, 3),
            "feature_matrix": {**_feature_matrix_diagnostics(X, y, profile.feature_names),
                               "weekly_missing": ({"mode": "tolerant_weekly",
                                    "reason": "irregular native timestamps use nearest observations within tolerance"}
                                   if profile.max_sample_gap_seconds else
                                   _weekly_missing(X, target_ts, timestamps_ms, profile.feature_names))},
            "split": {
                "train_rows": int(len(train_y)), "validation_rows": int(len(validation_y)),
                "validation_eligible_rows": int(eligible.sum()),
                "validation_blocked_rows": int(len(validation_y) - int(eligible.sum())),
                "calibration_rows": int(len(calibration_y)),
                "calibration_eligible_rows": int(calibration_mask.sum()),
                "calibration_blocked_rows": int(len(calibration_y) - int(calibration_mask.sum())),
                "calibration_scope": calibration_scope,
                "holdout_rows": int(len(test_y)),
                "train_pct": round(len(train_y) / len(y) * 100, 3),
                "validation_pct": round(len(validation_y) / len(y) * 100, 3),
                "calibration_pct": round(len(calibration_y) / len(y) * 100, 3),
                "holdout_pct": round(len(test_y) / len(y) * 100, 3),
                "holdout_formula": f"min(max({profile.holdout_slots}, floor(n*0.10)), max(500, floor(n/4)))",
                "calibration_formula": (
                    f"min(max({profile.calibration_slots}, floor(n*0.10)), max(300, floor(n/6)))"
                    if guarded else
                    f"min(max({profile.calibration_slots}, floor(n*0.05)), max(300, floor(n/8)))"
                ),
                "small_window_policy": f"Reserve {profile.min_train_rows} fit rows; guarded series reserve 10% combined for validation/calibration and retain 10% holdout; never lower the 60 eligible-target minimum.",
                "validation_policy": (
                    "causal_guard_eligible_targets_only; minimum_60; first_half_of_reserved_window"
                    if guarded else "all_validation_targets; first_half_of_reserved_window"
                ),
                "validation_label_counts": validation_labels,
                "calibration_label_counts": calibration_labels,
            },
            "feature_formula": feature_formula_config(profile.feature_names, irregular=irregular),
        },
        "winner_by_selection_pinball": winner,
        "winner_by_holdout_pinball": leaders[0] if len(leaders) == 1 else None,
        "holdout_comparison": {
            "mean_pinball_loss": holdout_losses, "leaders": leaders,
            "selected_excess_loss": holdout_losses[winner] - holdout_best,
            "used_for_selection": False,
        },
        "selection_metric": "validation_mean_pinball_loss",
        "selection_policy": {
            "hysteresis_relative_margin": SELECTION_HYSTERESIS if guarded else 0.,
            "eligible_validation_rows": int(eligible.sum()),
            "best_validation_model": best_winner,
            "previous_winner": previous_winner,
            "selected_model": winner,
            "reason": selection_reason,
        },
        "models": results,
        # Internal payload consumed by dual_train and deliberately excluded from the public JSON report.
        "_holdout_predictions": holdout_predictions,
        "split_policy": "identical chronological train/validation/conformal_calibration/untouched_holdout for both candidates",
    }



def fit_walkforward_snapshot(
    series_id: str,
    X: np.ndarray,
    y: np.ndarray,
    target_timestamps_ms: np.ndarray,
    checkpoint_timestamp_ms: int,
    progress_callback: Callable[[str, str, int, int], None] | None = None,
    *, context=None, legacy_guard=None,
) -> dict[str, dict[str, Any]]:
    """Fit the same V6 candidates for a strictly past-only historical checkpoint.

    The final 10% remains an untouched chronological holdout. Guarded series
    reserve 10% combined for validation and conformal calibration (5% each);
    unguarded series retain the original 5% combined reserve.
    Only the training partition is used to fit model weights. Holdout rows are
    never used to produce the subsequent walk-forward forecasts.
    """
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    target_ts = np.asarray(target_timestamps_ms, dtype=np.int64)
    if X.ndim != 2 or y.ndim != 1 or target_ts.ndim != 1 or not (
        len(X) == len(y) == len(target_ts)
    ):
        raise ValueError(f"{series_id}: invalid walk-forward feature arrays")
    profile = config.profile(series_id)
    if len(y) < profile.min_train_rows:
        raise ValueError(f"{series_id}: need at least {profile.min_train_rows} feature rows; got {len(y)}")

    calibration_start, _, holdout_n = split_counts(
        len(y), profile, guarded=(series_id in SHAD_SERIES or bool(profile.max_sample_gap_seconds))
    )
    test_start = len(y) - holdout_n
    if calibration_start < profile.min_train_rows or test_start <= calibration_start:
        raise ValueError(
            f"{series_id}: insufficient past-only train/calibration/holdout rows "
            f"(train={calibration_start}, calibration={test_start - calibration_start}, holdout={holdout_n})"
        )

    size = _fit_size(y[:calibration_start]) if legacy_guard is None else calibration_start
    fit = slice(calibration_start-size, calibration_start)
    train_X, train_y = X[fit], y[fit]
    pad_start = calibration_start + (test_start-calibration_start)//2
    calibration_X, calibration_y = X[pad_start:test_start], y[pad_start:test_start]
    weights = _training_weights(train_y, target_ts[fit], context)
    if legacy_guard is not None:
        weights *= np.where(np.isin(target_ts[:calibration_start], list(legacy_guard)), .02, 1.)
    fitted: dict[str, dict[str, Any]] = {}
    for model_key, fit_model in (("lightgbm", _fit_lightgbm), ("catboost", _fit_catboost)):
        if model_key not in profile.tree_models:
            continue
        if progress_callback:
            progress_callback(model_key, "started", 0, 1)

        def iteration_progress(current: int, total: int, key: str = model_key) -> None:
            if progress_callback:
                progress_callback(key, "progress", current, total)

        models = _fit_candidate(fit_model, model_key, train_X, train_y, iteration_progress, weights,
                                Profile() if legacy_guard is not None else profile)
        calibration_q = predict_quantiles(model_key, models, calibration_X)
        score50 = np.maximum.reduce((
            calibration_q[0.25] - calibration_y,
            calibration_y - calibration_q[0.75],
            np.zeros_like(calibration_y),
        ))
        score80 = np.maximum.reduce((
            calibration_q[0.10] - calibration_y,
            calibration_y - calibration_q[0.90],
            np.zeros_like(calibration_y),
        ))
        fitted[model_key] = {
            "model_key": model_key,
            "models": models,
            "model_version": FROZEN_SHADOW_SCHEMA[0] if legacy_guard is not None else MODEL_VERSION,
            "feature_version": FROZEN_SHADOW_SCHEMA[1] if legacy_guard is not None else FEATURE_VERSION,
            "series_id": series_id,
            "quantiles": list(QUANTILES),
            "pad50_log": _finite_sample_quantile(score50, 0.50),
            "pad80_log": _finite_sample_quantile(score80, 0.80),
            "training_cutoff_timestamp_ms": int(target_ts[calibration_start - 1]),
            "calibration_start_timestamp_ms": int(target_ts[pad_start]),
            "calibration_end_timestamp_ms": int(target_ts[test_start - 1]),
            "training_rows": int(size),
            "calibration_rows": int(test_start - pad_start),
            "reserved_holdout_rows": int(len(y) - test_start),
            "checkpoint_timestamp_ms": int(checkpoint_timestamp_ms),
            "trained_at_ms": int(time.time() * 1000),
            "training_policy": "V6 chronological train/calibration/holdout; holdout excluded from fit",
        }
        if progress_callback:
            progress_callback(model_key, "completed", 1, 1)
    return fitted

def live_feature_dict(timestamps_ms: list[int], values: list[float],
                      peer_timestamps_ms: list[int], peer_values: list[float], *,
                      context=None, legacy=False, max_gap_seconds=0,
                      irregular: bool = False) -> dict[str, float]:
    # Avoid copying 51 days of telemetry ten times per model and cycle.
    from bisect import bisect_left
    from ai_engine.weekly import WEEKS, WEEK
    if len(timestamps_ms) != len(values):
        raise ValueError("Mismatched timestamp/value counts")
    if not legacy and context is None:
        from ai_engine.normal_context import build_context
        context = build_context(timestamps_ms, values)
        values = context.clean
    if irregular and not legacy:
        # Native WAN path: as-of lags and tolerant weekly matching. No synthetic
        # 61-slot 2-minute window is required and no gap is forward-filled into
        # a fake origin observation.
        if not timestamps_ms:
            raise ValueError("Need at least one prior observation for native prediction")
        # Weekly history lives in context.raw. Only the last 61 bins can
        # contribute to the short lags, plus one preceding as-of sample.
        start = -62 if context is not None else 0
        ts_all = np.asarray(timestamps_ms[start:], dtype=np.int64)
        log_all = np.log1p(np.maximum(np.asarray(values[start:], dtype=float), 0.0))
        if np.any(np.diff(ts_all) <= 0):
            order = np.argsort(ts_all, kind="stable")
            ts_all, log_all = ts_all[order], log_all[order]
        target = int(ts_all[-1]) + STEP_MS
        own_map = context.raw if context is not None else {
            int(t): float(v) for t, v in zip(ts_all.tolist(), log_all.tolist())
        }
        vector = _irregular_feature_vector(
            ts_all, log_all, target, own_map, context, max_gap_seconds,
        )
        return {f"f{i}": float(v) for i, v in enumerate(vector)}
    if max_gap_seconds and not legacy:
        from collector_v4.grid import feature_grid
        tail, indices = feature_grid(timestamps_ms[-61:], max_gap_seconds)
        recent = values[-61:]
        values = [recent[i] for i in indices[-61:]]
        ts = np.asarray(tail[-61:], dtype=np.int64)
    else:
        ts = np.asarray(timestamps_ms[-61:],dtype=np.int64)
    if len(ts)<61 or np.any(np.diff(ts)!=STEP_MS):
        raise ValueError("Need 61 contiguous two-minute points for live prediction")
    if not legacy:
        log = np.log1p(np.asarray(values[-61:], dtype=float))
        vector = _feature_vector(ts, log, len(ts)-1, None, context.raw, context)
        return {f"f{i}": float(v) for i, v in enumerate(vector)}
    log = np.log1p(np.maximum(np.asarray(values[-61:],dtype=float),0.))
    own_map = {}
    for w in range(1,WEEKS+1):
        for lag in (0,1,5):
            stamp = int(ts[-1])+STEP_MS-w*WEEK-lag*STEP_MS
            j = bisect_left(timestamps_ms,stamp)
            if j<len(values) and timestamps_ms[j]==stamp:
                own_map[stamp]=math.log1p(max(0.,float(values[j])))
    vector = _feature_vector(ts, log, len(ts)-1, None, own_map, legacy=True)
    # Preserve NaN exactly as in build_feature_rows. LightGBM and CatBoost
    # were trained with missing values, not with zero-imputed missing lags.
    return {f"f{i}": (float(v) if math.isfinite(float(v)) else float("nan"))
            for i, v in enumerate(vector)}


def river_feature_dict(model_features: dict[str, float], names=None) -> dict[str, float]:
    """Create finite, explicit missingness features for River and JSON persistence."""
    result: dict[str, float] = {}
    if names is not None and (names != FEATURE_NAMES or len(model_features) != len(names)):
        model_features = {f"f{i}": model_features[f"f{FEATURE_INDEX[n]}"] for i, n in enumerate(names)}
    for key, raw in model_features.items():
        value = float(raw)
        missing = not math.isfinite(value)
        result[key] = 0.0 if missing else value
        result[f"missing_{key}"] = 1.0 if missing else 0.0
    return result


def predict_live_payload(payload: dict[str, Any], model_key: str, features: dict[str, float],
                         river_correction: float = 0.0,
                         pad50_override: float | None = None,
                         pad80_override: float | None = None) -> dict[str, float]:
    """Predict from an already-loaded model payload (efficient for multi-step horizons)."""
    vector = np.asarray([[features[f"f{i}"] for i in range(len(features))]], dtype=np.float32)
    q = predict_quantiles(model_key, payload["models"], vector)
    correction = float(np.clip(river_correction, -0.10, 0.10))
    pad50 = float(payload["pad50_log"] if pad50_override is None else pad50_override)
    pad80 = float(payload["pad80_log"] if pad80_override is None else pad80_override)
    values = {k: float(q[k][0]) + correction for k in QUANTILES}
    sigma = max((values[0.90] - values[0.10]) / 2.563, 0.015)
    return {
        "expected_log": values[0.50],
        "q10_log": values[0.10], "q25_log": values[0.25], "q50_log": values[0.50],
        "q75_log": values[0.75], "q90_log": values[0.90],
        "lower_50_log": values[0.25] - pad50,
        "upper_50_log": values[0.75] + pad50,
        "lower_80_log": values[0.10] - pad80,
        "upper_80_log": values[0.90] + pad80,
        "model_z": 0.0, "sigma_log": sigma,
        "river_correction_log": correction,
        "model_version": MODEL_VERSION,
    }


def predict_live(model_path: Path, model_key: str, features: dict[str, float],
                 river_correction: float = 0.0,
                 pad50_override: float | None = None,
                 pad80_override: float | None = None) -> dict[str, float]:
    return predict_live_payload(
        joblib.load(model_path), model_key, features, river_correction,
        pad50_override=pad50_override, pad80_override=pad80_override,
    )
