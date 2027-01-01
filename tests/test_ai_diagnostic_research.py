from __future__ import annotations

import numpy as np

from ai_engine.dual_models import _feature_matrix_diagnostics, _metrics
from ai_engine.dual_train import _source_diagnostics
from ai_engine.model import FEATURE_NAMES, QUANTILES, STEP_MS
from ai_engine.dual_worker import DualAIWorker


def test_source_diagnostics_captures_exact_weekly_slot_and_lag_math():
    # Four weekly repeats at one exact local weekday/2-minute slot.
    start = 1_798_000_000_000
    timestamps = [start + week * 7 * 24 * 30 * STEP_MS for week in range(4)]
    values = [100.0, 110.0, 120.0, 130.0]
    rows = [{"timestamp_ms": ts, "value": value} for ts, value in zip(timestamps, values)]

    result = _source_diagnostics(rows)

    assert result["valid_rows"] == 4
    assert result["value_distribution_log1p"]["n"] == 4
    assert result["timestamp_exact_autocorrelation_log1p"]["5040"]["pairs"] == 3
    profile = result["time_of_week_2m_profile_log1p"]
    assert profile["slots_per_week"] == 5040
    assert profile["populated_slots"] == 1
    assert profile["profile"][0][1] == 4


def test_feature_diagnostics_captures_missingness_scale_and_target_association():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(500, len(FEATURE_NAMES))).astype(np.float64)
    y = (2.5 * x[:, 0] + rng.normal(0, 0.05, size=500)).astype(np.float64)
    x[:50, 1] = np.nan

    result = _feature_matrix_diagnostics(x, y)

    assert result["rows"] == 500
    assert result["columns"] == len(FEATURE_NAMES)
    assert result["feature_distribution"][FEATURE_NAMES[1]]["missing_pct"] == 10.0
    assert result["top_abs_feature_target_correlations"][0]["feature"] == FEATURE_NAMES[0]


def test_holdout_metrics_include_naive_comparison_and_interval_asymmetry():
    actual = np.log1p(np.asarray([100.0, 110.0, 90.0, 120.0, 105.0]))
    median = actual - 0.03
    predictions = {
        0.10: median - 0.20,
        0.25: median - 0.08,
        0.50: median,
        0.75: median + 0.08,
        0.90: median + 0.20,
    }
    calibration = actual.copy()
    calibration_predictions = {q: calibration + (q - 0.5) * 0.3 for q in QUANTILES}
    timestamps = np.asarray([1_800_000_000_000 + i * STEP_MS for i in range(len(actual))])
    naive = np.log1p(np.asarray([98.0, 100.0, 110.0, 90.0, 120.0]))

    metrics, pad50, pad80 = _metrics(
        actual, predictions, calibration, calibration_predictions,
        timestamps, naive_prediction_log=naive,
        baseline_predictions_log={"same_time_last_week": naive},
    )

    assert pad50 >= 0 and pad80 >= 0
    assert metrics["n"] == 5
    assert "naive_wape_pct" in metrics
    assert "same_time_last_week" in metrics["baseline_comparison"]
    assert "improvement_vs_naive_wape_pct" in metrics
    assert "interval_score_50_log1p" in metrics
    assert "coverage50_lower_miss_pct" in metrics
    assert "slot_of_day_2m" in metrics["temporal_slices"]


def test_live_impulse_and_behavior_diagnostics_are_aggregated_without_raw_history():
    start = 1_800_000_000_000
    values = [100.0 + i * 0.1 for i in range(40)]
    values[25] = 180.0
    rows = [{"timestamp_ms": start + i * STEP_MS, "value": value} for i, value in enumerate(values)]

    impulse_map, impulse = DualAIWorker._impulses_with_diagnostics(rows)
    behavior = DualAIWorker._live_behavior_diagnostics(rows)

    assert len(impulse_map) == len(rows)
    assert impulse["scored_points"] > 0
    assert "score_abs_p50_p90_p99_max" in impulse
    assert "exact_lag_changes" in behavior
    assert "rolling_windows_log1p" in behavior
    assert "120" in behavior["rolling_windows_log1p"]


def test_live_selection_falls_back_when_weekly_features_are_missing():
    worker = object.__new__(DualAIWorker)
    sid = "SHAD_RUBIKA_TRAFFIC"
    report = {"series": [{
        "series_id": sid,
        "winner_by_selection_pinball": "catboost",
        "winner_by_holdout_pinball": "lightgbm",
    }]}
    comparison = {"metrics": [
        {"series_id": sid, "model_key": "catboost", "selection_n": 500,
         "selection_mean_pinball_loss": 0.20},
        {"series_id": sid, "model_key": "lightgbm", "selection_n": 500,
         "selection_mean_pinball_loss": 0.10},
    ]}
    incomplete = {
        "available_pct": 89.83,
        "missing_features": ["weekly_scaled_expected", "weekly_growth"],
        "groups": {"weekly_pattern": {"available_pct": 37.5}},
    }

    active, policy = worker._active_model_decision(
        sid, report, comparison, feature_health=incomplete,
    )

    assert active == "catboost"
    assert policy["live_selection_allowed"] is False
    assert policy["decision_reason"] == "live_selection_blocked_feature_health_offline_fallback"
    assert policy["feature_gate"]["weekly_pattern_available_pct"] == 37.5
    assert policy["feature_gate"]["missing_features"] == incomplete["missing_features"]


def test_live_selection_resumes_when_feature_evidence_is_healthy():
    worker = object.__new__(DualAIWorker)
    sid = "SHAD_RUBIKA_TRAFFIC"
    report = {"series": [{
        "series_id": sid,
        "winner_by_selection_pinball": "catboost",
        "winner_by_holdout_pinball": "lightgbm",
    }]}
    comparison = {"metrics": [
        {"series_id": sid, "model_key": "catboost", "selection_n": 500,
         "selection_mean_pinball_loss": 0.20},
        {"series_id": sid, "model_key": "lightgbm", "selection_n": 500,
         "selection_mean_pinball_loss": 0.10},
    ]}
    healthy = {
        "available_pct": 100.0,
        "missing_features": [],
        "groups": {"weekly_pattern": {"available_pct": 100.0}},
    }

    active, policy = worker._active_model_decision(
        sid, report, comparison, feature_health=healthy,
    )

    assert active == "lightgbm"
    assert policy["live_selection_allowed"] is True
    assert policy["feature_gate"]["allowed"] is True


def test_guarded_training_data_failures_use_longer_retry_cooldown():
    worker = object.__new__(DualAIWorker)

    delay = worker._training_retry_delay_ms(
        ValueError("SHAD_RUBIKA_SESSIONS: fewer than 60 eligible validation targets (12/3600)")
    )
    ordinary = worker._training_retry_delay_ms(ValueError("unexpected estimator failure"))

    assert delay == 60 * 60 * 1000
    assert ordinary == worker.TRAINING_RETRY_COOLDOWN_MS
