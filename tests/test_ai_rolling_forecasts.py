from __future__ import annotations

import math
import sqlite3
from pathlib import Path

from ai_engine.dual_models import MODEL_VERSION
from ai_engine.dual_state import DualStateStore


def _forecast_row(target: int, origin: int, expected_log: float, model_version: int = MODEL_VERSION):
    return {
        "target_timestamp_ms": target,
        "forecast_origin_ms": origin,
        "expected_log": expected_log,
        "q10_log": expected_log - 0.03,
        "q25_log": expected_log - 0.015,
        "q50_log": expected_log,
        "q75_log": expected_log + 0.015,
        "q90_log": expected_log + 0.03,
        "lower_50_log": expected_log - 0.02,
        "upper_50_log": expected_log + 0.02,
        "lower_80_log": expected_log - 0.04,
        "upper_80_log": expected_log + 0.04,
        "river_correction_log": 0.002,
        "river_applied": True,
        "features": {"f0": 0.1, "missing_f1": 0.0},
        "model_version": model_version,
    }


def test_future_forecasts_roll_forward_and_settled_point_is_immutable(tmp_path: Path):
    store = DualStateStore(tmp_path / "dual.sqlite")
    series = "SHAD_RUBIKA_TRAFFIC"
    origin = 1_800_000_060_000
    first_horizon = [
        _forecast_row(origin + step * 120_000, origin, math.log1p(100 + step))
        for step in range(1, 11)
    ]
    assert store.upsert_future_forecasts(series, "lightgbm", first_horizon) == 10

    initial = store.chart_points(series, "lightgbm", origin - 120_000, origin,
                                 origin, include_future=True)
    assert len(initial) == 10
    assert [point["forecast_horizon_steps"] for point in initial] == list(range(1, 11))
    assert all(point["status"] == "FORECAST_PENDING" for point in initial)

    actual_timestamp = origin + 120_000
    settled = store.settle(series, [{"timestamp_ms": actual_timestamp, "value": 111.0}])
    assert len(settled) == 1
    assert settled[0]["actual"] == 111.0

    new_origin = actual_timestamp
    refreshed = [
        _forecast_row(new_origin + step * 120_000, new_origin, math.log1p(110 + step))
        for step in range(1, 11)
    ]
    store.upsert_future_forecasts(series, "lightgbm", refreshed)

    with store.connect() as conn:
        settled_row = conn.execute(
            "SELECT actual,expected_log,forecast_origin_ms FROM candidate_forecasts "
            "WHERE series_id=? AND model_key=? AND target_timestamp_ms=?",
            (series, "lightgbm", actual_timestamp),
        ).fetchone()
    assert settled_row["actual"] == 111.0
    assert settled_row["forecast_origin_ms"] == origin

    rolling = store.chart_points(series, "lightgbm", actual_timestamp, actual_timestamp,
                                 actual_timestamp, include_future=True)
    assert len(rolling) == 11  # settled actual plus the next 10 pending targets
    assert rolling[0]["status"] == "READY"
    assert rolling[0]["timestamp_ms"] == actual_timestamp
    future = [point for point in rolling if point["status"] == "FORECAST_PENDING"]
    assert len(future) == 10
    assert future[0]["forecast_horizon_steps"] == 1
    assert future[-1]["forecast_horizon_steps"] == 10
    assert future[-1]["forecast_origin_ms"] == new_origin
    assert future[0]["river_applied"] is True


def test_live_candidate_reports_river_not_applied_when_no_online_model_state(tmp_path: Path):
    store = DualStateStore(tmp_path / "dual.sqlite")
    series = "SHAD_RUBIKA_TRAFFIC"
    origin = 1_800_000_060_000
    row = _forecast_row(origin + 120_000, origin, math.log1p(100.0))
    row["river_applied"] = False
    store.insert_forecast(series, "lightgbm", row)
    store.settle(series, [{"timestamp_ms": origin + 120_000, "value": 100.0}])
    points = store.chart_points(series, "lightgbm", origin + 120_000, origin + 120_000,
                                origin + 120_000, include_future=False)
    assert len(points) == 1
    assert points[0]["river_applied"] is False


def test_existing_candidate_database_migrates_river_applied_column(tmp_path: Path):
    database = tmp_path / "legacy-dual.sqlite"
    with sqlite3.connect(database) as conn:
        conn.execute("""CREATE TABLE candidate_forecasts (
            series_id TEXT NOT NULL, model_key TEXT NOT NULL,
            target_timestamp_ms INTEGER NOT NULL, forecast_origin_ms INTEGER NOT NULL,
            expected_log REAL NOT NULL, q10_log REAL NOT NULL, q25_log REAL NOT NULL,
            q50_log REAL NOT NULL, q75_log REAL NOT NULL, q90_log REAL NOT NULL,
            lower_50_log REAL NOT NULL, upper_50_log REAL NOT NULL,
            lower_80_log REAL NOT NULL, upper_80_log REAL NOT NULL,
            river_correction_log REAL NOT NULL DEFAULT 0,
            features_json TEXT NOT NULL, actual REAL, settled_at_ms INTEGER,
            river_updated INTEGER NOT NULL DEFAULT 0,
            impulse_excluded INTEGER NOT NULL DEFAULT 0,
            model_version INTEGER NOT NULL,
            PRIMARY KEY(series_id, model_key, target_timestamp_ms)
        )""")
    DualStateStore(database)
    with sqlite3.connect(database) as conn:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(candidate_forecasts)")}
    assert "river_applied" in columns


def test_holdout_replay_is_persisted_separately_for_both_models(tmp_path: Path):
    store = DualStateStore(tmp_path / "dual.sqlite")
    series = "SHAD_RUBIKA_SESSIONS"
    origin = 1_800_000_060_000
    replay = [{
        "target_timestamp_ms": origin + 120_000,
        "forecast_origin_ms": origin,
        "expected_log": math.log1p(5_000_000),
        "lower_50_log": math.log1p(4_900_000),
        "upper_50_log": math.log1p(5_100_000),
        "lower_80_log": math.log1p(4_800_000),
        "upper_80_log": math.log1p(5_200_000),
        "model_z": 0.25,
        "actual": 5_020_000,
        "model_version": MODEL_VERSION,
    }]
    for key in ("lightgbm", "catboost"):
        assert store.upsert_historical_holdout(series, key, replay) == 1
        points = store.chart_points(series, key, origin, origin + 120_000,
                                    origin + 120_000, include_future=False)
        assert len(points) == 1
        assert points[0]["model_key"] == key
        assert points[0]["status"] == "READY"
        assert points[0]["source_kind"] == "holdout_replay"
        assert points[0]["river_applied"] is False


def test_candidate_curves_api_returns_independent_model_outputs(tmp_path: Path, monkeypatch):
    import sys
    web = Path(__file__).resolve().parents[1] / "web-dashboard"
    if str(web) not in sys.path:
        sys.path.insert(0, str(web))
    from dashboard_api import ai_engine as api

    monkeypatch.setattr(api, "ROOT", tmp_path)
    store = DualStateStore(tmp_path / "data" / "ai_engine" / "dual_comparison_v5.sqlite")
    origin = 1_800_000_060_000
    replay = [{
        "target_timestamp_ms": origin + 120_000,
        "forecast_origin_ms": origin,
        "expected_log": math.log1p(1_000),
        "lower_50_log": math.log1p(990), "upper_50_log": math.log1p(1_010),
        "lower_80_log": math.log1p(980), "upper_80_log": math.log1p(1_020),
        "model_z": 0.1, "actual": 1_001, "model_version": MODEL_VERSION,
    }]
    for key in ("lightgbm", "catboost"):
        store.upsert_historical_holdout("SHAD_RUBIKA_TRAFFIC", key, replay)
    result = api.candidate_curves({
        "series_timestamps": {"SHAD_RUBIKA_TRAFFIC": [origin, origin + 120_000]},
        "include_future": False,
    })
    models = result["items"]["SHAD_RUBIKA_TRAFFIC"]["models"]
    assert len(models["lightgbm"]) == 1
    assert len(models["catboost"]) == 1
    assert models["lightgbm"][0]["model_key"] == "lightgbm"
    assert models["catboost"][0]["model_key"] == "catboost"


def test_worker_builds_ten_recursive_forecasts_for_one_candidate(monkeypatch, tmp_path: Path):
    import ai_engine.dual_worker as worker_module

    class FakeState:
        def calibration_pads(self, *args, **kwargs):
            return None, None, 0

    worker = worker_module.DualAIWorker.__new__(worker_module.DualAIWorker)
    worker.output = tmp_path
    worker.dual_state = FakeState()
    monkeypatch.setattr(worker_module.joblib, "load", lambda _path: {
        "models": {}, "pad50_log": 0.01, "pad80_log": 0.02,
        "model_version": MODEL_VERSION,
        "feature_version": worker_module.FEATURE_VERSION,
        "series_id": "SHAD_RUBIKA_TRAFFIC", "model_key": "lightgbm",
    })
    monkeypatch.setattr(worker_module, "load_model", lambda _path: (object(), 0))
    monkeypatch.setattr(worker_module, "predict_correction", lambda _model, _features: 0.0)
    monkeypatch.setattr(worker_module, "live_feature_dict", lambda ts, values, _pts, _pvs: {"f0": float(values[-1])})
    def fake_predict(_payload, _key, features, _correction, **_kwargs):
        expected = math.log1p(float(features["f0"]) + 1.0)
        return {
            "expected_log": expected,
            "q10_log": expected - 0.01, "q25_log": expected - 0.005,
            "q50_log": expected, "q75_log": expected + 0.005, "q90_log": expected + 0.01,
            "lower_50_log": expected - 0.01, "upper_50_log": expected + 0.01,
            "lower_80_log": expected - 0.02, "upper_80_log": expected + 0.02,
            "river_correction_log": 0.0, "model_version": MODEL_VERSION,
        }
    monkeypatch.setattr(worker_module, "predict_live_payload", fake_predict)

    origin = 1_800_000_060_000
    own = [{"timestamp_ms": origin - (60 - i) * 120_000, "value": 100.0 + i}
           for i in range(61)]
    peer = [{"timestamp_ms": origin - (60 - i) * 120_000, "value": 200.0 + i}
            for i in range(61)]
    peer += [{"timestamp_ms": origin + i * 120_000, "value": 10_000.0 + i}
             for i in range(1, 4)]  # Peer may be ahead; these are future at origin.
    peer_contexts = []
    original_live_feature_dict = worker_module.live_feature_dict
    def observe_peer_context(ts, values, pts, pvs):
        peer_contexts.append(dict(zip(pts, pvs)))
        return original_live_feature_dict(ts, values, pts, pvs)
    monkeypatch.setattr(worker_module, "live_feature_dict", observe_peer_context)
    rows = worker._forecast_candidate_horizon("SHAD_RUBIKA_TRAFFIC", "lightgbm", own, peer, origin)
    assert len(rows) == 10
    assert [row["target_timestamp_ms"] for row in rows] == [origin + i * 120_000 for i in range(1, 11)]
    assert all(row["forecast_origin_ms"] == origin for row in rows)
    assert [row["forecast_horizon_steps"] for row in rows] == list(range(1, 11))
    # The next step uses the previous predicted median as its own-series context.
    assert rows[1]["features"]["f0"] > rows[0]["features"]["f0"]
    assert peer_contexts == [{}] * 10




def test_persisted_model_performance_metrics_update_after_each_settlement(tmp_path: Path):
    store = DualStateStore(tmp_path / "dual.sqlite")
    series = "SHAD_RUBIKA_TRAFFIC"
    origin = 1_800_000_060_000
    expected_log = math.log1p(100.0)
    rows = [
        _forecast_row(origin + 120_000, origin, expected_log),
        _forecast_row(origin + 240_000, origin, expected_log),
    ]
    for key in ("lightgbm", "catboost"):
        store.upsert_future_forecasts(series, key, rows)
    store.settle(series, [
        {"timestamp_ms": origin + 120_000, "value": 104.0},
        {"timestamp_ms": origin + 240_000, "value": 120.0},
    ])
    store.mark_river_updated(series, "lightgbm", origin + 120_000, False)
    comparison = store.comparison(window_days=7, model_version=MODEL_VERSION)
    lightgbm = next(item for item in comparison["metrics"] if item["model_key"] == "lightgbm")
    catboost = next(item for item in comparison["metrics"] if item["model_key"] == "catboost")
    assert lightgbm["n"] == 2
    assert lightgbm["success_rate_5pct"] == 50.0
    assert lightgbm["success_rate_10pct"] == 50.0
    assert lightgbm["mae_actual"] > 0
    assert lightgbm["wape_pct"] > 0
    assert lightgbm["river_updates"] == 1
    assert lightgbm["last_settled_at_ms"] is not None
    assert catboost["n"] == 2
    reopened = DualStateStore(tmp_path / "dual.sqlite")
    again = reopened.comparison(window_days=7, model_version=MODEL_VERSION)
    assert next(item for item in again["metrics"] if item["model_key"] == "lightgbm")["n"] == 2


def test_worker_status_writer_publishes_atomic_learning_lifecycle(tmp_path: Path):
    import json
    import ai_engine.dual_worker as worker_module

    worker = worker_module.DualAIWorker.__new__(worker_module.DualAIWorker)
    worker.output = tmp_path
    payload = {
        "timestamp_ms": 1_800_000_000_000,
        "engine_version": 6,
        "status": "retraining",
        "auto_training": {"status": "running", "reason": "scheduled_24h_refresh"},
    }
    worker._write_worker_status(payload)
    saved = json.loads((tmp_path / "dual_worker_status.json").read_text(encoding="utf-8"))
    assert saved["status"] == "retraining"
    assert saved["auto_training"]["status"] == "running"
    assert not (tmp_path / "dual_worker_status.json.tmp").exists()



def test_live_curve_api_anchors_future_horizon_to_latest_collector_slot(tmp_path: Path, monkeypatch):
    import sys
    web = Path(__file__).resolve().parents[1] / "web-dashboard"
    if str(web) not in sys.path:
        sys.path.insert(0, str(web))
    from dashboard_api import ai_engine as api

    monkeypatch.setattr(api, "ROOT", tmp_path)
    sid = "SHAD_RUBIKA_TRAFFIC"
    origin = 1_800_000_060_000
    latest_source = origin + 120_000
    monkeypatch.setattr(api, "load_v4_registry", lambda _root: {sid: {"series_id": sid}})
    monkeypatch.setattr(api, "latest_eligible_timestamp_ms",
                        lambda graph, project_root: latest_source)

    store = DualStateStore(tmp_path / "data" / "ai_engine" / "dual_comparison_v5.sqlite")
    first = [_forecast_row(origin + step * 120_000, origin, math.log1p(100 + step))
             for step in range(1, 11)]
    store.upsert_future_forecasts(sid, "lightgbm", first)
    store.settle(sid, [{"timestamp_ms": latest_source, "value": 111.0}])
    next_horizon = [_forecast_row(latest_source + step * 120_000, latest_source,
                                  math.log1p(110 + step))
                    for step in range(1, 11)]
    store.upsert_future_forecasts(sid, "lightgbm", next_horizon)

    result = api.candidate_curves({
        "series_timestamps": {sid: [origin]},
        "include_future": True,
    })
    item = result["items"][sid]
    assert item["source_latest_timestamp_ms"] == latest_source
    assert item["worker_lag_ms"] is None
    lightgbm = item["models"]["lightgbm"]
    settled = [point for point in lightgbm if point["status"] == "READY"]
    future = [point for point in lightgbm if point["status"] == "FORECAST_PENDING"]
    assert settled and settled[-1]["timestamp_ms"] == latest_source
    assert len(future) == 10
    assert future[0]["timestamp_ms"] == latest_source + 120_000
    assert future[-1]["forecast_origin_ms"] == latest_source



def test_walkforward_replay_is_stored_separately_and_reports_naive_benchmark(tmp_path: Path):
    store = DualStateStore(tmp_path / "dual.sqlite")
    sid = "SHAD_RUBIKA_TRAFFIC"
    origin = 1_800_000_060_000
    actual = 1_000.0
    predicted = 1_010.0
    naive = 1_050.0
    rows = [{
        "target_timestamp_ms": origin + 120_000,
        "forecast_origin_ms": origin,
        "expected_log": math.log1p(predicted),
        "q10_log": math.log1p(980.0),
        "q25_log": math.log1p(995.0),
        "q50_log": math.log1p(predicted),
        "q75_log": math.log1p(1_020.0),
        "q90_log": math.log1p(1_040.0),
        "lower_50_log": math.log1p(990.0),
        "upper_50_log": math.log1p(1_025.0),
        "lower_80_log": math.log1p(970.0),
        "upper_80_log": math.log1p(1_050.0),
        "model_z": 0.4,
        "actual": actual,
        "naive_expected_log": math.log1p(naive),
        "river_correction_log": 0.001,
        "river_updated": True,
        "impulse_excluded": False,
        "training_cutoff_timestamp_ms": origin - 10 * 120_000,
        "retrain_timestamp_ms": origin - 5 * 120_000,
        "model_version": MODEL_VERSION,
    }]
    for model_key in ("lightgbm", "catboost"):
        assert store.replace_walkforward_segment(
            sid, origin + 120_000, origin + 120_000,
            {model_key: rows},
            {
                "retrain_timestamp_ms": origin - 5 * 120_000,
                "training_cutoff_timestamp_ms": origin - 10 * 120_000,
                "source_fingerprint": "fingerprint-1",
                "expected_slots": 1,
                "predicted_slots": 1,
                "model_version": MODEL_VERSION,
            },
        ) == 1

    points = store.chart_points(
        sid, "lightgbm", origin + 120_000, origin + 120_000,
        origin + 120_000, include_future=False,
    )
    assert len(points) == 1
    assert points[0]["source_kind"] == "walkforward_replay"
    assert points[0]["training_cutoff_timestamp_ms"] == origin - 10 * 120_000
    assert points[0]["forecast_horizon_steps"] == 1
    assert points[0]["river_applied"] is True

    metrics = store.walkforward_metrics(
        sid, "lightgbm", origin + 120_000, origin + 120_000,
    )
    assert metrics["n"] == 1
    assert abs(metrics["mae_actual"] - 10.0) < 1e-8
    assert abs(metrics["naive_mae_actual"] - 50.0) < 1e-8
    assert metrics["improvement_vs_naive_wape_pct"] > 0
    assert metrics["river_updated"] == 1
    summary = store.walkforward_summary(sid)
    assert summary["point_count"] == 2  # one persisted point for each candidate model
    assert summary["coverage_pct"] == 100.0


def test_walkforward_snapshot_uses_chronological_train_and_calibration_only(monkeypatch):
    import numpy as np
    import ai_engine.dual_models as models

    fitted_lengths = []
    def fake_fit(X, y, _progress=None):
        fitted_lengths.append(len(y))
        return {"stub": True}

    def fake_predict(_model_key, _model, X):
        return {
            0.10: np.full(len(X), 1.0),
            0.25: np.full(len(X), 1.1),
            0.50: np.full(len(X), 1.2),
            0.75: np.full(len(X), 1.3),
            0.90: np.full(len(X), 1.4),
        }

    monkeypatch.setattr(models, "_fit_lightgbm", fake_fit)
    monkeypatch.setattr(models, "_fit_catboost", fake_fit)
    monkeypatch.setattr(models, "predict_quantiles", fake_predict)

    n = 6_000
    X = np.zeros((n, 4), dtype=np.float32)
    y = np.linspace(1.0, 2.0, n, dtype=np.float32)
    timestamps = np.arange(n, dtype=np.int64) * 120_000 + 1_800_000_000_000
    checkpoint = int(timestamps[-1])
    fitted = models.fit_walkforward_snapshot(
        "SHAD_RUBIKA_TRAFFIC", X, y, timestamps, checkpoint,
    )
    holdout_n = min(max(2_520, int(n * 0.10)), max(500, n // 4))
    calibration_n = min(max(1_440, int(n * 0.05)), max(300, n // 8))
    expected_train_n = n - holdout_n - calibration_n
    assert fitted_lengths == [expected_train_n, expected_train_n]
    for model_key in ("lightgbm", "catboost"):
        assert fitted[model_key]["training_cutoff_timestamp_ms"] < checkpoint
        assert fitted[model_key]["training_rows"] == expected_train_n
        assert fitted[model_key]["reserved_holdout_rows"] == holdout_n
        assert fitted[model_key]["calibration_rows"] == calibration_n


def test_walkforward_segment_resume_requires_matching_source_fingerprint(tmp_path: Path):
    store = DualStateStore(tmp_path / "dual.sqlite")
    sid = "SHAD_RUBIKA_SESSIONS"
    start = 1_800_000_000_000
    metadata = {
        "retrain_timestamp_ms": start - 120_000,
        "training_cutoff_timestamp_ms": start - 600_000,
        "source_fingerprint": "source-A",
        "expected_slots": 720,
        "predicted_slots": 715,
        "model_version": MODEL_VERSION,
    }
    store.replace_walkforward_segment(sid, start, start + 719 * 120_000, {}, metadata)
    assert store.has_walkforward_segment(sid, start, "source-A")
    assert not store.has_walkforward_segment(sid, start, "source-B")



def test_walkforward_preparation_uses_daily_checkpoints_after_strict_warmup():
    import numpy as np
    from ai_engine.model import STEP_MS
    from ai_engine.walkforward_replay import _prepare_series

    count = 8 * 720
    start = 1_800_000_000_000
    timestamps = start + np.arange(count, dtype=np.int64) * STEP_MS
    own_values = 5_000_000 + 100_000 * np.sin(np.arange(count) * 2 * np.pi / 720) + np.arange(count) * 2
    peer_values = 2_000_000 + 50_000 * np.cos(np.arange(count) * 2 * np.pi / 720)
    own = [{"timestamp_ms": int(ts), "value": float(value)} for ts, value in zip(timestamps, own_values)]
    peer = [{"timestamp_ms": int(ts), "value": float(value)} for ts, value in zip(timestamps, peer_values)]

    prepared = _prepare_series("SHAD_RUBIKA_SESSIONS", own, peer, 30)
    assert prepared["status"] == "ready"
    assert prepared["segments"]
    first = prepared["segments"][0]
    # The first model is not allowed to start until train + calibration + holdout
    # partitions are all large enough for the current V6 fitting policy.
    assert first["training_rows"] >= 2_500
    assert first["calibration_rows"] >= 300
    assert first["holdout_rows"] >= 500
    assert (first["checkpoint_ms"] - start) >= 5 * 86_400_000
    for previous, current in zip(prepared["segments"], prepared["segments"][1:]):
        assert current["checkpoint_ms"] - previous["checkpoint_ms"] >= 86_400_000
        assert previous["segment_end_ms"] == current["checkpoint_ms"]


def test_walkforward_river_learns_only_after_actual_and_skips_impulses(monkeypatch):
    import numpy as np
    import ai_engine.walkforward_replay as replay

    class FakeRiver:
        def __init__(self):
            self.updates = 0

    monkeypatch.setattr(replay, "_new_model", lambda: FakeRiver())
    monkeypatch.setattr(replay, "predict_correction", lambda model, _features: model.updates * 0.01)
    monkeypatch.setattr(replay, "learn_residual", lambda model, _features, _residual: setattr(model, "updates", model.updates + 1))
    monkeypatch.setattr(replay, "predict_quantiles", lambda _key, _model, X: {
        0.10: np.full(len(X), 1.00), 0.25: np.full(len(X), 1.05),
        0.50: np.full(len(X), 1.10), 0.75: np.full(len(X), 1.15),
        0.90: np.full(len(X), 1.20),
    })

    start = 1_800_000_000_000
    target_ts = np.asarray([start + i * 120_000 for i in (1, 2, 3)], dtype=np.int64)
    X = np.zeros((3, 5), dtype=np.float32)
    actual = np.asarray([2_000.0, 2_100.0, 2_200.0], dtype=np.float64)
    own_by_time = {int(target - 120_000): float(value - 10) for target, value in zip(target_ts, actual)}
    payload = {
        "models": {}, "pad50_log": 0.01, "pad80_log": 0.02,
        "training_cutoff_timestamp_ms": start - 120_000,
    }
    rows = replay._predict_segment(
        "SHAD_RUBIKA_TRAFFIC", "lightgbm", payload, X, target_ts, actual,
        own_by_time, {int(target_ts[2]): True}, start,
    )
    assert [row["river_correction_log"] for row in rows] == [0.0, 0.01, 0.02]
    assert [row["river_updated"] for row in rows] == [True, True, False]
    assert [row["impulse_excluded"] for row in rows] == [False, False, True]



def test_walkforward_replay_end_to_end_with_stubbed_candidates(tmp_path: Path, monkeypatch):
    import numpy as np
    import ai_engine.walkforward_replay as replay
    from ai_engine.model import STEP_MS

    class FakeRiver:
        def __init__(self):
            self.updates = 0

    count = 8 * 720
    start = 1_800_000_000_000
    timestamps = start + np.arange(count, dtype=np.int64) * STEP_MS
    datasets = {}
    for sid, center, amplitude in (
        ("SHAD_RUBIKA_TRAFFIC", 200_000_000.0, 5_000_000.0),
        ("SHAD_RUBIKA_SESSIONS", 5_000_000.0, 100_000.0),
    ):
        values = center + amplitude * np.sin(np.arange(count) * 2 * np.pi / 720)
        datasets[sid] = [
            {"timestamp_ms": int(ts), "value": float(value)}
            for ts, value in zip(timestamps, values)
        ]

    monkeypatch.setattr(replay, "load_v4_registry", lambda _root: {
        sid: {"series_id": sid} for sid in replay.SERIES
    })
    monkeypatch.setattr(
        replay, "canonical_rows",
        lambda graph, _days, _root, bounded_read=True: datasets[graph["series_id"]],
    )

    def fake_fit(sid, _X, _y, _ts, checkpoint, progress_callback=None):
        cutoff = int(checkpoint) - 100 * STEP_MS
        return {
            key: {
                "models": {"stub": True},
                "pad50_log": 0.01,
                "pad80_log": 0.02,
                "training_cutoff_timestamp_ms": cutoff,
            }
            for key in ("lightgbm", "catboost")
        }

    monkeypatch.setattr(replay, "fit_walkforward_snapshot", fake_fit)
    monkeypatch.setattr(replay, "_new_model", lambda: FakeRiver())
    monkeypatch.setattr(replay, "predict_correction", lambda model, _features: model.updates * 0.0001)
    monkeypatch.setattr(replay, "learn_residual", lambda model, _features, _residual: setattr(model, "updates", model.updates + 1))
    monkeypatch.setattr(replay, "predict_quantiles", lambda _key, _model, X: {
        0.10: np.full(len(X), 15.30),
        0.25: np.full(len(X), 15.35),
        0.50: np.full(len(X), 15.40),
        0.75: np.full(len(X), 15.45),
        0.90: np.full(len(X), 15.50),
    })

    report = replay.run_walkforward_replay(
        30, tmp_path, tmp_path / "data" / "ai_engine" / "walkforward_progress.json",
    )
    assert report["status"] == "completed"
    assert report["replay_protocol_version"] == 1
    assert report["series"]["SHAD_RUBIKA_TRAFFIC"]["segments"] >= 2
    assert report["series"]["SHAD_RUBIKA_SESSIONS"]["segments"] >= 2
    store = DualStateStore(tmp_path / "data" / "ai_engine" / "walkforward_replay_v1.sqlite")
    for sid in replay.SERIES:
        summary = store.walkforward_summary(sid)
        assert summary["point_count"] > 0
        assert summary["coverage_pct"] > 95
        for model_key in ("lightgbm", "catboost"):
            metric = store.walkforward_metrics(
                sid, model_key, summary["first_timestamp_ms"], summary["last_timestamp_ms"],
            )
            assert metric["n"] > 0
            assert metric["naive_wape_pct"] is not None

    resumed = replay.run_walkforward_replay(
        30, tmp_path, tmp_path / "data" / "ai_engine" / "walkforward_progress.json",
    )
    for sid in replay.SERIES:
        assert resumed["series"][sid]["segments_reused"] == resumed["series"][sid]["segments"]
        assert resumed["series"][sid]["rows_written"] == 0



def test_walkforward_replay_window_change_starts_a_clean_generation(tmp_path: Path):
    store = DualStateStore(tmp_path / "dual.sqlite")
    sid = "SHAD_RUBIKA_TRAFFIC"
    start = 1_800_000_000_000
    metadata = {
        "retrain_timestamp_ms": start - 120_000,
        "training_cutoff_timestamp_ms": start - 600_000,
        "source_fingerprint": "source-A",
        "expected_slots": 1,
        "predicted_slots": 1,
        "model_version": MODEL_VERSION,
        "training_window_days": 30,
    }
    store.replace_walkforward_segment(sid, start, start, {}, metadata)
    assert store.ensure_walkforward_window(30) is False
    assert store.ensure_walkforward_window(100) is True
    assert store.walkforward_summary(sid)["point_count"] == 0
    assert store.ensure_walkforward_window(100) is False



def test_walkforward_checkpoint_shift_removes_overlapping_stale_segment(tmp_path: Path):
    store = DualStateStore(tmp_path / "dual.sqlite")
    sid = "SHAD_RUBIKA_SESSIONS"
    base = 1_800_000_000_000
    def metadata(fingerprint):
        return {
            "retrain_timestamp_ms": base,
            "training_cutoff_timestamp_ms": base - 600_000,
            "source_fingerprint": fingerprint,
            "expected_slots": 2,
            "predicted_slots": 2,
            "model_version": MODEL_VERSION,
            "training_window_days": 100,
        }
    store.replace_walkforward_segment(sid, base, base + 120_000, {}, metadata("old"))
    store.replace_walkforward_segment(sid, base + 120_000, base + 240_000, {}, metadata("shifted"))
    summary = store.walkforward_summary(sid)
    assert summary["completed_segments"] == 1



def test_candidate_curves_merge_isolated_walkforward_before_holdout_but_keep_live_records(tmp_path: Path, monkeypatch):
    import sys
    web = Path(__file__).resolve().parents[1] / "web-dashboard"
    if str(web) not in sys.path:
        sys.path.insert(0, str(web))
    from dashboard_api import ai_engine as api

    monkeypatch.setattr(api, "ROOT", tmp_path)
    sid = "SHAD_RUBIKA_TRAFFIC"
    origin = 1_800_000_060_000
    live_store = DualStateStore(tmp_path / "data" / "ai_engine" / "dual_comparison_v5.sqlite")
    replay_store = DualStateStore(tmp_path / "data" / "ai_engine" / "walkforward_replay_v1.sqlite")

    holdout = [{
        "target_timestamp_ms": origin,
        "forecast_origin_ms": origin - 120_000,
        "expected_log": math.log1p(900.0),
        "lower_50_log": math.log1p(890.0), "upper_50_log": math.log1p(910.0),
        "lower_80_log": math.log1p(880.0), "upper_80_log": math.log1p(920.0),
        "model_z": 0.1, "actual": 1_000.0, "model_version": MODEL_VERSION,
    }]
    live_store.upsert_historical_holdout(sid, "lightgbm", holdout)
    replay_row = {
        "target_timestamp_ms": origin,
        "forecast_origin_ms": origin - 120_000,
        "expected_log": math.log1p(980.0),
        "q10_log": math.log1p(950.0), "q25_log": math.log1p(970.0),
        "q50_log": math.log1p(980.0), "q75_log": math.log1p(990.0),
        "q90_log": math.log1p(1_010.0),
        "lower_50_log": math.log1p(960.0), "upper_50_log": math.log1p(1_000.0),
        "lower_80_log": math.log1p(940.0), "upper_80_log": math.log1p(1_020.0),
        "model_z": 0.2, "actual": 1_000.0, "naive_expected_log": math.log1p(1_000.0),
        "river_correction_log": 0.0, "river_updated": True, "impulse_excluded": False,
        "training_cutoff_timestamp_ms": origin - 10 * 120_000,
        "retrain_timestamp_ms": origin - 5 * 120_000, "model_version": MODEL_VERSION,
    }
    replay_store.replace_walkforward_segment(
        sid, origin, origin, {"lightgbm": [replay_row]},
        {
            "retrain_timestamp_ms": origin - 5 * 120_000,
            "training_cutoff_timestamp_ms": origin - 10 * 120_000,
            "source_fingerprint": "wf-merge",
            "expected_slots": 1, "predicted_slots": 1,
            "model_version": MODEL_VERSION, "training_window_days": 100,
        },
    )
    live_target = origin + 120_000
    live_row = _forecast_row(live_target, origin, math.log1p(1_050.0))
    live_store.upsert_future_forecasts(sid, "lightgbm", [live_row])
    live_store.settle(sid, [{"timestamp_ms": live_target, "value": 1_040.0}])

    result = api.candidate_curves({
        "series_timestamps": {sid: [origin, live_target]},
        "include_future": False,
    })
    points = result["items"][sid]["models"]["lightgbm"]
    by_time = {point["timestamp_ms"]: point for point in points}
    assert by_time[origin]["source_kind"] == "walkforward_replay"
    assert abs(by_time[origin]["expected"] - 980.0) < 1e-6
    assert by_time[live_target]["source_kind"] == "live_candidate"
    assert abs(by_time[live_target]["actual"] - 1_040.0) < 1e-6



def test_walkforward_database_adds_training_window_column_to_older_schema(tmp_path: Path):
    import sqlite3
    path = tmp_path / "dual.sqlite"
    with sqlite3.connect(path) as conn:
        conn.execute("""CREATE TABLE candidate_walkforward_segments (
            series_id TEXT NOT NULL, segment_start_ms INTEGER NOT NULL, segment_end_ms INTEGER NOT NULL,
            retrain_timestamp_ms INTEGER NOT NULL, training_cutoff_timestamp_ms INTEGER NOT NULL,
            source_fingerprint TEXT NOT NULL, expected_slots INTEGER NOT NULL,
            predicted_slots INTEGER NOT NULL, status TEXT NOT NULL,
            model_version INTEGER NOT NULL, replay_protocol_version INTEGER NOT NULL,
            completed_at_ms INTEGER NOT NULL,
            PRIMARY KEY(series_id,segment_start_ms,replay_protocol_version)
        )""")
    DualStateStore(path)
    with sqlite3.connect(path) as conn:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(candidate_walkforward_segments)")}
    assert "training_window_days" in columns


def test_rolling_live_accuracy_excludes_recently_settled_ancient_targets(tmp_path: Path):
    import time
    series = "SHAD_RUBIKA_TRAFFIC"
    store = DualStateStore(tmp_path / "candidates.sqlite")
    now_slot = int(time.time() * 1000) // 120_000 * 120_000
    old_slot = now_slot - 14 * 86_400_000
    rows = [
        _forecast_row(old_slot, old_slot - 120_000, math.log1p(100.0)),
        _forecast_row(now_slot, now_slot - 120_000, math.log1p(100.0)),
    ]
    for row in rows:
        store.insert_forecast(series, "lightgbm", row)
    store.settle(series, [
        {"timestamp_ms": old_slot, "value": 105.0},
        {"timestamp_ms": now_slot, "value": 110.0},
    ])
    metrics = store.comparison(window_days=7, model_version=MODEL_VERSION)["metrics"]
    current = next(row for row in metrics if row["series_id"] == series and row["model_key"] == "lightgbm")
    assert current["n"] == 1, "A 14-day-old target settled today must not inflate 7-day accuracy"


def test_river_update_acknowledgement_is_idempotent(tmp_path: Path):
    series = "SHAD_RUBIKA_SESSIONS"
    store = DualStateStore(tmp_path / "candidates.sqlite")
    target = 1_800_000_120_000
    store.insert_forecast(series, "catboost", _forecast_row(target, target - 120_000, math.log1p(100)))
    store.settle(series, [{"timestamp_ms": target, "value": 110.0}])
    store.mark_river_updated(series, "catboost", target, False)
    store.mark_river_updated(series, "catboost", target, False)
    with store.connect() as conn:
        state = conn.execute("SELECT river_updates FROM candidate_state WHERE series_id=? AND model_key=?", (series, "catboost")).fetchone()
        assert state["river_updates"] == 1


def test_online_calibration_only_reads_completed_learning_and_non_impulses(tmp_path: Path):
    import time
    series = "SHAD_RUBIKA_TRAFFIC"
    store = DualStateStore(tmp_path / "candidates.sqlite")
    base = int(time.time() * 1000) // 120_000 * 120_000
    for i in range(3):
        target = base - (3 - i) * 120_000
        store.insert_forecast(series, "lightgbm", _forecast_row(target, target - 120_000, math.log1p(100)))
        store.settle(series, [{"timestamp_ms": target, "value": 104.0}])
        if i < 2:
            store.mark_river_updated(series, "lightgbm", target, i == 1)
    _p50, _p80, count = store.calibration_pads(series, "lightgbm", minimum_samples=1)
    assert count == 1, "Only processed non-impulse observations should calibrate bands"



def test_candidate_curves_uses_current_source_preview_when_worker_is_behind(tmp_path: Path, monkeypatch):
    import json
    import sys
    web = Path(__file__).resolve().parents[1] / "web-dashboard"
    if str(web) not in sys.path:
        sys.path.insert(0, str(web))
    from dashboard_api import ai_engine as api

    monkeypatch.setattr(api, "ROOT", tmp_path)
    sid = "SHAD_RUBIKA_TRAFFIC"
    peer = "SHAD_RUBIKA_SESSIONS"
    old_origin = 1_800_000_060_000
    source_latest = old_origin + 20 * 120_000
    registry = {key: {"series_id": key, "graph_id": key.lower()} for key in (sid, peer)}
    monkeypatch.setattr(api, "load_v4_registry", lambda _root: registry)
    monkeypatch.setattr(api, "latest_eligible_timestamp_ms",
                        lambda graph, project_root: source_latest)
    output = tmp_path / "data" / "ai_engine"
    output.mkdir(parents=True, exist_ok=True)
    (output / "dual_worker_status.json").write_text(json.dumps({
        "timestamp_ms": source_latest - 20 * 120_000,
        "series": {sid: {"latest_timestamp_ms": old_origin}},
    }), encoding="utf-8")

    store = DualStateStore(output / "dual_comparison_v5.sqlite")
    # These are old pending forecasts, all now behind the latest Collector slot.
    store.upsert_future_forecasts(
        sid, "lightgbm",
        [_forecast_row(old_origin + step * 120_000, old_origin, math.log1p(100 + step))
         for step in range(1, 11)],
    )

    def preview_point(timestamp, origin, status, source_kind, value):
        return {
            "timestamp_ms": timestamp, "forecast_origin_ms": origin,
            "expected": value, "lower_50": value - 1, "upper_50": value + 1,
            "lower_80": value - 2, "upper_80": value + 2, "z": None,
            "actual": 999.0 if status == "READY" else None,
            "status": status, "model_key": "lightgbm", "model_version": MODEL_VERSION,
            "source_kind": source_kind, "preview_only": True,
        }

    preview = {
        "models": {
            sid: {
                "lightgbm": [
                    preview_point(source_latest, source_latest - 120_000, "READY",
                                  "live_preview_nowcast", 150.0),
                    *[
                        preview_point(source_latest + step * 120_000, source_latest,
                                      "FORECAST_PENDING", "live_preview", 150.0 + step)
                        for step in range(1, 11)
                    ],
                ],
                "catboost": [],
            },
            peer: {"lightgbm": [], "catboost": []},
        },
        "reasons": {sid: "current_source_preview_ready"},
        "generated_at_ms": source_latest + 1,
    }
    monkeypatch.setattr(api, "_build_live_preview_bundle", lambda *_args: preview)

    result = api.candidate_curves({
        "series_timestamps": {sid: [old_origin]},
        "include_future": True,
    })
    item = result["items"][sid]
    assert item["worker_lag_slots"] == 20
    assert item["live_preview_used"] is True
    points = item["models"]["lightgbm"]
    assert any(point["source_kind"] == "live_preview_nowcast"
               and point["timestamp_ms"] == source_latest for point in points)
    future = [point for point in points if point["status"] == "FORECAST_PENDING"]
    assert len(future) == 10
    assert future[0]["timestamp_ms"] == source_latest + 120_000
    assert future[-1]["timestamp_ms"] == source_latest + 10 * 120_000


def test_candidate_curves_preview_is_not_used_for_historical_fixed_windows(tmp_path: Path, monkeypatch):
    import sys
    web = Path(__file__).resolve().parents[1] / "web-dashboard"
    if str(web) not in sys.path:
        sys.path.insert(0, str(web))
    from dashboard_api import ai_engine as api

    monkeypatch.setattr(api, "ROOT", tmp_path)
    monkeypatch.setattr(api, "_build_live_preview_bundle",
                        lambda *_args: (_ for _ in ()).throw(AssertionError("preview must not run")))
    sid = "SHAD_RUBIKA_TRAFFIC"
    store = DualStateStore(tmp_path / "data" / "ai_engine" / "dual_comparison_v5.sqlite")
    origin = 1_800_000_060_000
    store.upsert_future_forecasts(
        sid, "lightgbm",
        [_forecast_row(origin + step * 120_000, origin, math.log1p(100 + step))
         for step in range(1, 11)],
    )
    result = api.candidate_curves({
        "series_timestamps": {sid: [origin, origin + 120_000]},
        "include_future": False,
    })
    assert result["items"][sid]["live_preview_used"] is False



def test_read_only_live_preview_builds_current_nowcast_and_ten_future_points(tmp_path: Path, monkeypatch):
    import sys
    import numpy as np
    web = Path(__file__).resolve().parents[1] / "web-dashboard"
    if str(web) not in sys.path:
        sys.path.insert(0, str(web))
    from dashboard_api import ai_engine as api

    monkeypatch.setattr(api, "ROOT", tmp_path)
    step = 120_000
    count = 8 * 720 + 1
    start = 1_800_000_060_000
    latest = start + (count - 1) * step
    series_ids = ("SHAD_RUBIKA_TRAFFIC", "SHAD_RUBIKA_SESSIONS")
    registry = {sid: {"series_id": sid, "graph_id": sid.lower()} for sid in series_ids}
    source = {}
    for index, sid in enumerate(series_ids):
        timestamps = start + np.arange(count, dtype=np.int64) * step
        values = 100_000.0 + index * 1_000.0 + np.arange(count, dtype=np.float64)
        source[sid] = [
            {"timestamp_ms": int(ts), "baseline_slot_timestamp_ms": int(ts),
             "value": float(value), "value_raw": str(value), "source_quality": "accepted"}
            for ts, value in zip(timestamps, values)
        ]

    monkeypatch.setattr(api, "read_graph_points",
                        lambda graph, **kwargs: (source[graph["series_id"]], {}))
    def fake_model_load(path):
        stem = Path(path).stem
        model_key = "catboost" if "catboost" in stem else "lightgbm"
        series_id = "SHAD_RUBIKA_SESSIONS" if "sessions" in stem else "SHAD_RUBIKA_TRAFFIC"
        return {
            "models": {"stub": True}, "pad50_log": 0.01, "pad80_log": 0.02,
            "model_version": MODEL_VERSION, "feature_version": api.FEATURE_VERSION,
            "series_id": series_id, "model_key": model_key,
        }
    monkeypatch.setattr(api.joblib, "load", fake_model_load)
    def fake_predict(_payload, _model_key, _features, correction, pad50_override=None, pad80_override=None):
        center = math.log1p(123.0) + float(correction)
        return {
            "expected_log": center,
            "q10_log": center - 0.04, "q25_log": center - 0.02,
            "q50_log": center, "q75_log": center + 0.02, "q90_log": center + 0.04,
            "lower_50_log": center - 0.03, "upper_50_log": center + 0.03,
            "lower_80_log": center - 0.06, "upper_80_log": center + 0.06,
            "model_z": 0.0, "sigma_log": 0.03,
            "river_correction_log": float(correction), "model_version": MODEL_VERSION,
        }
    monkeypatch.setattr(api, "predict_live_payload", fake_predict)

    output = tmp_path / "data" / "ai_engine"
    output.mkdir(parents=True, exist_ok=True)
    for sid in series_ids:
        for model_key in ("lightgbm", "catboost"):
            (output / f"{sid.lower()}_{model_key}_v4.joblib").write_bytes(b"stub")

    store = DualStateStore(output / "dual_comparison_v5.sqlite")
    bundle = api._build_live_preview_bundle(
        registry, {sid: latest for sid in series_ids}, store,
    )
    for sid in series_ids:
        for model_key in ("lightgbm", "catboost"):
            points = bundle["models"][sid][model_key]
            assert len(points) == 11
            assert points[0]["timestamp_ms"] == latest
            assert points[0]["source_kind"] == "live_preview_nowcast"
            assert points[0]["status"] == "READY"
            assert points[0]["actual"] == source[sid][-1]["value"]
            assert points[1]["timestamp_ms"] == latest + step
            assert points[1]["status"] == "FORECAST_PENDING"
            assert points[-1]["timestamp_ms"] == latest + 10 * step
            assert all(point["preview_only"] for point in points)

    cached = api._build_live_preview_bundle(
        registry, {sid: latest for sid in series_ids}, store,
    )
    assert cached["cache_hit"] is True

    # A missing peer stream must not block a healthy series' current forecast.
    partial = api._build_live_preview_bundle(
        registry, {series_ids[0]: latest, series_ids[1]: None}, store,
    )
    assert len(partial["models"][series_ids[0]]["lightgbm"]) == 11
    assert partial["reasons"][series_ids[1]] == "source_latest_unavailable"


def test_source_watch_signature_detects_same_slot_revision(monkeypatch, tmp_path: Path):
    import ai_engine.dual_worker as worker_module

    latest = 1_800_000_060_000
    revisions = {
        "SHAD_RUBIKA_TRAFFIC": "traffic-rev-1",
        "SHAD_RUBIKA_SESSIONS": "sessions-rev-1",
    }
    registry = {
        sid: {"series_id": sid, "graph_id": sid.lower()}
        for sid in worker_module.SERIES
    }
    monkeypatch.setattr(worker_module, "latest_eligible_timestamp_ms", lambda _graph, project_root: latest)
    monkeypatch.setattr(
        worker_module, "read_graph_revision_token",
        lambda graph, project_root: revisions[graph["series_id"]],
    )

    first = worker_module._source_watch_signature(registry, tmp_path)
    revisions["SHAD_RUBIKA_TRAFFIC"] = "traffic-rev-2"
    second = worker_module._source_watch_signature(registry, tmp_path)

    assert first != second
    assert first[0][1] == second[0][1] == latest


def test_worker_watch_heartbeat_does_not_overwrite_last_cycle_timestamp(tmp_path: Path):
    import json
    import time
    import ai_engine.dual_worker as worker_module

    worker = worker_module.DualAIWorker.__new__(worker_module.DualAIWorker)
    worker.output = tmp_path
    cycle_timestamp = int(time.time() * 1000) - 1_000
    worker._write_worker_status({"timestamp_ms": cycle_timestamp, "status": "ready"})

    worker_module._publish_watch_heartbeat(
        worker,
        (("SHAD_RUBIKA_TRAFFIC", 1, "rev-a", ()),),
        state="watching_for_source_revision",
    )
    saved = json.loads((tmp_path / "dual_worker_status.json").read_text(encoding="utf-8"))

    assert saved["timestamp_ms"] == cycle_timestamp
    assert saved["heartbeat_timestamp_ms"] >= cycle_timestamp
    assert saved["source_watch_status"] == "watching_for_source_revision"
    assert saved["last_source_check_ms"] == saved["heartbeat_timestamp_ms"]
