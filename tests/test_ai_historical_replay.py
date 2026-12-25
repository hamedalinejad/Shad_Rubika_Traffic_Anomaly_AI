from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web-dashboard"
if str(WEB) not in sys.path:
    sys.path.insert(0, str(WEB))

from ai_engine.state import AIStateStore  # noqa: E402
from dashboard_api import ai_engine as api  # noqa: E402


def test_holdout_replay_persists_only_requested_out_of_sample_points(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "ROOT", tmp_path)
    sid = "SHAD_RUBIKA_TRAFFIC"
    peer_id = "SHAD_RUBIKA_SESSIONS"
    output = tmp_path / "data" / "ai_engine"
    output.mkdir(parents=True)
    model_path = output / f"{sid.lower()}_lightgbm_v4.joblib"
    joblib.dump({"series_id": sid, "model_key": "lightgbm", "models": {},
                 "pad50_log": 0.01, "pad80_log": 0.02}, model_path)

    step = api.GRID_MS
    start = 1_800_000_000_000
    own = [{"timestamp_ms": start + i * step, "value": 1000.0 + i}
           for i in range(66)]
    peer = [{"timestamp_ms": start + i * step, "value": 2000.0 + i}
            for i in range(66)]
    source_cache = {sid: own, peer_id: peer}
    requested = [start + i * step for i in (62, 63, 64)]
    report = {"status": "ready_for_shadow", "model_version": api.MODEL_VERSION, "series": [{
        "series_id": sid, "winner_by_holdout_pinball": "lightgbm",
        "models": {"lightgbm": {
            "holdout_start_timestamp_ms": requested[0],
            "holdout_end_timestamp_ms": requested[-1],
        }},
    }]}

    def fake_predict_quantiles(model_key, model, vector):
        assert model_key == "lightgbm"
        assert vector.shape[0] == 1
        return {0.10: np.array([6.0]), 0.25: np.array([6.1]),
                0.50: np.array([6.2]), 0.75: np.array([6.3]),
                0.90: np.array([6.4])}

    monkeypatch.setattr(api, "predict_quantiles", fake_predict_quantiles)
    store = AIStateStore(output / "ai_state_v5.sqlite")
    result = api._generate_holdout_replay(
        sid, requested, {sid: {}, peer_id: {}}, report, source_cache, store
    )
    assert result["generated"] == len(requested)
    assert result["method"] == "strict_chronological_holdout_no_future_features"
    points = store.get_points(sid, requested)
    assert len(points) == len(requested)
    assert all(point["status"] == "READY" for point in points)
    assert all(point["expected"] > 0 for point in points)
    assert points[0]["forecast_origin_ms"] == requested[0] - step


def test_holdout_replay_refuses_points_outside_holdout(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "ROOT", tmp_path)
    sid = "SHAD_RUBIKA_TRAFFIC"
    output = tmp_path / "data" / "ai_engine"
    output.mkdir(parents=True)
    report = {"status": "ready_for_shadow", "model_version": api.MODEL_VERSION, "series": [{
        "series_id": sid, "winner_by_holdout_pinball": "lightgbm",
        "models": {"lightgbm": {"holdout_start_timestamp_ms": 1000,
                                  "holdout_end_timestamp_ms": 2000}},
    }]}
    result = api._generate_holdout_replay(
        sid, [3000], {sid: {}}, report, {sid: [], "SHAD_RUBIKA_SESSIONS": []},
        AIStateStore(output / "ai_state_v5.sqlite"),
    )
    assert result["generated"] == 0
    assert result["reason"] == "requested_window_outside_model_holdout"


def test_shadow_curve_endpoint_builds_missing_holdout_points(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "ROOT", tmp_path)
    sid = "SHAD_RUBIKA_TRAFFIC"
    peer_id = "SHAD_RUBIKA_SESSIONS"
    output = tmp_path / "data" / "ai_engine"
    output.mkdir(parents=True)
    step = api.GRID_MS
    start = 1_800_100_020_000
    own = [{"timestamp_ms": start + i * step, "baseline_slot_timestamp_ms": start + i * step,
            "value": 10_000.0 + i, "grid_status": "accepted"} for i in range(70)]
    peer = [{"timestamp_ms": start + i * step, "baseline_slot_timestamp_ms": start + i * step,
             "value": 20_000.0 + i, "grid_status": "accepted"} for i in range(70)]
    requested = [start + i * step for i in (62, 63, 64)]
    model_path = output / f"{sid.lower()}_lightgbm_v4.joblib"
    joblib.dump({"series_id": sid, "model_key": "lightgbm", "models": {},
                 "pad50_log": 0.01, "pad80_log": 0.02}, model_path)
    report = {"status": "ready_for_shadow", "model_version": api.MODEL_VERSION, "series": [{
        "series_id": sid, "winner_by_holdout_pinball": "lightgbm",
        "models": {"lightgbm": {"holdout_start_timestamp_ms": requested[0],
                                  "holdout_end_timestamp_ms": requested[-1]}},
    }]}
    (output / "dual_training_report.json").write_text(__import__("json").dumps(report), encoding="utf-8")
    monkeypatch.setattr(api, "load_v4_registry", lambda _root: {
        sid: {"series_id": sid}, peer_id: {"series_id": peer_id},
    })
    read_bounds = []
    def fake_read_graph_points(graph, **kwargs):
        read_bounds.append((kwargs.get("lower_ms"), kwargs.get("upper_ms")))
        rows = own if graph["series_id"] == sid else peer
        return rows, {}
    monkeypatch.setattr(api, "read_graph_points", fake_read_graph_points)
    monkeypatch.setattr(api, "predict_quantiles", lambda key, model, vector: {
        0.10: np.array([9.0]), 0.25: np.array([9.1]), 0.50: np.array([9.2]),
        0.75: np.array([9.3]), 0.90: np.array([9.4]),
    })
    result = api.shadow_curves({"series_timestamps": {sid: requested}})
    item = result["items"][sid]
    assert item["status"] == "shadow_ready"
    assert item["point_count"] == len(requested)
    assert item["historical_replay"]["generated"] == len(requested)
    assert all(point["status"] == "READY" for point in item["points"])
    assert read_bounds
    assert read_bounds[0][0] <= requested[0] - (5040 + 61) * api.GRID_MS
