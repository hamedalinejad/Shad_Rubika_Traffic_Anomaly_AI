from __future__ import annotations

import math
import sqlite3
import time
from pathlib import Path

import numpy as np

from ai_engine.model import MODEL_VERSION, QUANTILES, _mean_pinball_loss
from ai_engine.state import AIStateStore


def test_online_calibration_excludes_impulses_and_extreme_ai_z(tmp_path: Path):
    store = AIStateStore(tmp_path / "ai_state_v3.sqlite")
    now = int(time.time() * 1000)
    rows = []
    for index in range(40):
        expected = math.log1p(100.0)
        rows.append({
            "target_timestamp_ms": now - (39 - index) * 120_000,
            "forecast_origin_ms": now - (40 - index) * 120_000,
            "expected_log": expected,
            "lower_50_log": expected - 0.02,
            "upper_50_log": expected + 0.02,
            "lower_80_log": expected - 0.04,
            "upper_80_log": expected + 0.04,
            "model_z": 4.5 if index >= 35 else 0.2,
            "actual": 110.0,
            "model_version": 3,
        })
    assert store.insert_forecasts("SHAD_RUBIKA_TRAFFIC", rows) == 40
    for row in rows[:5]:
        store.mark_calibration_excluded("SHAD_RUBIKA_TRAFFIC", row["target_timestamp_ms"])

    pad50, pad80, count = store.calibration_pads("SHAD_RUBIKA_TRAFFIC", 0.0, 0.0)
    assert count == 30  # 5 impulse exclusions + 5 |AI Z| >= 3 exclusions.
    assert pad50 >= 0
    assert pad80 >= 0


def test_pinball_loss_uses_all_quantiles():
    actual = np.asarray([0.0, 1.0, 2.0])
    predictions = {
        q: np.asarray([0.5, 1.0, 1.5]) for q in QUANTILES
    }
    loss = _mean_pinball_loss(actual, predictions)
    assert math.isfinite(loss)
    assert loss > 0


def test_new_batch_generation_clears_old_forecasts_and_drift_reference(tmp_path: Path):
    store = AIStateStore(tmp_path / "ai_state.sqlite")
    now = int(time.time() * 1000)
    expected = math.log1p(100.0)
    store.insert_forecasts("SHAD_RUBIKA_TRAFFIC", [{
        "target_timestamp_ms": now - 120_000,
        "forecast_origin_ms": now - 240_000,
        "expected_log": expected,
        "lower_50_log": expected - 0.02, "upper_50_log": expected + 0.02,
        "lower_80_log": expected - 0.04, "upper_80_log": expected + 0.04,
        "model_z": 0.2, "actual": 110.0, "model_version": MODEL_VERSION,
    }])
    store.set_model_state("SHAD_RUBIKA_TRAFFIC", trained_at_ms=now - 86_400_000)
    for index in range(25):
        store.update_error_state("SHAD_RUBIKA_TRAFFIC", now + index, 1.0)
    store.record_event("SHAD_RUBIKA_TRAFFIC", now, "test_event", {"keep": True})

    removed = store.reset_model_generation()
    status = store.status()
    assert removed == 1
    assert status["forecast_rows"] == {}
    state = status["models"][0]
    assert state["ewma_abs_error"] is None
    assert state["reference_abs_error"] is None
    assert state["drift_streak"] == 0
    assert state["drift_detected"] == 0
    assert state["drift_observations"] == 0
    assert state["drift_status"] == "insufficient_evidence"
    assert status["events"]["test_event"] == 1


def test_legacy_collector_runtime_is_absent_from_release_tree():
    root = Path(__file__).resolve().parents[1]
    for relative in (
        "collector",
        "history_collector",
        "raw_collector",
        "run_collector.py",
        "run_core.py",
        "core",
    ):
        assert not (root / relative).exists(), relative
    launcher = (root / "launch_all.bat").read_text(encoding="utf-8")
    assert "run_collector_v4_loop.bat" in launcher
    assert "run_collector.bat" not in launcher
    assert "run_core.bat" not in launcher


def test_ai_curve_api_joins_raw_timestamp_to_collector_v4_canonical_slot(monkeypatch):
    import sys
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "web-dashboard"))
    from dashboard_api import ai_engine as api

    class FakeState:
        requested_slots = None

        def __init__(self, _path):
            pass

        def get_points(self, series_id, timestamps):
            self.requested_slots = list(timestamps)
            return [{
                "timestamp_ms": 60_000,
                "expected": 100.0,
                "lower_50": 95.0,
                "upper_50": 105.0,
                "lower_80": 90.0,
                "upper_80": 110.0,
                "z": 0.2,
                "actual": 101.0,
                "status": "READY",
                "model_version": 3,
                "forecast_origin_ms": -60_000,
            }]

    monkeypatch.setattr(api, "AIStateStore", FakeState)
    monkeypatch.setattr(api, "load_v4_registry", lambda _root: {"SHAD_RUBIKA_TRAFFIC": {"graph_id": "traffic"}})
    monkeypatch.setattr(api, "read_graph_points", lambda *args, **kwargs: ([], {}))

    result = api.shadow_curves({"series_timestamps": {"SHAD_RUBIKA_TRAFFIC": [62_000]}})
    point = result["items"]["SHAD_RUBIKA_TRAFFIC"]["points"][0]
    assert point["timestamp_ms"] == 62_000
    assert point["baseline_slot_timestamp_ms"] == 60_000


def test_worker_persists_current_ai_model_version():
    root = Path(__file__).resolve().parents[1]
    worker = (root / "ai_engine" / "worker.py").read_text(encoding="utf-8")
    state = (root / "ai_engine" / "state.py").read_text(encoding="utf-8")
    assert MODEL_VERSION == 3
    assert '"model_version": MODEL_VERSION' in worker
    assert 'or MODEL_VERSION' in state


def test_drift_status_is_unknown_until_twenty_settled_errors(tmp_path: Path):
    store = AIStateStore(tmp_path / "ai_state_drift.sqlite")
    now = int(time.time() * 1000)
    store.set_model_state("SHAD_RUBIKA_TRAFFIC", trained_at_ms=now)
    initial = store.status()["models"][0]
    assert initial["drift_status"] == "insufficient_evidence"
    assert initial["drift_observations"] == 0

    for index in range(19):
        state = store.update_error_state("SHAD_RUBIKA_TRAFFIC", now + index + 1, 0.01)
        assert state["drift_status"] == "insufficient_evidence"

    state = store.update_error_state("SHAD_RUBIKA_TRAFFIC", now + 20, 0.01)
    assert state["drift_observations"] == 20
    assert state["drift_status"] == "stable"
    assert store.status()["models"][0]["drift_status"] == "stable"


def test_existing_model_state_database_migrates_drift_observation_count(tmp_path: Path):
    path = tmp_path / "legacy_ai_state.sqlite"
    with sqlite3.connect(path) as conn:
        conn.execute("""CREATE TABLE model_state (
            series_id TEXT PRIMARY KEY,
            trained_at_ms INTEGER NOT NULL DEFAULT 0,
            last_processed_slot_ms INTEGER NOT NULL DEFAULT 0,
            ewma_abs_error REAL,
            reference_abs_error REAL,
            drift_streak INTEGER NOT NULL DEFAULT 0,
            drift_detected INTEGER NOT NULL DEFAULT 0,
            updated_at_ms INTEGER NOT NULL DEFAULT 0
        )""")
        conn.execute("INSERT INTO model_state(series_id) VALUES('SHAD_RUBIKA_TRAFFIC')")
    store = AIStateStore(path)
    with store.connect() as conn:
        columns = {str(row[1]) for row in conn.execute("PRAGMA table_info(model_state)")}
        row = conn.execute("SELECT drift_observations FROM model_state WHERE series_id=?",
                           ("SHAD_RUBIKA_TRAFFIC",)).fetchone()
    assert "drift_observations" in columns
    assert row[0] == 0
