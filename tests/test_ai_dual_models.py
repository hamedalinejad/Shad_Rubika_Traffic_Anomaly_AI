from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from ai_engine.dual_models import (
    MODEL_KEYS, MODEL_VERSION, live_feature_dict, model_artifact_path,
    predict_live, river_feature_dict, train_one_series,
)
from ai_engine.model import build_feature_rows
from ai_engine.dual_state import DualStateStore
from ai_engine.graph_config import config
from ai_engine.river_online import learn_residual, predict_correction, save_model


class FakeOnlineModel:
    def __init__(self):
        self.rows = 0
        self.mean = 0.0

    def predict_one(self, features):
        return self.mean

    def learn_one(self, features, target):
        self.rows += 1
        self.mean += (float(target) - self.mean) / self.rows


def synthetic_series(n=6000):
    step = 120_000
    start = 1_700_000_000_000
    x = np.arange(n)
    daily = np.sin((x % 720) / 720 * 2 * np.pi - 1.0)
    weekly = np.sin((x // 720) / 7 * 2 * np.pi)
    values = np.maximum(0.0, 3_000_000 + 900_000 * daily + 80_000 * weekly + 20_000 * np.sin(x * 0.17))
    peer = np.maximum(0.0, values * 0.0008 + 1200 * np.sin(x * 0.13))
    timestamps = (start + x * step).astype(np.int64).tolist()
    return timestamps, values.astype(float).tolist(), peer.astype(float).tolist()


def test_model_artifact_path_uses_immutable_generation_and_rejects_escape(tmp_path: Path):
    report = {
        "series": [{
            "series_id": "SHAD_RUBIKA_TRAFFIC",
            "models": {"lightgbm": {"model_file": "generations/gen-a/traffic.joblib"}},
        }]
    }
    resolved = model_artifact_path(tmp_path, "SHAD_RUBIKA_TRAFFIC", "lightgbm", report)
    assert resolved == tmp_path.resolve() / "generations" / "gen-a" / "traffic.joblib"

    report["series"][0]["models"]["lightgbm"]["model_file"] = "../outside.joblib"
    with pytest.raises(ValueError, match="escapes"):
        model_artifact_path(tmp_path, "SHAD_RUBIKA_TRAFFIC", "lightgbm", report)


def test_training_rejects_a_feature_count_that_leaves_too_small_a_fit_partition(tmp_path: Path):
    ts, values, peer = synthetic_series(n=2_561)  # 2,500 one-step feature rows.
    with pytest.raises(ValueError, match="insufficient training partition"):
        train_one_series("SHAD_RUBIKA_TRAFFIC", ts, values, ts, peer, tmp_path)


def test_lightgbm_and_catboost_train_on_same_chronological_split(tmp_path: Path):
    ts, values, peer = synthetic_series()
    progress_events = []
    result = train_one_series("SHAD_RUBIKA_TRAFFIC", ts, values, ts, peer, tmp_path,
                              progress_callback=lambda *event: progress_events.append(event))
    assert result["status"] == "ready"
    assert any(event[0] == "preparing" for event in progress_events)
    assert any(event[0] == "lightgbm" and event[1] == "progress" for event in progress_events)
    assert any(event[0] == "catboost" and event[1] == "progress" for event in progress_events)
    assert any(event[0] == "catboost" and event[1] == "progress" and event[2] == 180
               for event in progress_events)
    assert set(result["models"]) == set(MODEL_KEYS)
    assert result["models"]["lightgbm"]["holdout_start_timestamp_ms"] == result["models"]["catboost"]["holdout_start_timestamp_ms"]
    assert result["models"]["lightgbm"]["holdout_end_timestamp_ms"] == result["models"]["catboost"]["holdout_end_timestamp_ms"]
    for key in MODEL_KEYS:
        metrics = result["models"][key]["metrics"]
        assert math.isfinite(metrics["mean_pinball_loss"])
        assert 0.0 <= metrics["coverage_80"] <= 1.0
        model_path = tmp_path / result["models"][key]["model_file"]
        assert model_path.is_file()
        if key == "catboost":
            import joblib
            saved = joblib.load(model_path)
            assert saved["models"].tree_count_ == 180
            assert saved["model_generation_id"] == result["model_generation_id"]
            assert saved["validation_rows"] > 0
            assert saved["calibration_rows"] > 0


def test_live_prediction_loads_both_candidate_models(tmp_path: Path):
    ts, values, peer = synthetic_series()
    train_one_series("SHAD_RUBIKA_SESSIONS", ts, values, ts, peer, tmp_path)
    features = live_feature_dict(ts[-100:], values[-100:], ts[-100:], peer[-100:])
    for key in MODEL_KEYS:
        prediction = predict_live(tmp_path / f"shad_rubika_sessions_{key}_v4.joblib", key, features, 0.01)
        assert prediction["model_version"] == MODEL_VERSION
        assert prediction["lower_80_log"] <= prediction["expected_log"] <= prediction["upper_80_log"]


def test_river_online_residual_is_clipped_and_persisted(tmp_path: Path):
    model = FakeOnlineModel()
    features = {"f0": 0.5, "f1": -0.2}
    target = learn_residual(model, features, 5.0)
    assert target == 0.15
    assert predict_correction(model, features) == 0.10
    path = tmp_path / "river_test.joblib"
    save_model(path, model, 1)
    assert path.is_file()


def test_dual_state_keeps_model_candidates_separate_and_comparable(tmp_path: Path):
    state = DualStateStore(tmp_path / "dual.sqlite")
    for model_key, bias in (("lightgbm", 0.01), ("catboost", -0.01)):
        row = {
            "target_timestamp_ms": 1_700_000_120_000,
            "forecast_origin_ms": 1_700_000_000_000,
            "expected_log": math.log1p(100.0) + bias,
            "q10_log": math.log1p(90.0) + bias,
            "q25_log": math.log1p(95.0) + bias,
            "q50_log": math.log1p(100.0) + bias,
            "q75_log": math.log1p(105.0) + bias,
            "q90_log": math.log1p(110.0) + bias,
            "lower_50_log": math.log1p(94.0) + bias,
            "upper_50_log": math.log1p(106.0) + bias,
            "lower_80_log": math.log1p(88.0) + bias,
            "upper_80_log": math.log1p(112.0) + bias,
            "river_correction_log": 0.0,
            "features": {"f0": 0.0}, "model_version": 4,
        }
        assert state.insert_forecast("SHAD_RUBIKA_TRAFFIC", model_key, row)
    settled = state.settle("SHAD_RUBIKA_TRAFFIC", [{"timestamp_ms": 1_700_000_120_000, "value": 100.0}])
    assert len(settled) == 2
    for row in settled:
        state.mark_river_updated(row["series_id"], row["model_key"], row["target_timestamp_ms"], False)
    metrics = state.comparison(3650)["metrics"]
    assert len(metrics) == 2
    assert {row["model_key"] for row in metrics} == set(MODEL_KEYS)
    assert all(row["n"] == 1 and row["river_updates"] == 1 for row in metrics)
    assert state.river_update_count("SHAD_RUBIKA_TRAFFIC", "lightgbm") == 1
    with state.connect() as conn:
        river_state = conn.execute(
            "SELECT river_last_update_timestamp_ms FROM candidate_state WHERE series_id=? AND model_key=?",
            ("SHAD_RUBIKA_TRAFFIC", "lightgbm"),
        ).fetchone()
    assert river_state[0] == 1_700_000_120_000



def test_live_model_features_preserve_missing_values_and_river_features_are_finite():
    ts, values, peer = synthetic_series()
    # Deliberately pass only recent context: daily/weekly lags must remain missing,
    # not be silently converted to a real zero for the tree models.
    model_features = live_feature_dict(ts[-100:], values[-100:], ts[-100:], peer[-100:])
    assert any(not math.isfinite(value) for value in model_features.values())
    river_features = river_feature_dict(model_features)
    assert all(math.isfinite(value) for value in river_features.values())
    assert any(key.startswith("missing_") and value == 1.0
               for key, value in river_features.items())



def test_candidate_online_calibration_excludes_impulses_and_expands_bands(tmp_path: Path):
    state = DualStateStore(tmp_path / "dual.sqlite")
    now = 1_800_000_000_000
    rows = []
    for i in range(100):
        expected = math.log1p(100.0)
        rows.append({
            "target_timestamp_ms": now - (99 - i) * 120_000,
            "forecast_origin_ms": now - (100 - i) * 120_000,
            "expected_log": expected,
            "q10_log": expected - 0.01,
            "q25_log": expected - 0.005,
            "q50_log": expected,
            "q75_log": expected + 0.005,
            "q90_log": expected + 0.01,
            "lower_50_log": expected - 0.005,
            "upper_50_log": expected + 0.005,
            "lower_80_log": expected - 0.01,
            "upper_80_log": expected + 0.01,
            "river_correction_log": 0.0,
            "features": {"f0": 0.0},
            "model_version": MODEL_VERSION,
        })
    for row in rows:
        state.insert_forecast("SHAD_RUBIKA_TRAFFIC", "lightgbm", row)
    settled = state.settle("SHAD_RUBIKA_TRAFFIC", [
        {"timestamp_ms": row["target_timestamp_ms"], "value": 120.0} for row in rows
    ])
    assert len(settled) == 100
    for row in settled[:10]:
        state.mark_river_updated(row["series_id"], row["model_key"], row["target_timestamp_ms"], True)
    for row in settled[10:]:
        state.mark_river_updated(row["series_id"], row["model_key"], row["target_timestamp_ms"], False)
    pad50, pad80, n = state.calibration_pads(
        "SHAD_RUBIKA_TRAFFIC", "lightgbm", model_version=MODEL_VERSION, window_days=365
    )
    assert n == 90
    assert pad50 > 0
    assert pad80 > 0



def test_river_schema_v2_rejects_old_feature_contract(tmp_path: Path, monkeypatch):
    import joblib
    import ai_engine.river_online as river_online

    monkeypatch.setattr(river_online, "_new_model", lambda: FakeOnlineModel())
    path = tmp_path / "river.joblib"
    joblib.dump({"schema": 1, "model": FakeOnlineModel(), "updates": 99}, path)
    model, updates = river_online.load_model(path)
    assert updates == 0
    river_online.save_model(path, model, updates)
    payload = joblib.load(path)
    assert payload["schema"] == 3


def test_river_pending_sample_recovers_after_model_save_before_sqlite_ack(tmp_path: Path, monkeypatch):
    import joblib
    import ai_engine.river_online as river_online
    from ai_engine.dual_worker import DualAIWorker

    monkeypatch.setattr(river_online, "_new_model", lambda: FakeOnlineModel())
    monkeypatch.setattr(DualAIWorker, "_impulses", staticmethod(lambda _rows: {}))

    output = tmp_path / "data" / "ai_engine"
    output.mkdir(parents=True)
    store = DualStateStore(output / "dual.sqlite")
    worker = DualAIWorker.__new__(DualAIWorker)
    worker.output = output
    worker.dual_state = store

    target_ms = 1_800_000_120_000
    forecast = {
        "target_timestamp_ms": target_ms,
        "forecast_origin_ms": target_ms - 120_000,
        "expected_log": math.log1p(100.0),
        "q10_log": math.log1p(90.0), "q25_log": math.log1p(95.0),
        "q50_log": math.log1p(100.0), "q75_log": math.log1p(105.0),
        "q90_log": math.log1p(110.0),
        "lower_50_log": math.log1p(94.0), "upper_50_log": math.log1p(106.0),
        "lower_80_log": math.log1p(88.0), "upper_80_log": math.log1p(112.0),
        "river_correction_log": 0.0, "features": {"f0": 0.5},
        "model_version": MODEL_VERSION,
    }
    assert store.insert_forecast("SHAD_RUBIKA_TRAFFIC", "lightgbm", forecast)

    original_mark = store.mark_river_updated
    first_call = {"value": True}

    def fail_first_ack(*args, **kwargs):
        if first_call["value"]:
            first_call["value"] = False
            raise RuntimeError("simulated process interruption after River file save")
        return original_mark(*args, **kwargs)

    monkeypatch.setattr(store, "mark_river_updated", fail_first_ack)
    with pytest.raises(RuntimeError, match="simulated process interruption"):
        worker._settle_and_learn(
            "SHAD_RUBIKA_TRAFFIC", [{"timestamp_ms": target_ms, "value": 110.0}]
        )

    river_path = output / "river_shad_rubika_traffic_lightgbm_v5.joblib"
    saved = joblib.load(river_path)
    assert saved["updates"] == 1
    assert saved["last_target_timestamp_ms"] == target_ms
    assert len(store.pending_river_updates("SHAD_RUBIKA_TRAFFIC")) == 1

    monkeypatch.setattr(store, "mark_river_updated", original_mark)
    updates, excluded, by_model, settled_by_model = worker._settle_and_learn(
        "SHAD_RUBIKA_TRAFFIC", [{"timestamp_ms": target_ms, "value": 110.0}]
    )
    model, persisted_updates, last_target = river_online.load_model_state(river_path)
    assert updates == 0  # Reconciled, not learned twice.
    assert excluded == 0
    assert by_model["lightgbm"] == 0
    assert settled_by_model["lightgbm"] == 1
    assert model.rows == 1
    assert persisted_updates == 1
    assert last_target == target_ms
    assert store.pending_river_updates("SHAD_RUBIKA_TRAFFIC") == []
    assert store.comparison(3650)["candidate_state"][0]["river_updates"] == 1


def test_river_learns_batch_residual_not_already_corrected_prediction(tmp_path: Path, monkeypatch):
    import ai_engine.river_online as river_online
    from ai_engine.dual_worker import DualAIWorker

    monkeypatch.setattr(river_online, "_new_model", lambda: FakeOnlineModel())
    monkeypatch.setattr(DualAIWorker, "_impulses", staticmethod(lambda _rows: {}))
    output = tmp_path / "data" / "ai_engine"
    output.mkdir(parents=True)
    store = DualStateStore(output / "dual.sqlite")
    worker = DualAIWorker.__new__(DualAIWorker)
    worker.output = output
    worker.dual_state = store
    target = 1_800_000_120_000
    batch_log = math.log1p(100.0)
    correction = 0.06
    row = {
        "target_timestamp_ms": target, "forecast_origin_ms": target - 120_000,
        "expected_log": batch_log + correction,
        "q10_log": batch_log - 0.03, "q25_log": batch_log - 0.015,
        "q50_log": batch_log, "q75_log": batch_log + 0.015,
        "q90_log": batch_log + 0.03,
        "lower_50_log": batch_log - 0.04, "upper_50_log": batch_log + 0.04,
        "lower_80_log": batch_log - 0.06, "upper_80_log": batch_log + 0.06,
        "river_correction_log": correction, "features": {"f0": 0.5},
        "model_version": MODEL_VERSION,
    }
    store.insert_forecast("SHAD_RUBIKA_TRAFFIC", "lightgbm", row)
    actual = math.expm1(batch_log + 0.08)
    worker._settle_and_learn("SHAD_RUBIKA_TRAFFIC", [{"timestamp_ms": target, "value": actual}])
    model, updates, _ = river_online.load_model_state(
        output / "river_shad_rubika_traffic_lightgbm_v5.joblib")
    assert updates == 1
    assert model.mean == pytest.approx(0.08, abs=1e-8)


def test_legacy_river_schema_v2_reconciles_file_count_against_sqlite_acknowledgements(
    tmp_path: Path, monkeypatch,
):
    import joblib
    import ai_engine.river_online as river_online
    from ai_engine.dual_worker import DualAIWorker

    monkeypatch.setattr(river_online, "_new_model", lambda: FakeOnlineModel())
    monkeypatch.setattr(DualAIWorker, "_impulses", staticmethod(lambda _rows: {}))
    output = tmp_path / "data" / "ai_engine"
    output.mkdir(parents=True)
    store = DualStateStore(output / "dual.sqlite")
    worker = DualAIWorker.__new__(DualAIWorker)
    worker.output = output
    worker.dual_state = store

    target_ms = 1_800_000_120_000
    forecast = {
        "target_timestamp_ms": target_ms,
        "forecast_origin_ms": target_ms - 120_000,
        "expected_log": math.log1p(100.0),
        "q10_log": math.log1p(90.0), "q25_log": math.log1p(95.0),
        "q50_log": math.log1p(100.0), "q75_log": math.log1p(105.0),
        "q90_log": math.log1p(110.0),
        "lower_50_log": math.log1p(94.0), "upper_50_log": math.log1p(106.0),
        "lower_80_log": math.log1p(88.0), "upper_80_log": math.log1p(112.0),
        "river_correction_log": 0.0, "features": {"f0": 0.5},
        "model_version": MODEL_VERSION,
    }
    store.insert_forecast("SHAD_RUBIKA_TRAFFIC", "lightgbm", forecast)
    store.settle("SHAD_RUBIKA_TRAFFIC", [{"timestamp_ms": target_ms, "value": 110.0}])

    river_path = output / "river_shad_rubika_traffic_lightgbm_v5.joblib"
    legacy_model = FakeOnlineModel()
    legacy_model.rows = 1
    joblib.dump({"schema": 2, "model": legacy_model, "updates": 1}, river_path)

    updates, excluded, by_model, _settled = worker._settle_and_learn(
        "SHAD_RUBIKA_TRAFFIC", [{"timestamp_ms": target_ms, "value": 110.0}]
    )
    loaded, count, last_target = river_online.load_model_state(river_path)
    assert updates == 0
    assert excluded == 0
    assert by_model["lightgbm"] == 0
    assert loaded.rows == 1
    assert count == 1
    assert last_target == 0  # Reconciled legacy state without inventing a watermark.
    assert store.river_update_count("SHAD_RUBIKA_TRAFFIC", "lightgbm") == 1
    assert store.pending_river_updates("SHAD_RUBIKA_TRAFFIC") == []



def test_weekly_lag_is_available_when_full_week_context_is_loaded():
    ts, values, peer = synthetic_series(n=5_200)
    X, y, target_ts, _ = build_feature_rows(ts, values, ts, peer)
    # build_feature_rows starts at index 60; index 5040 is row 4980.
    weekly_lag_column = 27  # 4 calendar + 8 lag + 8 rolling + 6 delta + daily lag
    assert len(X) > 4_980
    assert np.isfinite(X[4_980, weekly_lag_column])
    assert target_ts[4_980] == ts[5_041]


def test_live_prediction_can_apply_online_calibration_padding(tmp_path: Path):
    ts, values, peer = synthetic_series()
    train_one_series("SHAD_RUBIKA_TRAFFIC", ts, values, ts, peer, tmp_path)
    features = live_feature_dict(ts[-5_200:], values[-5_200:], ts[-5_200:], peer[-5_200:])
    path = tmp_path / "shad_rubika_traffic_lightgbm_v4.joblib"
    base = predict_live(path, "lightgbm", features)
    calibrated = predict_live(path, "lightgbm", features, pad50_override=0.03, pad80_override=0.05)
    assert calibrated["lower_50_log"] <= base["lower_50_log"]
    assert calibrated["upper_50_log"] >= base["upper_50_log"]
    assert calibrated["lower_80_log"] <= base["lower_80_log"]
    assert calibrated["upper_80_log"] >= base["upper_80_log"]


def test_river_learning_reports_guard_and_preserves_exactly_once_exclusion(tmp_path: Path, monkeypatch):
    import ai_engine.dual_worker as dual_worker
    from ai_engine.dual_worker import DualAIWorker

    class FakeState:
        def __init__(self):
            self.acks = []

        def river_update_count(self, _sid, _model):
            return 0

        def mark_river_updated(self, sid, model, target, excluded):
            self.acks.append((sid, model, target, excluded))

    worker = object.__new__(DualAIWorker)
    worker.dual_state = FakeState()
    worker.output = tmp_path
    worker.online = tmp_path
    worker._recovering = set()
    worker._learn_errors = {}
    monkeypatch.setattr(dual_worker, "load_model_state", lambda _path: (FakeOnlineModel(), 0, 0))

    target = 1_800_000_120_000
    models = config.profile("SHAD_RUBIKA_TRAFFIC").tree_models
    pending = [{
        "model_key": model,
        "target_timestamp_ms": target,
        "forecast_origin_ms": target - 120_000,
        "one_step": True,
        "model_version": MODEL_VERSION,
    } for model in models]
    evidence = {
        target: {
            model: {"published": True, "classification": "REFERENCE_UNCERTAIN", "side": None}
            for model in models
        }
    }

    updates, excluded, by_model, settled = worker._settle_and_learn(
        "SHAD_RUBIKA_TRAFFIC", [], {}, evidence_by_time=evidence, pending=pending,
    )

    assert updates == 0
    assert excluded == len(models)
    assert all(by_model[model] == 0 and settled[model] == 1 for model in models)
    assert all(worker._learn_block_reasons[model] == {"uncertain_reference": 1} for model in models)
    assert len(worker.dual_state.acks) == len(models)
    assert all(ack[3] is True for ack in worker.dual_state.acks)


def test_guarded_series_gets_wider_validation_and_calibration_reserve():
    from ai_engine.dual_models import split_counts

    profile = config.profile("SHAD_RUBIKA_SESSIONS")
    n = 60_000
    _, guarded_reserved, guarded_holdout = split_counts(n, profile, guarded=True)
    _, normal_reserved, normal_holdout = split_counts(n, profile, guarded=False)

    assert guarded_reserved > normal_reserved
    assert guarded_reserved == n // 10
    assert guarded_holdout == normal_holdout
    assert n - guarded_reserved - guarded_holdout >= profile.min_train_rows


def test_guard_eligibility_mask_keeps_only_unblocked_and_confirmed_trend():
    from ai_engine.dual_models import _eligible_target_mask

    class FakeContext:
        blocked = {2, 3, 5}

        def label(self, timestamp, cutoff):
            return {
                2: "EXPECTED_TREND",
                3: "REFERENCE_UNCERTAIN",
                5: "SUSPECTED_SHOCK",
            }[timestamp]

    mask, labels = _eligible_target_mask(FakeContext(), np.asarray([1, 2, 3, 4, 5]), 5)

    assert mask.tolist() == [True, True, False, True, False]
    assert labels == {
        "EXPECTED_TREND": 1,
        "REFERENCE_UNCERTAIN": 1,
        "SUSPECTED_SHOCK": 1,
        "UNBLOCKED": 2,
    }


def test_guarded_training_defers_before_fitting_when_validation_is_not_eligible(tmp_path: Path, monkeypatch):
    import ai_engine.dual_models as dual_models
    import ai_engine.normal_context as normal_context
    from ai_engine.model import FEATURE_NAMES

    class FakeContext:
        def __init__(self):
            self.blocked = set()
            self.raw = {}

        def label(self, timestamp, cutoff):
            return "REFERENCE_UNCERTAIN"

    context = FakeContext()

    def fake_build_context(*args, **kwargs):
        return context

    def fake_build_feature_rows(*args, **kwargs):
        n = 5_000
        target_ts = np.arange(1_700_000_000_000, 1_700_000_000_000 + n * 120_000,
                              120_000, dtype=np.int64)
        context.blocked = set(int(t) for t in target_ts)
        X = np.zeros((n, len(FEATURE_NAMES)), dtype=np.float32)
        y = np.ones(n, dtype=np.float32)
        actual = np.ones(n, dtype=np.float64)
        return X, y, target_ts, actual

    monkeypatch.setattr(normal_context, "build_context", fake_build_context)
    monkeypatch.setattr(dual_models, "build_feature_rows", fake_build_feature_rows)
    monkeypatch.setattr(dual_models, "_fit_lightgbm", lambda *a, **k: pytest.fail("model fit must not start"))
    monkeypatch.setattr(dual_models, "_fit_catboost", lambda *a, **k: pytest.fail("model fit must not start"))

    timestamps = list(range(5_061))
    values = [1.0] * len(timestamps)
    with pytest.raises(ValueError, match="0/.*REFERENCE_UNCERTAIN"):
        train_one_series("SHAD_RUBIKA_SESSIONS", timestamps, values, timestamps, values, tmp_path)


def test_persistent_level_shift_keeps_incident_guard_but_recovers_frozen_weekly_reference():
    from ai_engine.normal_context import REFERENCE_TTL, build_context
    from ai_engine.weekly import WEEK

    step = 120_000
    start = 1_700_000_000_000
    pre_event_rows = 8 * (WEEK // step)
    post_event_rows = REFERENCE_TTL + 12
    x = np.arange(pre_event_rows + post_event_rows, dtype=np.int64)
    daily = np.sin((x % 720) / 720 * 2 * np.pi)
    values = 100_000_000 * (1.0 + 0.12 * daily)
    values[pre_event_rows:] *= 1.25
    timestamps = start + x * step

    context = build_context(timestamps.tolist(), values.tolist())
    latest = int(timestamps[-1])
    decision = context.decision(latest)
    reference = context.weekly(latest)

    assert decision.state == "POSSIBLE_INCIDENT"
    assert reference.source == "scaled_shape"
    assert reference.matches >= 3
    assert reference.confidence >= 0.4
    assert np.expm1(reference.expected) < values[-1] / 1.15
    guard = context.describe(latest)
    assert guard["event_reference_available"] is True
    assert guard["event_reference_source"] == "scaled_shape"
    assert guard["guard_state"] == "POSSIBLE_INCIDENT"
