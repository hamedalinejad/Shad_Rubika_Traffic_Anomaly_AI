from __future__ import annotations

import json
from pathlib import Path

import joblib
import pytest

from ai_engine.dual_models import FEATURE_VERSION, MODEL_VERSION
from ai_engine.train_shadow import SERIES
import ai_engine.dual_train as dual_train


def _rows(count: int = 120):
    start = 1_800_000_000_000
    return [
        {"timestamp_ms": start + index * 120_000, "value": 1000.0 + index,
         "baseline_slot_timestamp_ms": start + index * 120_000}
        for index in range(count)
    ]


def _fake_trainer(output: Path, sid: str, generation: str):
    model_meta = {}
    for key in ("lightgbm", "catboost"):
        filename = f"{sid.lower()}_{key}_v4.joblib"
        joblib.dump({
            "series_id": sid,
            "model_key": key,
            "model_generation_id": generation,
            "model_version": MODEL_VERSION,
            "feature_version": FEATURE_VERSION,
            "models": {"test": True},
        }, output / filename)
        model_meta[key] = {
            "model_file": filename,
            "holdout_start_timestamp_ms": 1_800_000_000_000,
            "holdout_end_timestamp_ms": 1_800_001_000_000,
            "metrics": {"mean_pinball_loss": 0.1},
        }
    return {
        "series_id": sid,
        "status": "ready",
        "model_version": MODEL_VERSION,
        "feature_version": FEATURE_VERSION,
        "trained_at_ms": 1_800_000_000_000,
        "winner_by_selection_pinball": "lightgbm",
        "winner_by_holdout_pinball": "lightgbm",
        "models": model_meta,
        "_holdout_predictions": {"lightgbm": [], "catboost": []},
    }


def test_training_publishes_complete_immutable_generation_and_preserves_old_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(dual_train, "load_v4_registry", lambda _root: {sid: {} for sid in SERIES})
    monkeypatch.setattr(dual_train, "canonical_rows", lambda *_args, **_kwargs: _rows())

    def trainer(sid, _ts, _values, _peer_ts, _peer_values, output, **kwargs):
        return _fake_trainer(output, sid, kwargs["model_generation_id"])

    monkeypatch.setattr(dual_train, "train_one_series", trainer)
    first_report = dual_train.train_all(100, tmp_path)
    first_generation = first_report["model_generation_id"]
    first_generation_dir = tmp_path / "data" / "ai_engine" / "generations" / first_generation

    assert first_generation_dir.is_dir()
    assert len(list(first_generation_dir.glob("*.joblib"))) == 4
    for series in first_report["series"]:
        for key in ("lightgbm", "catboost"):
            relative = series["models"][key]["model_file"]
            assert (tmp_path / "data" / "ai_engine" / relative).is_file()
            assert series["models"][key]["model_generation_id"] == first_generation

    report_path = tmp_path / "data" / "ai_engine" / "dual_training_report.json"
    previous_report_bytes = report_path.read_bytes()

    call_count = {"value": 0}

    def failing_trainer(sid, _ts, _values, _peer_ts, _peer_values, output, **kwargs):
        call_count["value"] += 1
        if call_count["value"] == 2:
            raise RuntimeError("simulated second-series training failure")
        return _fake_trainer(output, sid, kwargs["model_generation_id"])

    monkeypatch.setattr(dual_train, "train_one_series", failing_trainer)
    with pytest.raises(RuntimeError, match="second-series training failure"):
        dual_train.train_all(100, tmp_path)

    assert report_path.read_bytes() == previous_report_bytes
    assert first_generation_dir.is_dir()
    persisted_report = json.loads(report_path.read_text(encoding="utf-8"))
    assert persisted_report["model_generation_id"] == first_generation
