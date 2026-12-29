from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from collector_v4.baseline_source import ROOT, load_v4_registry
from ai_engine.model import FEATURE_VERSION, MODEL_VERSION, STEP_MS, predict_next
from ai_engine.state import AIStateStore
from ai_engine.train_shadow import canonical_rows, train_all
from ai_engine.contracts import SHAD_SERIES as SERIES
from src.session_spike import compute_short_term_impulse_signal


class AIWorker:
    def __init__(self, root: Path = ROOT, days: int = 100, retrain_hours: float = 24.0):
        self.root = Path(root).resolve()
        self.days = int(days)
        self.retrain_ms = int(retrain_hours * 3_600_000)
        self.output = self.root / "data" / "ai_engine"
        self.state = AIStateStore(self.output / "ai_state_v3.sqlite")
        self.registry = load_v4_registry(self.root)

    def _load(self) -> dict[str, list[dict[str, Any]]]:
        # Read only the recent 44-day window needed for 42-day features + a safety margin.
        # Full history is scanned only during scheduled training, never every 2 minutes.
        return {sid: canonical_rows(self.registry[sid], 44, self.root, bounded_read=True) for sid in SERIES}

    def _settle(self, sid: str, rows: list[dict[str, Any]]) -> tuple[int, int]:
        forecasts = self.state.settle_many(sid, rows)
        if not forecasts:
            return 0, 0
        impulse = compute_short_term_impulse_signal(
            [int(row["timestamp_ms"]) for row in rows],
            [float(row["value"]) for row in rows],
        )
        impulse_by_slot = {
            int(row["timestamp_ms"]): bool(impulse["spike_detected"][index])
            for index, row in enumerate(rows)
        }
        excluded = 0
        for forecast in forecasts:
            slot = int(forecast["target_timestamp_ms"])
            actual_log = math.log1p(max(float(forecast["actual"]), 0.0))
            residual = actual_log - float(forecast["expected_log"])
            width = max((float(forecast["upper_80_log"]) - float(forecast["lower_80_log"])) / 2.563, 0.015)
            settled_z = residual / width
            self.state.update_settled_z(sid, slot, settled_z)
            if impulse_by_slot.get(slot, False):
                self.state.mark_calibration_excluded(sid, slot)
                self.state.record_event(sid, slot, "impulse_excluded_from_learning", {"model_z": settled_z})
                excluded += 1
            else:
                self.state.update_error_state(sid, slot, abs(residual))
        return len(forecasts), excluded

    def _model_needs_training(self, sid: str) -> bool:
        meta_path = self.output / f"{sid.lower()}_v3.json"
        model_path = self.output / f"{sid.lower()}_v3.joblib"
        if not meta_path.is_file() or not model_path.is_file():
            return True
        try:
            if json.loads(meta_path.read_text(encoding="utf-8")).get("feature_version") != FEATURE_VERSION:
                return True
        except (OSError, ValueError):
            return True
        status = self.state.status()
        model_state = next((r for r in status["models"] if r["series_id"] == sid), {})
        trained = int(model_state.get("trained_at_ms") or 0)
        drift = bool(model_state.get("drift_detected"))
        return drift or int(time.time()*1000) - trained >= self.retrain_ms

    def cycle(self) -> dict[str, Any]:
        self.output.mkdir(parents=True, exist_ok=True)
        data = self._load()
        summary: dict[str, Any] = {"timestamp_ms": int(time.time()*1000), "series": {}}
        trained_this_cycle: set[str] = set()
        for sid in SERIES:
            own = data[sid]
            if not own:
                summary["series"][sid] = {"status": "no_data"}
                continue
            settled, impulse_excluded = self._settle(sid, own)
            if self._model_needs_training(sid):
                train_all(self.days, self.root)
                trained_this_cycle.update(SERIES)
            trained = sid in trained_this_cycle
            own = data[sid]
            model_path = self.output / f"{sid.lower()}_v3.joblib"
            meta_path = self.output / f"{sid.lower()}_v3.json"
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            pad50, pad80, residual_n = self.state.calibration_pads(sid, float(meta.get("pad50_log", 0)), float(meta.get("pad80_log", 0)))
            own_ts = [int(r["timestamp_ms"]) for r in own]
            own_values = [float(r["value"]) for r in own]
            peer_ts, peer_values = [], []
            latest = own_ts[-1]
            fresh = int(time.time()*1000) - latest <= 10 * 60_000
            forecast_inserted = 0
            if fresh:
                forecast = predict_next(model_path, own_ts, own_values, peer_ts, peer_values, pad50, pad80)
                if forecast:
                    forecast_row = {
                        "target_timestamp_ms": latest + STEP_MS,
                        "forecast_origin_ms": latest,
                        "expected_log": math.log1p(forecast["expected"]),
                        "lower_50_log": math.log1p(forecast["lower_50"]),
                        "upper_50_log": math.log1p(forecast["upper_50"]),
                        "lower_80_log": math.log1p(forecast["lower_80"]),
                        "upper_80_log": math.log1p(forecast["upper_80"]),
                        "model_z": None,
                        "actual": None,
                        "model_version": MODEL_VERSION,
                    }
                    forecast_inserted = self.state.insert_forecasts(sid, [forecast_row])
            self.state.set_model_state(sid, last_processed_slot_ms=latest)
            impulse = compute_short_term_impulse_signal(own_ts[-200:], own_values[-200:])
            summary["series"][sid] = {
                "status": "ready" if fresh else "source_stale",
                "rows": len(own), "latest_timestamp_ms": latest,
                "settled_forecasts": settled, "new_forecasts": forecast_inserted,
                "impulse_samples_excluded_from_learning": impulse_excluded,
                "trained": trained, "online_calibration_samples": residual_n,
                "impulse_latest": float(impulse["spike_score"][-1]) if len(own_ts) and np.isfinite(impulse["spike_score"][-1]) else None,
                "impulse_detected": bool(impulse["spike_detected"][-1]) if len(own_ts) else False,
            }
        temp = self.output / "worker_status.json.tmp"
        temp.write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        temp.replace(self.output / "worker_status.json")
        return summary


def main():
    parser = argparse.ArgumentParser(description="Run the independent Shad/Rubika AI shadow worker")
    parser.add_argument("--days", type=int, default=100)
    parser.add_argument("--interval", type=int, default=120)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--root", default=str(ROOT))
    args = parser.parse_args()
    worker = AIWorker(Path(args.root), args.days)
    print("Shad/Rubika AI Worker · Shadow mode · Collector V4 read-only")
    while True:
        try:
            result = worker.cycle()
            print(json.dumps(result, ensure_ascii=False, allow_nan=False))
        except KeyboardInterrupt:
            break
        except Exception as exc:
            print(json.dumps({"status": "error", "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False))
        if args.once:
            break
        time.sleep(max(30, args.interval))


if __name__ == "__main__":
    main()
