from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from collector_v4.baseline_source import ROOT, load_v4_registry, latest_eligible_timestamp_ms, read_graph_points
from ai_engine.model import train_series
from ai_engine.state import AIStateStore

from ai_engine.contracts import SERIES as SERIES, SHAD_SERIES


def canonical_rows(graph: dict, days: int, root: Path, *, bounded_read: bool = False) -> list[dict]:
    lower_ms = None
    upper_ms = None
    if bounded_read:
        latest = latest_eligible_timestamp_ms(graph, project_root=root)
        if latest is None:
            return []
        upper_ms = int(latest)
        lower_ms = upper_ms - int(days) * 86_400_000
    rows, _audit = read_graph_points(
        graph, project_root=root, lower_ms=lower_ms, upper_ms=upper_ms,
    )
    if rows and not bounded_read:
        cutoff = max(int(r["timestamp_ms"]) for r in rows) - days * 86_400_000
        rows = [r for r in rows if int(r["timestamp_ms"]) >= cutoff]
    from collector_v4.grid import canonical_rows_by_time, live_rows
    if graph.get("max_sample_gap_seconds"):
        return live_rows(rows, int(time.time()*1000))
    return canonical_rows_by_time(rows, model_time=True)


def train_all(days: int = 100, root: Path = ROOT) -> dict:
    registry = load_v4_registry(root)
    if missing := set(SHAD_SERIES) - registry.keys():
        raise RuntimeError(f"Collector V4 registry is missing: {sorted(missing)}")
    data = {sid: canonical_rows(registry[sid], days, root, bounded_read=True) for sid in SHAD_SERIES}
    output = root / "data" / "ai_engine"
    state = AIStateStore(output / "ai_state_v3.sqlite")
    results = []
    for sid in SHAD_SERIES:
        own = data[sid]
        if not own:
            raise RuntimeError(f"{sid}: no eligible Collector V4 points found")
        meta, holdout = train_series(
            [int(r["timestamp_ms"]) for r in own], [float(r["value"]) for r in own],
            output, sid,
            [], [],
        )
        inserted = state.insert_forecasts(sid, holdout)
        now_ms = int(time.time() * 1000)
        state.set_model_state(sid, trained_at_ms=now_ms, last_processed_slot_ms=int(own[-1]["timestamp_ms"]), clear_drift=True)
        meta["holdout_forecasts_persisted"] = inserted
        meta["source_rows"] = len(own)
        results.append(meta)
    report = {
        "engine": "Shad/Rubika AI Engine",
        "engine_version": 3,
        "status": "shadow_ready",
        "source": "collector_v4_hot_cold_sqlite_read_only",
        "training_window_days": days,
        "trained_at_ms": int(time.time() * 1000),
        "results": results,
        "state": state.status(),
    }
    output.mkdir(parents=True, exist_ok=True)
    temp = output / "training_report.json.tmp"
    temp.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False, default=str), encoding="utf-8")
    temp.replace(output / "training_report.json")
    return report


def main():
    parser = argparse.ArgumentParser(description="Train isolated Shad/Rubika AI models from Collector V4 SQLite")
    parser.add_argument("--days", type=int, default=100)
    parser.add_argument("--root", default=str(ROOT))
    args = parser.parse_args()
    if not 30 <= args.days <= 365:
        parser.error("--days must be between 30 and 365")
    print(json.dumps(train_all(args.days, Path(args.root).resolve()), indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
