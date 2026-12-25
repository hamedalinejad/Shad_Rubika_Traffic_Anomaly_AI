#!/usr/bin/env python3
"""Read-only Formula V3 Sessions drift replay across Level profiles.

Reads Collector V4 Hot/Cold SQLite through the same snapshot reader as Live.
It does not modify Collector data, baseline artifacts, or the live cache.
Writes a CSV of per-point model internals and a JSON comparison report.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "web-dashboard"))

from collector_v4.baseline_source import load_v4_registry, read_graph_points
from dashboard_api.web_dashboard_live_formula_v3 import _normalise_observations
from src.baseline_v3_model import build_formula_v3_walk_forward

GRID_MS = 120_000
DAY_MS = 86_400_000
HISTORY_MS = 84 * DAY_MS
DEFAULT_SERIES = "SHAD_RUBIKA_SESSIONS"

PROFILES = [
    ("CURRENT_24H_2H", 24.0, 2.0, 180),
    ("6H_30M", 6.0, 0.5, 90),
    ("3H_15M", 3.0, 0.25, 45),
    ("1_5H_15M", 1.5, 0.25, 20),
    ("1H_15M", 1.0, 0.25, 12),
]


def finite(value):
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def metrics_on_rows(frame):
    selected = frame[frame["status"].eq("READY")].copy()
    if selected.empty:
        return {"ready": 0}
    actual = selected["value_raw"].to_numpy(dtype=float)
    expected = selected["expected"].to_numpy(dtype=float)
    error = expected - actual
    denominator = float(abs(actual).sum())
    return {
        "ready": int(len(selected)),
        "wape_pct": round(float(abs(error).sum() / denominator * 100), 3) if denominator else None,
        "bias_expected_minus_actual_pct": round(float(error.sum() / denominator * 100), 3) if denominator else None,
        "inside_50_pct": round(float(((actual >= selected["lower_50"]) & (actual <= selected["upper_50"])).mean() * 100), 2),
        "inside_80_pct": round(float(((actual >= selected["lower_80"]) & (actual <= selected["upper_80"])).mean() * 100), 2),
        "median_z": round(float(selected["z"].median()), 3),
        "p95_abs_z": round(float(selected["z"].abs().quantile(0.95)), 3),
        "outside_80_above": int((actual > selected["upper_80"]).sum()),
        "outside_80_below": int((actual < selected["lower_80"]).sum()),
        "median_level_samples": round(float(selected["level_sample_count"].median()), 1),
        "median_level_log": round(float(selected["level"].median()), 5),
        "median_sigma_log": round(float(selected["sigma"].median()), 5),
        "level_acceptance_pct": round(float(selected["clean_residual"].notna().mean() * 100), 2),
    }


def metrics(frame, hours):
    cutoff = int(frame["timestamp_ms"].max()) - int(hours * 3_600_000)
    return metrics_on_rows(frame[frame["timestamp_ms"] > cutoff])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series-id", default=DEFAULT_SERIES)
    parser.add_argument("--hours", type=float, default=6.0)
    parser.add_argument("--output-dir", default="reports/sessions_drift_replay")
    args = parser.parse_args()

    config_path = ROOT / "config" / "baseline.json"
    baseline_cfg = json.loads(config_path.read_text(encoding="utf-8-sig"))
    formula_cfg = dict(((baseline_cfg.get("algorithm") or {}).get("formula_v3") or {}))
    if formula_cfg.get("enabled") is not True:
        raise SystemExit("Formula V3 is disabled in config/baseline.json")

    registry = load_v4_registry(ROOT)
    graph = registry.get(args.series_id)
    if not graph:
        raise SystemExit(f"{args.series_id} is not registered in Collector V4 registry.")

    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    rows, audit = read_graph_points(
        graph, project_root=ROOT,
        lower_ms=now_ms - HISTORY_MS - int(args.hours * 3_600_000),
        upper_ms=now_ms,
        now_ms=now_ms,
    )
    if not rows:
        raise SystemExit("No eligible Collector V4 observations found in the 84-day window.")

    model_rows = [
        {
            "source_ts": int(row["timestamp_ms"]),
            "raw_value": row["value"],
            "grid_status": row.get("source_quality") or "unknown",
        }
        for row in rows
    ]
    prepared = _normalise_observations(model_rows)
    if prepared.empty:
        raise SystemExit("No model-eligible canonical two-minute observations found.")

    latest_ms = int(prepared["baseline_slot_timestamp_ms"].max())
    prepared["series_id"] = args.series_id
    output_dir = ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    all_outputs = []
    summary = {
        "series_id": args.series_id,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "latest_slot_utc": datetime.fromtimestamp(latest_ms / 1000, timezone.utc).isoformat(),
        "history_rows_raw_eligible": len(rows),
        "history_rows_model_eligible": len(prepared),
        "collector_audit": audit,
        "requested_analysis_hours": args.hours,
        "profiles": {},
    }

    for profile_name, window_hours, exclusion_hours, min_samples in PROFILES:
        cfg = dict(formula_cfg)
        overrides = dict(cfg.get("series_overrides") or {})
        overrides[args.series_id] = {
            "level_window_hours": window_hours,
            "level_exclusion_hours": exclusion_hours,
            "minimum_level_samples": min_samples,
        }
        cfg["series_overrides"] = overrides
        model, metadata = build_formula_v3_walk_forward(prepared, config=cfg)
        model = model.copy()
        model["value_raw"] = model["value_raw"] if "value_raw" in model else prepared["value"].to_numpy(dtype=float)
        model["profile"] = profile_name
        cutoff = latest_ms - int(args.hours * 3_600_000)
        recent = model[model["timestamp_ms"] > cutoff].copy()
        if recent.empty:
            summary["profiles"][profile_name] = {"error": "No rows in requested recent window"}
            continue
        summary["profiles"][profile_name] = {
            "parameters": {
                "level_window_hours": window_hours,
                "level_exclusion_hours": exclusion_hours,
                "minimum_level_samples": min_samples,
            },
            "metrics": metrics(model, args.hours),
            "model_diagnostics": metadata.get("diagnostics", {}),
            "time_slices": [],
        }
        # Three equal slices expose whether bias grows progressively during the run.
        slice_ms = int(args.hours * 3_600_000 / 3)
        for index in range(3):
            start = latest_ms - int(args.hours * 3_600_000) + index * slice_ms
            end = start + slice_ms
            piece = model[(model["timestamp_ms"] > start) & (model["timestamp_ms"] <= end)]
            summary["profiles"][profile_name]["time_slices"].append({
                "slice": index + 1,
                "start_utc": datetime.fromtimestamp(start / 1000, timezone.utc).isoformat(),
                "end_utc": datetime.fromtimestamp(end / 1000, timezone.utc).isoformat(),
                "metrics": metrics_on_rows(piece),
            })
        # The model frame already contains the profile column (assigned above).
        # Inserting it again raises ValueError on current pandas versions.
        all_outputs.append(recent)

    import pandas as pd
    combined = pd.concat(all_outputs, ignore_index=True) if all_outputs else pd.DataFrame()
    csv_path = output_dir / f"sessions_drift_replay_{stamp}.csv"
    json_path = output_dir / f"sessions_drift_replay_{stamp}.json"
    combined.to_csv(csv_path, index=False, encoding="utf-8-sig")
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("READ-ONLY SOURCE: Collector V4 Hot/Cold SQLite")
    print(f"Series: {args.series_id}")
    print(f"Latest slot UTC: {summary['latest_slot_utc']}")
    print(f"Eligible raw/model rows: {len(rows):,} / {len(prepared):,}")
    print(f"CSV: {csv_path}")
    print(f"JSON: {json_path}")
    print("\nPROFILE COMPARISON (same observations, same Base/Sigma/calibration policy)")
    for name, result in summary["profiles"].items():
        m = result.get("metrics", {})
        print(
            f"{name:14s} READY={m.get('ready', 0):4} "
            f"WAPE={m.get('wape_pct')}% Bias={m.get('bias_expected_minus_actual_pct')}% "
            f"50%={m.get('inside_50_pct')}% 80%={m.get('inside_80_pct')}% "
            f"Zmed={m.get('median_z')} Level={m.get('median_level_log')} "
            f"LevelN={m.get('median_level_samples')} Accept={m.get('level_acceptance_pct')}%"
        )


if __name__ == "__main__":
    main()
