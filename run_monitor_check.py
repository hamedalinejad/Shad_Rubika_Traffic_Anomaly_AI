"""Walk-forward measurements for real V4 history, or a deterministic offline example.

Usage: python run_monitor_check.py [--example] [--days 7] [--weeks-back 0]
Reads local history only. No Grafana requests, training, or database inserts.
"""
import argparse
from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo

from ai_engine.network_bands import Settings, analyse, episodes, history_start, metrics
from collector_v4.baseline_source import load_v4_registry, latest_eligible_timestamp_ms, read_graph_points
from collector_v4.grid import DAY_MS, STEP_MS, TOLERANCE_MS, canonical_slot, due_slot

ROOT = Path(__file__).resolve().parent


def summary(points):
    observations = [p for p in points if not p["step"]]
    events = episodes(observations)
    result = metrics(observations)
    result["excursions"] = len(events)
    result["multi_slot"] = sum(e["count"] >= 2 for e in events)
    result["sustained"] = sum(e["kind"] == "sustained" for e in events)
    result["by_local_day"] = {}
    tz = ZoneInfo("Asia/Tehran")
    days = {}
    for p in observations:
        key = datetime.fromtimestamp(p["t"] / 1000, tz).strftime("%Y-%m-%d %a")
        days.setdefault(key, []).append(p)
    for key, group in days.items():
        result["by_local_day"][key] = metrics(group)
    return result


def check(example: bool, days: int, weeks_back: int, root=ROOT):
    cfg = Settings.load(root)
    registry = load_v4_registry(root)
    raw = json.loads((root / "collector_v4/registry.json").read_text(encoding="utf-8-sig"))
    lag = int(raw.get("expected_source_lag_seconds", 300))
    result = {"source": "synthetic" if example else "Collector V4 local snapshot",
              "target_coverage_pct": cfg.target_coverage * 100, "days": days, "series": {}}
    for sid, graph in registry.items():
        try:
            if example:
                from ai_engine.monitor_example import generate, EXAMPLE_END
                end = EXAMPLE_END
                rows = generate(sid)
            else:
                now = int(datetime.now().timestamp() * 1000)
                latest = latest_eligible_timestamp_ms(graph, project_root=root, now_ms=now)
                if not latest:
                    raise ValueError("No eligible local source samples")
                end = min(due_slot(now, lag), canonical_slot(latest)[0]) - weeks_back * 7 * DAY_MS
                rows, _ = read_graph_points(graph, project_root=root,
                                            lower_ms=history_start(end, cfg)-TOLERANCE_MS,
                                            upper_ms=end + TOLERANCE_MS, now_ms=now)
            points = analyse(rows, end, cfg, days=days, forecast=False)
            if not any(p["value"] is not None for p in points):
                raise ValueError("No eligible data in selected window")
            report = summary(points)
            report["end_ms"] = end
            if example:
                nominal = analyse(generate(sid, shocks=False), end, cfg, days=days, forecast=False)
                report["without_injected_events"] = metrics(nominal)
                report["injected_events"] = [
                    e for e in episodes(points) if (end-e["start"])//STEP_MS in (229, 169, 85, 36, 2)
                ]
            result["series"][sid] = report
        except (ValueError, RuntimeError, OSError) as exc:
            result["series"][sid] = {"error": str(exc)}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--example", action="store_true")
    parser.add_argument("--days", type=int, choices=range(1, 8), default=7)
    parser.add_argument("--weeks-back", type=int, choices=range(53), default=0)
    args = parser.parse_args()
    if args.example and args.weeks_back:
        parser.error("--weeks-back applies only to local data")
    result = check(args.example, args.days, args.weeks_back)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
    raise SystemExit(int(any("error" in s for s in result["series"].values())))
