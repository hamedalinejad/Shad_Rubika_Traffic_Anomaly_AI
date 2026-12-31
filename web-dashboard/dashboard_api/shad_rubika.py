from __future__ import annotations

import json
import math
import re
import time
from datetime import datetime, timezone
from typing import Any

from collector_v4.baseline_source import ROOT, load_v4_registry, latest_eligible_timestamp_ms, read_graph_points
from graph_identity import graph_name_for
from system_log import log_event

from ai_engine.contracts import SHAD_SERIES as SERIES, graph_name_for_series
DAY_MS = 86_400_000
GRID_MS = 120_000


def _dashboard_asset() -> dict[str, Any]:
    path = ROOT / "Other-Data" / "grafana-rubika.json"
    if not path.is_file():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
        return value if isinstance(value, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _canonical(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    from collector_v4.grid import canonical_rows_by_time
    return canonical_rows_by_time(rows, model_time=False)


def _panel_map(dashboard: dict[str, Any], by_item: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    panels: list[dict[str, Any]] = []
    elements = ((dashboard.get("spec") or {}).get("elements") or {})
    for key, wrapper in elements.items() if isinstance(elements, dict) else []:
        spec = (wrapper or {}).get("spec") or {}
        queries = (((spec.get("data") or {}).get("spec") or {}).get("queries") or [])
        series = []
        for query_wrapper in queries:
            query_spec = (query_wrapper or {}).get("spec") or {}
            query = query_spec.get("query") or {}
            sql = str((query.get("spec") or {}).get("rawSql") or "")
            match = re.search(r"\bitemid\s*=\s*['\"]?(\d+)['\"]?", sql, re.I)
            if not match:
                continue
            itemid = match.group(1)
            graph = by_item.get(itemid)
            if not graph:
                continue
            graph_name = graph_name_for(graph)
            series.append({"series_id": graph["series_id"], "graph_name": graph_name,
                           "display_name": graph.get("display_name") or graph_name,
                           "itemid": itemid, "label": graph_name})
        if not series:
            continue
        try:
            panel_id = int(spec.get("id"))
        except (TypeError, ValueError):
            found = re.search(r"panel-(\d+)", str(key))
            panel_id = int(found.group(1)) if found else len(panels) + 1
        viz = spec.get("vizConfig") if isinstance(spec.get("vizConfig"), dict) else {}
        panels.append({"panel_id": panel_id, "title": str(spec.get("title") or "Shad / Rubika"),
                       "viz_type": str(viz.get("group") or "timeseries"), "series": series})
    if not panels:
        traffic_graph = by_item.get("771910") or {}
        sessions_graph = by_item.get("771818") or {}
        traffic_name = graph_name_for(traffic_graph) if traffic_graph else "shad-rubika-traffic"
        sessions_name = graph_name_for(sessions_graph) if sessions_graph else "shad-rubika-sessions"
        panels = [
            {"panel_id": 1, "title": traffic_name, "viz_type": "timeseries",
             "series": [{"series_id": "SHAD_RUBIKA_TRAFFIC", "graph_name": traffic_name,
                         "itemid": by_item.get("771910", {}).get("itemid", "771910"), "label": traffic_name}]},
            {"panel_id": 2, "title": sessions_name, "viz_type": "timeseries",
             "series": [{"series_id": "SHAD_RUBIKA_SESSIONS", "graph_name": sessions_name,
                         "itemid": by_item.get("771818", {}).get("itemid", "771818"), "label": sessions_name}]},
        ]
    return sorted(panels, key=lambda row: row["panel_id"])


def api_source_dashboard(source: str, limit: int = 180, from_ms: int | None = None, to_ms: int | None = None,
                         *, follow_latest: bool = False, window_hours: float = 24.0) -> dict[str, Any]:
    if source not in {"shad-rubika", "shad", "rubika"}:
        try:
            log_event("display_rejected", source="dashboard_display", level="warning",
                      message=f"Unsupported dashboard source: {source}")
        except Exception:
            pass
        return {"status": "unavailable", "error": "Only Shad/Rubika is supported in this release.", "panels": []}
    return _dashboard(SERIES, "Shad / Rubika", limit, from_ms, to_ms, follow_latest, window_hours)


def _dashboard(series_ids, title, limit, from_ms, to_ms, follow_latest, window_hours):
    try:
        limit = max(1, min(int(limit), 10_000))
        now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
        registry = load_v4_registry(ROOT)
        if missing := set(series_ids) - set(registry):
            raise RuntimeError(f"Collector V4 registry missing: {sorted(missing)}")
        latest_by_series = {sid: latest_eligible_timestamp_ms(registry[sid], project_root=ROOT, now_ms=now_ms) for sid in series_ids}
        latest_values = [v for v in latest_by_series.values() if isinstance(v, int) and v > 0]
        latest = max(latest_values) if latest_values else None
        if follow_latest:
            if from_ms is not None or to_ms is not None:
                raise ValueError("follow_latest cannot be combined with from_ms/to_ms")
            if not math.isfinite(float(window_hours)) or not 0.25 <= float(window_hours) <= 168:
                raise ValueError("window_hours must be between 0.25 and 168")
            to_ms = latest if latest else now_ms
            from_ms = int(to_ms - float(window_hours) * 3_600_000)
        else:
            from_ms = int(from_ms if from_ms is not None else now_ms - DAY_MS)
            to_ms = int(to_ms if to_ms is not None else now_ms)
        if from_ms <= 0 or to_ms <= from_ms or to_ms > now_ms + 120_000:
            raise ValueError("Invalid dashboard time range")
        if to_ms - from_ms > 7 * 86_400_000:
            raise ValueError("Chart window cannot exceed seven days")
        previous_by_series = {sid: latest_eligible_timestamp_ms(registry[sid], project_root=ROOT, now_ms=now_ms, before_ms=int(from_ms)) for sid in series_ids}
        previous_candidates = [v for v in previous_by_series.values() if isinstance(v, int) and v > 0]
        previous_latest = max(previous_candidates) if previous_candidates else None
    except Exception as exc:
        try:
            log_event("display_error", graph_names=[graph_name_for(registry[sid]) for sid in series_ids if sid in registry]
                      if "registry" in locals() else None,
                      series_ids=list(series_ids), source="dashboard_display", level="error",
                      message=f"{title}: {type(exc).__name__}: {exc}",
                      from_ms=from_ms, to_ms=to_ms, follow_latest=bool(follow_latest))
        except Exception:
            pass
        return {"status": "error", "error": f"{type(exc).__name__}: {exc}", "panels": []}

    series_results: dict[str, dict[str, Any]] = {}
    display_started = time.monotonic()
    for sid in series_ids:
        graph = registry[sid]
        graph_name = graph_name_for(graph)
        display_name = str(graph.get("display_name") or graph_name)
        try:
            rows, audit = read_graph_points(graph, project_root=ROOT, lower_ms=from_ms, upper_ms=to_ms, now_ms=now_ms)
            canonical = rows if graph.get("max_sample_gap_seconds") else _canonical(rows)
            points = [{
                "timestamp_ms": int(r["timestamp_ms"]),
                "model_interval_closed": not graph.get("max_sample_gap_seconds") or
                                         r["baseline_slot_timestamp_ms"] <= now_ms,
                "baseline_slot_timestamp_ms": int(r.get("baseline_slot_timestamp_ms") or r["timestamp_ms"]),
                "baseline_slot_offset_ms": int(r.get("baseline_slot_offset_ms") or 0),
                "value": float(r["value"]),
                "grid_status": str(r.get("source_quality") or "unknown"),
                "source_lag_seconds": r.get("source_lag_seconds"),
            } for r in canonical]
            series_results[sid] = {
                "series_id": sid, "graph_name": graph_name, "display_name": display_name,
                "itemid": str(graph.get("itemid") or ""),
                "label": graph_name, "enabled": True,
                "max_sample_gap_seconds": graph.get("max_sample_gap_seconds"),
                "status": "ready" if points else "no_data",
                "reason": None if points else "No eligible Collector V4 points in the selected window.",
                "source": "collector_v4_hot_cold_sqlite", "semantic": graph.get("semantic"),
                "unit": graph.get("unit"), "points": points, "source_audit": audit,
            }
        except Exception as exc:
            series_results[sid] = {"series_id": sid, "graph_name": graph_name, "display_name": display_name,
                "itemid": str(graph.get("itemid") or ""),
                "label": graph_name, "enabled": True, "status": "source_unavailable",
                "reason": f"{type(exc).__name__}: {exc}", "source": "collector_v4_hot_cold_sqlite",
                "semantic": graph.get("semantic"), "unit": graph.get("unit"), "points": []}
    display_duration_ms = round((time.monotonic() - display_started) * 1000, 2)
    for sid, item in series_results.items():
        try:
            log_event(
                "display", graph_name=item.get("graph_name"), series_id=sid,
                source="dashboard_display", level="info" if item.get("status") == "ready" else "warning",
                message=f"{title}: {item.get('status')}",
                status=item.get("status"), point_count=len(item.get("points") or []),
                from_ms=from_ms, to_ms=to_ms, follow_latest=bool(follow_latest),
                window_hours=float(window_hours), duration_ms=display_duration_ms,
                max_sample_gap_seconds=item.get("max_sample_gap_seconds"),
                reason=item.get("reason"),
            )
        except Exception:
            pass

    if series_ids == SERIES:
        by_item = {str(registry[sid]["itemid"]): registry[sid] for sid in series_ids}
        panels = _panel_map(_dashboard_asset(), by_item)
    else:
        panels = [{"panel_id": i, "title": graph_name_for(registry[sid]), "viz_type": "timeseries",
                   "series": [{"series_id": sid, "graph_name": graph_name_for(registry[sid]),
                               "label": graph_name_for(registry[sid])}]}
                  for i, sid in enumerate(series_ids, 1)]
    output_panels = []
    for panel in panels:
        entries = []
        for item in panel["series"]:
            sid = item["series_id"]
            entries.append({**series_results[sid], "label": item.get("label") or series_results[sid]["label"]})
        output_panels.append({**panel, "series": entries})
    ready = sum(1 for item in series_results.values() if item["status"] == "ready")
    return {
        "status": "ok", "dashboard_title": title, "dashboard_name": "collector-v4-native",
        "panel_count": len(output_panels), "raw_query_count": len(series_ids),
        "unique_series_count": len(series_ids), "registry_series_count": len(series_ids),
        "graph_names": {sid: graph_name_for(registry[sid]) for sid in series_ids},
        "ready_series_count": ready, "point_limit_per_series": limit,
        "data_source": "collector_v4_hot_cold_sqlite",
        "time_window": {"from_ms": from_ms, "to_ms": to_ms, "duration_ms": to_ms-from_ms,
                        "follow_latest": bool(follow_latest), "anchor_timestamp_ms": latest if follow_latest else None,
                        "latest_data_timestamp_ms": latest, "latest_data_by_series": latest_by_series,
                        "latest_data_errors": {}, "previous_data_timestamp_ms": previous_latest,
                        "previous_data_by_series": previous_by_series},
        "panels": output_panels,
    }


def _downsample(points: list[dict[str, Any]], maximum_points: int = 1800) -> list[dict[str, Any]]:
    maximum = max(4, min(int(maximum_points), 5000))
    if len(points) <= maximum:
        return points
    buckets = max(1, (maximum - 2) // 2)
    selected = {0, len(points)-1}
    for i in range(buckets):
        start = int(i * len(points) / buckets)
        end = min(len(points), max(start+1, int((i+1)*len(points)/buckets)))
        selected.add(min(range(start,end), key=lambda j: points[j]["value"]))
        selected.add(max(range(start,end), key=lambda j: points[j]["value"]))
    return [points[i] for i in sorted(selected)]


def api_source_dashboard_overview(source: str, days: int = 90, maximum_points: int = 1800) -> dict[str, Any]:
    if source not in {"shad-rubika", "shad", "rubika"}:
        return {"status": "unavailable", "error": "overview_not_supported_for_source", "series": []}
    return _overview(SERIES, days, maximum_points)


def _overview(series_ids, days, maximum_points):
    try:
        days = max(1, min(int(days), 100))
        maximum_points = max(100, min(int(maximum_points), 5000))
    except (TypeError, ValueError, OverflowError):
        try:
            log_event("display_error", graph_names=[graph_name_for_series(sid) for sid in series_ids],
                      source="dashboard_display", level="warning",
                      message="overview days and maximum_points must be integers")
        except Exception:
            pass
        return {"status": "error", "error": "days and maximum_points must be integers", "series": []}
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    lower_ms = now_ms - days * DAY_MS
    registry = load_v4_registry(ROOT)
    output = []
    for sid in series_ids:
        graph = registry.get(sid)
        if not graph:
            output.append({"series_id": sid, "graph_name": sid, "label": sid,
                           "status": "unregistered", "points": []})
            continue
        graph_name = graph_name_for(graph)
        display_name = str(graph.get("display_name") or graph_name)
        try:
            rows, audit = read_graph_points(graph, project_root=ROOT, lower_ms=lower_ms, upper_ms=now_ms, now_ms=now_ms)
            canonical = rows if graph.get("max_sample_gap_seconds") else _canonical(rows)
            exact = [{"timestamp_ms": int(r["timestamp_ms"]), "value": float(r["value"])} for r in canonical if math.isfinite(float(r["value"]))]
            sampled = _downsample(exact, maximum_points)
            output.append({"series_id": sid, "graph_name": graph_name, "display_name": display_name,
                "label": graph_name,
                "status": "ready" if exact else "no_data", "reason": None if exact else "No eligible Collector V4 samples exist.",
                "source": "collector_v4_hot_cold_sqlite", "raw_unique_slots": len(exact),
                "latest_timestamp_ms": int(exact[-1]["timestamp_ms"]) if exact else None,
                "overview_points": len(sampled), "downsample_method": "time_bucket_min_max_preserving",
                "points": sampled, "source_audit": audit})
        except Exception as exc:
            output.append({"series_id": sid, "graph_name": graph_name, "display_name": display_name,
                "label": graph_name,
                "status": "unavailable", "reason": f"{type(exc).__name__}: {exc}",
                "source": "collector_v4_hot_cold_sqlite", "points": []})
    for item in output:
        try:
            log_event(
                "display_overview", graph_name=item.get("graph_name"), series_id=item.get("series_id"),
                source="dashboard_display", level="info" if item.get("status") == "ready" else "warning",
                message=f"{item.get('graph_name')}: overview {item.get('status')}",
                status=item.get("status"), days=days, raw_unique_slots=item.get("raw_unique_slots"),
                overview_points=item.get("overview_points"), reason=item.get("reason"),
            )
        except Exception:
            pass
    latest = [int(x["latest_timestamp_ms"]) for x in output if isinstance(x.get("latest_timestamp_ms"), int)]
    return {"status": "ok", "source": "collector_v4_hot_cold_sqlite", "days": days,
            "window_start_ms": lower_ms, "window_end_ms": now_ms,
            "latest_data_timestamp_ms": max(latest) if latest else None,
            "maximum_points_per_series": maximum_points, "series": output,
            "note": "Overview is navigation-only; model inputs always use exact Collector V4 observations."}
