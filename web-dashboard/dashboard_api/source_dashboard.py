"""Read-only Shad/Rubika dashboard routes backed exclusively by Collector V4."""
from __future__ import annotations
from urllib.parse import parse_qs

from system_log import log_event


def _log_route_event(kind: str, message: str, *, level: str = "warning", **fields) -> None:
    try:
        log_event(kind, source="dashboard_http", level=level, message=message, **fields)
    except Exception:
        pass


def handle_source_dashboard_get(handler, path: str, parsed, services: dict) -> bool:
    if path == "/api/network-monitor":
        from dashboard_api.network_monitor import monitor
        query = parse_qs(parsed.query)
        try:
            hours = int(query.get("hours", ["12"])[0])
            end = int(query["end_ms"][0]) if "end_ms" in query else None
            payload = monitor(hours, end)
            failed = [item for item in payload.get("items", []) if item.get("error")]
            if failed:
                _log_route_event(
                    "monitor_partial_error",
                    f"Network monitor returned {len(failed)} failed signal(s)",
                    route=path, hours=hours, end_ms=end,
                    graph_names=[item.get("graph_name") for item in failed if item.get("graph_name")],
                    errors={str(item.get("graph_name") or item.get("id")): item.get("error") for item in failed},
                )
        except (TypeError, ValueError, OverflowError) as exc:
            _log_route_event("monitor_request_rejected", str(exc), route=path,
                             hours=query.get("hours", [None])[0], end_ms=query.get("end_ms", [None])[0])
            handler.send_json(400, {"error": str(exc)})
        except Exception as exc:
            _log_route_event("monitor_error", f"{type(exc).__name__}: {exc}", level="error",
                             route=path, hours=query.get("hours", [None])[0],
                             end_ms=query.get("end_ms", [None])[0])
            handler.send_json(503, {"error": str(exc)})
        else:
            handler.send_json(200, payload)
        return True
    if path == "/api/source-dashboard-overview":
        from dashboard_api.shad_rubika import api_source_dashboard_overview
        query = parse_qs(parsed.query)
        source = str((query.get("source") or [""])[0]).strip()
        try:
            days = int((query.get("days") or ["90"])[0])
            maximum = int((query.get("maximum_points") or ["1800"])[0])
            handler.send_json(200, api_source_dashboard_overview(source, days, maximum))
        except (TypeError, ValueError, OverflowError) as exc:
            _log_route_event("overview_request_rejected", str(exc), route=path, source=source)
            handler.send_json(400, {"status": "error", "error": f"{exc}", "series": []})
        except Exception as exc:
            _log_route_event("overview_error", f"{type(exc).__name__}: {exc}", level="error",
                             route=path, source=source)
            handler.send_json(503, {"status": "error", "error": f"{type(exc).__name__}: {exc}", "series": []})
        return True
    if path == "/api/source-dashboard":
        from dashboard_api.shad_rubika import api_source_dashboard
        query = parse_qs(parsed.query)
        source = str((query.get("source") or [""])[0]).strip()
        try:
            limit = int((query.get("limit") or ["180"])[0])
            from_ms = int(query["from_ms"][0]) if query.get("from_ms") else None
            to_ms = int(query["to_ms"][0]) if query.get("to_ms") else None
            follow = str((query.get("follow_latest") or ["0"])[0]).casefold() in {"1", "true", "yes"}
            hours = float((query.get("window_hours") or ["24"])[0])
            handler.send_json(200, api_source_dashboard(source, limit, from_ms, to_ms, follow_latest=follow, window_hours=hours))
        except (TypeError, ValueError, OverflowError) as exc:
            _log_route_event("display_request_rejected", str(exc), route=path, source=source)
            handler.send_json(400, {"status": "error", "error": f"{exc}", "panels": []})
        except Exception as exc:
            _log_route_event("display_route_error", f"{type(exc).__name__}: {exc}", level="error",
                             route=path, source=source)
            handler.send_json(503, {"status": "error", "error": f"{type(exc).__name__}: {exc}", "panels": []})
        return True
    if path == "/api/network-wan-series":
        from dashboard_api.network_wan import WAN_GRAPH_NAMES, WAN_SERIES
        handler.send_json(200, {
            "series": list(WAN_SERIES),
            "graph_names": [WAN_GRAPH_NAMES[sid] for sid in WAN_SERIES],
            "graph_name_by_series": dict(WAN_GRAPH_NAMES),
        })
        return True
    if path == "/api/network-wan-dashboard":
        from dashboard_api.network_wan import api_network_wan_dashboard
        query = parse_qs(parsed.query)
        source = str((query.get("source") or ["network-wan"])[0]).strip()
        try:
            limit = int((query.get("limit") or ["180"])[0])
            from_ms = int(query["from_ms"][0]) if query.get("from_ms") else None
            to_ms = int(query["to_ms"][0]) if query.get("to_ms") else None
            follow = str((query.get("follow_latest") or ["0"])[0]).casefold() in {"1", "true", "yes"}
            hours = float((query.get("window_hours") or ["24"])[0])
            handler.send_json(200, api_network_wan_dashboard(
                source, limit, from_ms, to_ms,
                series_id=query.get("series_id", [None])[0],
                graph_name=query.get("graph_name", [None])[0],
                follow_latest=follow, window_hours=hours,
            ))
        except (TypeError, ValueError, OverflowError) as exc:
            _log_route_event("wan_display_request_rejected", str(exc), route=path,
                             graph_name=query.get("graph_name", [None])[0],
                             series_id=query.get("series_id", [None])[0])
            handler.send_json(400, {"status": "error", "error": f"{exc}", "panels": []})
        except Exception as exc:
            _log_route_event("wan_display_error", f"{type(exc).__name__}: {exc}", level="error",
                             route=path, graph_name=query.get("graph_name", [None])[0],
                             series_id=query.get("series_id", [None])[0])
            handler.send_json(503, {"status": "error", "error": f"{type(exc).__name__}: {exc}", "panels": []})
        return True
    if path == "/api/network-wan-dashboard-overview":
        from dashboard_api.network_wan import api_network_wan_dashboard_overview
        query = parse_qs(parsed.query)
        source = str((query.get("source") or ["network-wan"])[0]).strip()
        try:
            days = int((query.get("days") or ["90"])[0])
            maximum = int((query.get("maximum_points") or ["1800"])[0])
            handler.send_json(200, api_network_wan_dashboard_overview(
                source, days, maximum,
                series_id=query.get("series_id", [None])[0],
                graph_name=query.get("graph_name", [None])[0],
            ))
        except (TypeError, ValueError, OverflowError) as exc:
            _log_route_event("wan_overview_request_rejected", str(exc), route=path,
                             graph_name=query.get("graph_name", [None])[0],
                             series_id=query.get("series_id", [None])[0])
            handler.send_json(400, {"status": "error", "error": f"{exc}", "series": []})
        except Exception as exc:
            _log_route_event("wan_overview_error", f"{type(exc).__name__}: {exc}", level="error",
                             route=path, graph_name=query.get("graph_name", [None])[0],
                             series_id=query.get("series_id", [None])[0])
            handler.send_json(503, {"status": "error", "error": f"{type(exc).__name__}: {exc}", "series": []})
        return True
    if path == "/api/health":
        from collector_v4.baseline_source import load_v4_registry, latest_eligible_timestamp_ms, ROOT
        import time
        from collector_v4.grid import timing, due_slot, canonical_slot, is_current
        try:
            now = int(time.time() * 1000)
            registry = load_v4_registry(ROOT)
            status = {}
            from ai_engine.contracts import SERIES, graph_name_for_series
            for sid in SERIES:
                graph = registry.get(sid)
                graph_name = graph_name_for_series(sid) or (graph.get("graph_name") if graph else None)
                lag, grace = timing(graph or {})
                due = due_slot(now, lag)
                try:
                    latest = latest_eligible_timestamp_ms(graph, project_root=ROOT, before_ms=now+1) if graph else None
                except Exception as exc:
                    status[sid] = {"registered": graph is not None, "graph_name": graph_name,
                                   "fresh": False, "due_slot_ms": due,
                                   "error": f"{type(exc).__name__}: {exc}"[:200]}
                    continue
                slot = canonical_slot(latest)[0] if latest is not None else None
                status[sid] = {"registered": graph is not None, "graph_name": graph_name,
                               "latest_timestamp_ms": latest,
                               "latest_slot_ms": slot, "due_slot_ms": due,
                               "fresh": is_current(slot, now, lag, grace)}
            ok = all(row["fresh"] for row in status.values())
            if not ok:
                stale = [row.get("graph_name") or sid for sid, row in status.items() if not row.get("fresh")]
                _log_route_event(
                    "health_degraded", f"Collector health degraded for {len(stale)} graph(s)",
                    level="warning", route=path, graph_names=[name for name in stale if name],
                    series={sid: {"fresh": row.get("fresh"), "registered": row.get("registered"),
                                  "error": row.get("error")} for sid, row in status.items()},
                )
            handler.send_json(200 if ok else 503, {"ok": ok, "collector": "V4", "series": status})
        except Exception as exc:
            _log_route_event("health_error", f"{type(exc).__name__}: {exc}", level="error", route=path)
            handler.send_json(503, {"ok": False, "collector": "V4", "error": f"{type(exc).__name__}: {exc}"})
        return True
    return False

