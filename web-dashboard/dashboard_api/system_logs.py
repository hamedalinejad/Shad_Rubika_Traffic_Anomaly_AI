"""Read-only bounded access to the unified central and per-graph logs."""
from __future__ import annotations

from urllib.parse import parse_qs

from collector_v4.storage import ROOT
from system_log import log_summary, read_logs


def handle_system_logs_get(handler, path: str, parsed) -> bool:
    if path not in {"/api/logs", "/api/logs/summary"}:
        return False
    query = parse_qs(getattr(parsed, "query", "") or "", keep_blank_values=False)
    if path == "/api/logs/summary":
        try:
            handler.send_json(200, log_summary(ROOT))
        except Exception as exc:
            handler.send_json(503, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
        return True
    try:
        graph_name = (query.get("graph_name") or query.get("series_id") or [None])[0]
        if not graph_name and query.get("graph_id"):
            graph_name = query["graph_id"][0]
        limit = int((query.get("limit") or ["200"])[0])
        since_ms = int(query["since_ms"][0]) if query.get("since_ms") else None
        kind = (query.get("kind") or [None])[0]
        level = (query.get("level") or [None])[0]
        payload = read_logs(
            ROOT, graph_name=graph_name, limit=limit, kind=kind,
            level=level, since_ms=since_ms,
        )
        handler.send_json(200, payload)
    except (TypeError, ValueError, OverflowError) as exc:
        handler.send_json(400, {"ok": False, "error": str(exc)})
    except Exception as exc:
        handler.send_json(503, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
    return True
