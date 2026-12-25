from __future__ import annotations
import json
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs
from collector_v4.baseline_source import ROOT
from dashboard_api.web_dashboard_live_formula_v3 import build_live_formula_v3_shadow

class FormulaV3APIError(ValueError):
    pass

def _body(handler, maximum: int = 2 * 1024 * 1024) -> dict[str, Any]:
    try:
        length = int(handler.headers.get("Content-Length") or 0)
    except (TypeError, ValueError) as exc:
        raise FormulaV3APIError("Invalid Content-Length") from exc
    if length <= 0 or length > maximum:
        raise FormulaV3APIError("Invalid request body size")
    try:
        payload = json.loads(handler.rfile.read(length).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise FormulaV3APIError("Request body must be valid JSON") from exc
    if not isinstance(payload, dict):
        raise FormulaV3APIError("Request body must be a JSON object")
    return payload

def _shadow_curves_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Return only the current causal Formula V3 recomputation for requested slots.

    Completed Baseline Studio artifacts remain immutable records in Studio, but
    are deliberately not merged into this operational dashboard response. The
    dashboard must recalculate historical timestamps from the current Formula
    V3 configuration and authoritative Collector V4 Hot/Cold observations.
    This endpoint never reads or changes Core's active Baseline pointers and
    never writes to Collector or Core state.
    """
    requested = payload.get("series_timestamps")
    if not isinstance(requested, dict) or not requested:
        raise FormulaV3APIError("series_timestamps must be a non-empty object.")
    if len(requested) > 250:
        raise FormulaV3APIError("At most 250 series may be requested per Shadow refresh.")

    normalized: dict[str, list[int]] = {}
    total_requested_timestamps = 0
    for raw_series_id, raw_timestamps in requested.items():
        series_id = str(raw_series_id or "").strip()
        if not series_id or len(series_id) > 160:
            raise FormulaV3APIError("A requested Series ID is invalid.")
        if not isinstance(raw_timestamps, list) or not raw_timestamps:
            continue
        if len(raw_timestamps) > 10000:
            raise FormulaV3APIError(
                f"Too many timestamps requested for {series_id}; the maximum is 10,000 per Series."
            )
        total_requested_timestamps += len(raw_timestamps)
        if total_requested_timestamps > 50000:
            raise FormulaV3APIError("At most 50,000 timestamps may be requested per Shadow refresh.")
        values: list[int] = []
        seen: set[int] = set()
        for raw in raw_timestamps:
            if isinstance(raw, bool):
                continue
            try:
                value = int(raw)
            except (TypeError, ValueError, OverflowError):
                continue
            if value <= 0 or value > 9_007_199_254_740_991 or value in seen:
                continue
            seen.add(value)
            values.append(value)
        if values:
            normalized[series_id] = sorted(values)

    if not normalized:
        return {
            "ok": True,
            "mode": "live_formula_v3",
            "source_policy": "collector_v4_sqlite_recomputed_current_config",
            "items": {},
        }

    try:
        live_items = build_live_formula_v3_shadow(normalized, ROOT)
    except Exception as exc:
        live_items = {
            series_id: {
                "status": "live_engine_error",
                "reason": f"{type(exc).__name__}: {exc}",
                "source": "collector_v4_sqlite_recomputed",
                "points": [],
            }
            for series_id in normalized
        }

    items: dict[str, Any] = {}
    has_ready = False
    for series_id, timestamps in normalized.items():
        live_item = live_items.get(series_id)
        if not isinstance(live_item, dict):
            live_item = {
                "status": "shadow_unavailable",
                "reason": "The live Formula V3 evaluator did not return this registered Series.",
                "source": "collector_v4_sqlite_recomputed",
                "points": [],
            }
        item = dict(live_item)
        points = item.get("points") if isinstance(item.get("points"), list) else []
        # Never backfill missing current points from an older immutable CSV.
        # A missing/invalid point remains missing or warm-up and is visible as
        # such in the diagnostics rather than silently displaying stale math.
        has_ready = has_ready or any(
            isinstance(point, dict)
            and str(point.get("status") or "").upper() == "READY"
            for point in points
        )
        item.pop("historical_artifact_points", None)
        item.pop("historical_artifact_source", None)
        item.pop("historical_artifact_id", None)
        item.pop("historical_build_metrics", None)
        item["dashboard_model_source"] = "collector_v4_sqlite_recomputed_current_config"
        item["requested_timestamp_count"] = len(timestamps)
        items[series_id] = item

    return {
        "ok": True,
        "mode": "live_formula_v3" if has_ready else "shadow_only",
        "source_policy": "collector_v4_sqlite_recomputed_current_config",
        "items": items,
    }



def handle_formula_v3_post(handler, path: str, parsed) -> bool:
    if path != "/api/formula-v3/shadow-curves":
        return False
    try:
        result = _shadow_curves_payload(_body(handler))
        handler.send_json(200, result)
    except FormulaV3APIError as exc:
        handler.send_json(400, {"ok": False, "error": str(exc)})
    except Exception as exc:
        handler.send_json(503, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
    return True
