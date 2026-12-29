"""Network WAN endpoints use the same time and sampling contract as other charts."""
from dashboard_api.shad_rubika import _dashboard, _overview

from ai_engine.graph_config import config

WAN_SERIES = config.dashboard_series("network-wan")


def _selection(sid):
    if sid is None and len(WAN_SERIES) == 1:
        return WAN_SERIES
    if sid not in WAN_SERIES:
        raise ValueError("Select a registered WAN series_id")
    return (sid,)


def api_network_wan_dashboard(source, limit=180, from_ms=None, to_ms=None, *,
                              follow_latest=False, window_hours=24.0, series_id=None):
    if source not in {"network-wan", "network_wan", "wan"}:
        raise ValueError("Expected Network WAN source")
    selected = _selection(series_id)
    return _dashboard(selected, selected[0], limit, from_ms, to_ms, follow_latest, window_hours)


def api_network_wan_dashboard_overview(source, days=90, maximum_points=1800, *, series_id=None):
    if source not in {"network-wan", "network_wan", "wan"}:
        raise ValueError("Expected Network WAN source")
    return _overview(_selection(series_id), days, maximum_points)
