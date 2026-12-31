"""Network WAN endpoints use the same time and sampling contract as other charts."""
from dashboard_api.shad_rubika import _dashboard, _overview

from ai_engine.contracts import graph_name_for_series
from ai_engine.graph_config import config

WAN_SERIES = config.dashboard_series("network-wan")
WAN_GRAPH_NAMES = {sid: graph_name_for_series(sid) or sid for sid in WAN_SERIES}


def _selection(sid=None, graph_name=None):
    candidate = graph_name or sid
    if candidate is None and len(WAN_SERIES) == 1:
        return WAN_SERIES
    if candidate is not None:
        for internal in WAN_SERIES:
            if candidate in {internal, config.graph_for_series(internal), WAN_GRAPH_NAMES.get(internal)}:
                return (internal,)
        resolved = config.resolve_series(str(candidate))
        if resolved in WAN_SERIES:
            return (resolved,)
    raise ValueError("Select a registered WAN series_id or exact graph_name")


def api_network_wan_dashboard(source, limit=180, from_ms=None, to_ms=None, *,
                              follow_latest=False, window_hours=24.0, series_id=None,
                              graph_name=None):
    if source not in {"network-wan", "network_wan", "wan"}:
        raise ValueError("Expected Network WAN source")
    selected = _selection(series_id, graph_name)
    return _dashboard(selected, WAN_GRAPH_NAMES.get(selected[0], selected[0]), limit, from_ms, to_ms,
                      follow_latest, window_hours)


def api_network_wan_dashboard_overview(source, days=90, maximum_points=1800, *,
                                       series_id=None, graph_name=None):
    if source not in {"network-wan", "network_wan", "wan"}:
        raise ValueError("Expected Network WAN source")
    return _overview(_selection(series_id, graph_name), days, maximum_points)
