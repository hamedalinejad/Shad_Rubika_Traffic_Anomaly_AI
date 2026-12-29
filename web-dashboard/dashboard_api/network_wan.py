"""Network WAN endpoints use the same time and sampling contract as other charts."""
from dashboard_api.shad_rubika import _dashboard, _overview

WAN_SERIES = ("NETWORK_WAN_TRAFFIC",)


def api_network_wan_dashboard(source, limit=180, from_ms=None, to_ms=None, *,
                              follow_latest=False, window_hours=24.0):
    if source not in {"network-wan", "network_wan", "wan"}:
        raise ValueError("Expected Network WAN source")
    return _dashboard(WAN_SERIES, "Network WAN", limit, from_ms, to_ms, follow_latest, window_hours)


def api_network_wan_dashboard_overview(source, days=90, maximum_points=1800):
    if source not in {"network-wan", "network_wan", "wan"}:
        raise ValueError("Expected Network WAN source")
    return _overview(WAN_SERIES, days, maximum_points)
