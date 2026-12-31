"""Canonical, unique graph naming shared by collector, AI and dashboard."""
from __future__ import annotations

import re
from typing import Any

GRAPH_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,159}$")
_RESERVED_WINDOWS_NAMES = {
    "con", "prn", "aux", "nul",
    *(f"com{i}" for i in range(1, 10)),
    *(f"lpt{i}" for i in range(1, 10)),
}


def safe_graph_name(value: Any) -> str | None:
    """Return a safe identity/filename value or None for invalid input."""
    name = str(value or "").strip()
    if not name or name in {".", ".."} or ".." in name:
        return None
    if not GRAPH_NAME_PATTERN.fullmatch(name):
        return None
    if name.split(".", 1)[0].casefold() in _RESERVED_WINDOWS_NAMES:
        return None
    return name


def graph_name_for(graph: dict[str, Any]) -> str:
    """Canonical graph_name for a registry row.

    New/real registry rows provide graph_name explicitly. Synthetic fixtures
    and legacy rows fall back deterministically to value_alias, graph_id or
    series_id so existing storage and tests stay compatible.
    """
    explicit = str(graph.get("graph_name") or "").strip()
    candidates = (
        explicit,
        graph.get("value_alias"),
        graph.get("graph_id"),
        graph.get("series_id"),
    )
    for candidate in candidates:
        name = safe_graph_name(candidate)
        if name:
            return name
    raise ValueError(f"Invalid graph identity: {graph.get('graph_id')!r}/{graph.get('series_id')!r}")
