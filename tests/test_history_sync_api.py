"""History Sync dashboard controls: allowlist, bounded upload, and process launch."""
from __future__ import annotations

import base64
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from collector_v4.history_sync import MAX_CSV_BYTES
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "web-dashboard"))
from dashboard_api import history_sync as api

GRAPH = {"graph_id": "safe_graph", "series_id": "SAFE", "display_name": "Safe Query"}


@pytest.fixture
def api_env(tmp_path, monkeypatch):
    root = tmp_path
    monkeypatch.setattr(api, "ROOT", root)
    monkeypatch.setattr(api, "_OUTPUT", root / "data" / "history_sync")
    monkeypatch.setattr(api, "_PROCESS", api._OUTPUT / "process.json")
    monkeypatch.setattr(api, "_PROGRESS", api._OUTPUT / "progress.json")
    monkeypatch.setattr(api, "_CSV_STAGING", api._OUTPUT / "input-upload.csv")
    monkeypatch.setattr(api, "_LOG", api._OUTPUT / "history_sync.log")
    monkeypatch.setattr(api, "load_registry", lambda: {"graphs": [GRAPH]})
    monkeypatch.setattr(api, "_pid_alive", lambda pid: False)
    return root


def test_history_sync_start_rejects_unknown_queries_and_excess_windows(api_env):
    with pytest.raises(ValueError, match="registered"):
        api.start({"graph_id": "../../bad", "mode": "csv", "days": 1})
    with pytest.raises(ValueError, match="Invalid source"):
        api.start({"graph_id": "safe_graph", "mode": "csv", "days": 366})
    with pytest.raises(ValueError, match="maximum"):
        api.start({"graph_id": "safe_graph", "mode": "csv", "days": 1,
                   "csv_base64": "x" * (MAX_CSV_BYTES * 4 // 3 + 17)})
    assert not api._CSV_STAGING.exists()


def test_history_sync_csv_launch_is_bounded_and_private(api_env, monkeypatch):
    class Process:
        pid = 1234567
    launched = []
    def fake_popen(args, **kwargs):
        launched.append(args)
        return Process()
    monkeypatch.setattr(api.subprocess, "Popen", fake_popen)
    blob = b"timestamp_ms,value\n1796083260000,123\n"
    result = api.start({"graph_id": "safe_graph", "mode": "csv", "days": 7,
                        "csv_base64": base64.b64encode(blob).decode("ascii")})
    assert result["status"] == "starting"
    assert api._CSV_STAGING.read_bytes() == blob
    assert "--csv-file" in launched[0]
    assert "--graph" in launched[0]
    assert "safe_graph" in launched[0]
    assert api._PROGRESS.exists()
    # A worker that exits before cleanup must not leave uploaded CSV behind.
    snap = api.status()
    assert snap["running"] is False
    assert not api._CSV_STAGING.exists()



def test_history_preview_endpoint_uses_allowlisted_query_and_bounded_pagination(api_env, monkeypatch):
    from types import SimpleNamespace
    captured = {}
    def fake_preview(graph_id, days, *, root, offset, limit):
        if graph_id != "safe_graph":
            raise ValueError("Unknown registered query")
        if not 1 <= days <= 365 or offset < 0 or not 1 <= limit <= 500:
            raise ValueError("Invalid preview parameters")
        captured.update(graph_id=graph_id, days=days, root=root, offset=offset, limit=limit)
        return {"ok": True, "read_only": True, "gap_ranges": []}
    monkeypatch.setattr(api, "preview_history", fake_preview)

    class Handler:
        def __init__(self):
            self.result = None
        def send_json(self, status, payload):
            self.result = (status, payload)

    handler = Handler()
    parsed = SimpleNamespace(query="graph_id=safe_graph&days=30&offset=100&limit=50")
    assert api.handle_history_sync_get(handler, "/api/collector/history-sync/preview", parsed)
    assert handler.result[0] == 200
    assert captured["graph_id"] == "safe_graph"
    assert captured["days"] == 30
    assert captured["offset"] == 100
    assert captured["limit"] == 50

    bad_handler = Handler()
    bad = SimpleNamespace(query="graph_id=../../etc/passwd&days=30&offset=0&limit=50")
    assert api.handle_history_sync_get(bad_handler, "/api/collector/history-sync/preview", bad)
    assert bad_handler.result[0] == 400
