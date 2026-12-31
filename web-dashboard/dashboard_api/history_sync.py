"""Bounded, authenticated History Sync job management for Collector V4."""
from __future__ import annotations

import base64
import binascii
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from urllib.parse import parse_qs

from collector_v4.collector import load_registry
from collector_v4.history_sync import MAX_CSV_BYTES, preview_history
from collector_v4.storage import ROOT, write_json_atomic
from graph_identity import graph_name_for
from system_log import log_event

_LOCK = threading.RLock()
_OUTPUT = ROOT / "data" / "history_sync"
_PROCESS = _OUTPUT / "process.json"
_PROGRESS = _OUTPUT / "progress.json"
_CSV_STAGING = _OUTPUT / "input-upload.csv"
_LOG = _OUTPUT / "history_sync.log"


def _json(path: Path) -> dict:
    try:
        val = json.loads(path.read_text(encoding="utf-8"))
        return val if isinstance(val, dict) else {}
    except (OSError, ValueError):
        return {}


def _pid_alive(pid: int) -> bool:
    if int(pid or 0) <= 0:
        return False
    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes
            k = ctypes.WinDLL("kernel32", use_last_error=True)
            k.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            k.OpenProcess.restype = wintypes.HANDLE
            handle = k.OpenProcess(0x1000, False, int(pid))
            if not handle:
                return False
            try:
                exit_code = wintypes.DWORD()
                return bool(k.GetExitCodeProcess(handle, ctypes.byref(exit_code))) and exit_code.value == 259
            finally:
                k.CloseHandle(handle)
        os.kill(int(pid), 0)
        return True
    except (OSError, ValueError, TypeError):
        return False


def status() -> dict:
    with _LOCK:
        return _status_locked()


def _status_locked() -> dict:
    process, progress = _json(_PROCESS), _json(_PROGRESS)
    running = _pid_alive(int(process.get("pid") or 0))
    if not running and progress.get("status") in ("running", "starting", "stopping"):
        progress = {**progress, "status": "interrupted", "message": "History sync process ended before reporting completion"}
    graphs = load_registry()["graphs"]
    names = {graph["graph_id"]: graph_name_for(graph) for graph in graphs}
    if isinstance(progress, dict):
        progress = dict(progress)
        if progress.get("graph_id") in names:
            progress.setdefault("graph_name", names[progress["graph_id"]])
    if isinstance(process, dict) and process.get("graph_id") in names:
        process = dict(process, graph_name=names[process["graph_id"]])
    return {
        "ok": True,
        "queries": [
            {"graph_id": graph["graph_id"], "graph_name": names[graph["graph_id"]],
             "series_id": graph["series_id"], "display_name": graph.get("display_name", names[graph["graph_id"]])}
            for graph in graphs
        ],
        "running": running, "progress": progress,
        "started_at_ms": process.get("started_at_ms"),
    }


def start(payload: dict) -> dict:
    raw_graph = str(payload.get("graph_id") or payload.get("graph_name") or "").strip()
    mode = str(payload.get("mode", "grafana"))
    days = int(payload.get("days", 7))
    graphs = load_registry()["graphs"]
    selected = next((g for g in graphs if raw_graph in {g["graph_id"], g.get("series_id"), graph_name_for(g)}), None)
    if selected is None:
        raise ValueError("Select a registered Collector V4 query")
    graph_id = selected["graph_id"]
    graph_name = graph_name_for(selected)
    if mode not in {"grafana", "csv"} or not 1 <= days <= 365:
        raise ValueError("Invalid source or history window (1..365 days)")
    upload: bytes | None = None
    if mode == "csv":
        encoded = payload.get("csv_base64")
        if not isinstance(encoded, str) or len(encoded) > (MAX_CSV_BYTES * 4 // 3 + 16):
            raise ValueError("CSV is required; maximum file size is 16 MiB")
        try:
            upload = base64.b64decode(encoded, validate=True)
        except (ValueError, binascii.Error) as exc:
            raise ValueError("Invalid CSV encoding") from exc
        if len(upload) > MAX_CSV_BYTES:
            raise ValueError("CSV exceeds the 16-MiB maximum")
    with _LOCK:
        if status()["running"]:
            raise ValueError("Another History Sync job is already running")
        _OUTPUT.mkdir(parents=True, exist_ok=True)
        # Remove stale leftover upload before starting a new process.
        _CSV_STAGING.unlink(missing_ok=True)
        if upload is not None:
            with _CSV_STAGING.open("xb") as stream:
                stream.write(upload)
            try:
                os.chmod(_CSV_STAGING, 0o600)
            except OSError:
                pass
        write_json_atomic(_PROGRESS, {
            "status": "starting", "phase": "starting", "percent": 0,
            "graph_id": graph_id, "graph_name": graph_name, "mode": mode, "days": days,
            "message": "Launching gap-only synchronizer",
            "updated_at_ms": int(time.time() * 1000),
        })
        cmd = [sys.executable, "-u", str(ROOT / "run_history_sync.py"),
               "--root", str(ROOT), "--graph", graph_id,
               "--days", str(days), "--mode", mode,
               "--progress-file", str(_PROGRESS)]
        if upload is not None:
            cmd += ["--csv-file", str(_CSV_STAGING)]
        try:
            with _LOG.open("ab") as log:
                kwargs = ({"creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)}
                          if os.name == "nt" else {"start_new_session": True})
                process = subprocess.Popen(cmd, cwd=ROOT, stdin=subprocess.DEVNULL,
                                           stdout=log, stderr=subprocess.STDOUT,
                                           close_fds=True, **kwargs)
        except Exception:
            _CSV_STAGING.unlink(missing_ok=True)
            raise
        write_json_atomic(_PROCESS, {
            "pid": process.pid, "started_at_ms": int(time.time() * 1000),
            "graph_id": graph_id, "graph_name": graph_name, "mode": mode, "days": days,
        })
        try:
            log_event("history_sync_started", graph_name=graph_name, graph_id=graph_id,
                      series_id=selected.get("series_id"), source="dashboard_history_sync",
                      message="History sync job launched", mode=mode, days=days, pid=process.pid)
        except Exception:
            pass
        return {"ok": True, "status": "starting", "pid": process.pid, "graph_name": graph_name}


def stop() -> dict:
    with _LOCK:
        process = _json(_PROCESS)
        pid = int(process.get("pid") or 0)
        if not _pid_alive(pid):
            return {"ok": True, "status": "not_running"}
        if os.name == "nt":
            result = subprocess.run(["taskkill.exe", "/PID", str(pid), "/T", "/F"],
                                    capture_output=True, text=True, timeout=15, check=False)
            if result.returncode not in (0, 128):
                raise RuntimeError("Could not stop History Sync")
        else:
            os.kill(pid, signal.SIGTERM)
        progress = _json(_PROGRESS)
        write_json_atomic(_PROGRESS, {
            **progress, "status": "stopping", "phase": "stopping",
            "message": "Stop requested. Already committed rows remain protected.",
            "updated_at_ms": int(time.time() * 1000),
        })
        try:
            graph_id = progress.get("graph_id")
            selected = next((g for g in load_registry()["graphs"] if g["graph_id"] == graph_id), None)
            log_event("history_sync_stopping", graph_name=graph_name_for(selected) if selected else None,
                      graph_id=graph_id, source="dashboard_history_sync",
                      message="History sync stop requested", pid=pid)
        except Exception:
            pass
        return {"ok": True, "status": "stopping"}


def handle_history_sync_get(handler, path: str, parsed) -> bool:
    if path == "/api/collector/history-sync/status":
        try:
            handler.send_json(200, status())
        except Exception as exc:
            handler.send_json(503, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
        return True
    if path == "/api/collector/history-sync/preview":
        try:
            query = parse_qs(getattr(parsed, "query", "") or "", keep_blank_values=False)
            graph_id = str((query.get("graph_id") or query.get("graph_name") or [""])[0])
            days = int((query.get("days") or ["7"])[0])
            offset = int((query.get("offset") or ["0"])[0])
            limit = int((query.get("limit") or ["100"])[0])
            if not graph_id:
                raise ValueError("Select a registered Collector V4 query")
            result = preview_history(
                graph_id, days, root=ROOT, offset=offset, limit=limit,
            )
            handler.send_json(200, result)
        except (ValueError, TypeError) as exc:
            handler.send_json(400, {"ok": False, "error": str(exc)})
        except Exception as exc:
            handler.send_json(503, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
        return True
    return False


def handle_history_sync_post(handler, path: str, parsed) -> bool:
    if path not in {"/api/collector/history-sync/start", "/api/collector/history-sync/stop"}:
        return False
    if path.endswith("/stop"):
        try:
            handler.send_json(202, stop())
        except Exception as exc:
            handler.send_json(503, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
        return True
    try:
        length = int(handler.headers.get("Content-Length") or 0)
        if not 0 < length <= (MAX_CSV_BYTES * 4 // 3 + 32_768):
            raise ValueError("Request body too large or empty")
        payload = json.loads(handler.rfile.read(length).decode("utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("Expected JSON object")
        handler.send_json(202, start(payload))
    except (ValueError, TypeError, UnicodeError, json.JSONDecodeError) as exc:
        handler.send_json(400, {"ok": False, "error": str(exc)})
    except Exception as exc:
        handler.send_json(503, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
    return True
