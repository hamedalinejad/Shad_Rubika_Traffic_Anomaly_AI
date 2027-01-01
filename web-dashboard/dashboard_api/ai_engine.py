from __future__ import annotations

import json
from ai_engine.generation_state import active_state
from collector_v4.grid import (is_current, timing as graph_timing, freshness, model_slot,
                               source_breaks, feature_window_ready, due_slot)
from collector_v4.storage import GraphStore
import math
import ctypes
import os
import joblib
import numpy as np
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from ai_engine.state import AIStateStore
from ai_engine.dual_state import DualStateStore, replay_path
from ai_engine.dual_models import (FEATURE_VERSION, MODEL_VERSION, predict_quantiles,
                                   live_feature_dict, model_artifact_path,
                                   river_feature_dict, predict_live_payload)
from ai_engine.model import STEP_MS, _feature_vector
from collector_v4.baseline_source import ROOT, load_v4_registry, read_graph_points, latest_eligible_timestamp_ms
from src.session_spike import compute_short_term_impulse_signal

from ai_engine.contracts import (SERIES as SERIES_ORDER, model_contract,
                                 graph_name_for_series, resolve_series)
from ai_engine.graph_config import config
from ai_engine.generation_state import series_generation
from system_log import log_event
SERIES = frozenset(SERIES_ORDER)
GRAPH_NAMES = {sid: graph_name_for_series(sid) or sid for sid in SERIES_ORDER}


def _scope_graph_names(scope) -> list[str] | None:
    if scope is None:
        return list(GRAPH_NAMES.values())
    if isinstance(scope, str):
        scope = [scope]
    names = []
    for sid in scope:
        name = GRAPH_NAMES.get(sid) or sid
        if name and name not in names:
            names.append(name)
    return names or None


def _control_log(kind: str, message: str, *, scope=None, level: str = "info", **fields: Any) -> None:
    try:
        payload = dict(fields)
        explicit = payload.get("graph_names")
        if isinstance(explicit, (list, tuple, set)) and explicit:
            names = _scope_graph_names(list(explicit))
        else:
            names = _scope_graph_names(scope)
        if names and len(names) > 1:
            payload["graph_names"] = names
        elif names:
            payload.pop("graph_names", None)
        else:
            payload.pop("graph_names", None)
        single = names[0] if names and len(names) == 1 else None
        log_event(kind, graph_name=single, level=level, source="dashboard_ai",
                  message=message, **payload)
    except Exception:
        pass
GRID_MS = 120_000
GRID_PHASE_MS = 60_000


def _canonical_slot(timestamp_ms: int) -> int:
    remainder = (int(timestamp_ms) - GRID_PHASE_MS) % GRID_MS
    signed_offset = remainder if remainder <= GRID_MS // 2 else remainder - GRID_MS
    return int(timestamp_ms) - signed_offset


class AIAPIError(ValueError):
    pass


_CONTROL_LOCK = threading.Lock()
_OUTPUT = ROOT / "data" / "ai_engine"
_TRAIN_PROGRESS = _OUTPUT / "dual_training_progress.json"
_TRAIN_PROCESS = _OUTPUT / "dual_training_process.json"
_WORKER_PID = _OUTPUT / "dual_worker.pid.json"
_WALKFORWARD_PROGRESS = _OUTPUT / "walkforward_replay_progress.json"
_WALKFORWARD_PROCESS = _OUTPUT / "walkforward_replay_process.json"
_LIVE_PREVIEW_LOCK = threading.Lock()
_LIVE_PREVIEW_CACHE: dict[tuple[Any, ...], dict[str, Any]] = {}
_STATUS_CACHE_LOCK = threading.Lock()
_STATUS_CACHE: dict[str, Any] = {"at": 0.0, "payload": None}
_STATUS_CACHE_SECONDS = 15.0


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else None
    except (OSError, ValueError, TypeError):
        return None


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def _pid_alive(pid: int | None) -> bool:
    """Check a PID without sending a signal (Windows os.kill(pid, 0) kills it)."""
    if not pid or pid <= 0:
        return False
    if os.name == "nt":
        handle = None
        try:
            from ctypes import wintypes
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            kernel32.OpenProcess.restype = wintypes.HANDLE
            kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
            kernel32.GetExitCodeProcess.restype = wintypes.BOOL
            kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
            kernel32.CloseHandle.restype = wintypes.BOOL
            # PROCESS_QUERY_LIMITED_INFORMATION is sufficient to query process state.
            handle = kernel32.OpenProcess(0x1000, False, int(pid))
            if not handle:
                return False
            exit_code = wintypes.DWORD()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return False
            return int(exit_code.value) == 259  # STILL_ACTIVE
        except Exception:
            # Conservative fallback for unusual Windows/Python builds.
            try:
                result = subprocess.run(
                    ["tasklist.exe", "/FI", f"PID eq {int(pid)}", "/FO", "CSV", "/NH"],
                    capture_output=True, text=True, timeout=5, check=False,
                )
                return result.returncode == 0 and str(int(pid)) in (result.stdout or "")
            except (OSError, subprocess.SubprocessError, ValueError):
                return False
        finally:
            if handle:
                try:
                    kernel32.CloseHandle(handle)
                except Exception:
                    pass
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, ProcessLookupError):
        return False


def _spawn(command: list[str], log_path: Path, *, low_resource: bool = False,
           thread_limit: int | None = None) -> subprocess.Popen:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if log_path.exists() and log_path.stat().st_size > 512*1024:
        with log_path.open("rb") as previous:
            previous.seek(-128*1024, 2)
            tail = previous.read().partition(b"\n")[2]
        log_path.write_bytes(tail)
    log = log_path.open("ab", buffering=0)
    flags = 0
    kwargs: dict[str, Any] = {}
    child_env = os.environ.copy()
    child_env["PYTHONUNBUFFERED"] = "1"
    if low_resource:
        # Use a bounded parallel budget: fast on capable servers without letting
        # OpenMP/BLAS create an unbounded pool alongside LightGBM/CatBoost.
        threads = max(1, min(4, (os.cpu_count() or 2) - 1))
        if thread_limit is not None:
            threads = max(1, min(threads, int(thread_limit)))
        child_env["SHADRUBIKA_AI_THREADS"] = str(threads)
        for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "LIGHTGBM_NUM_THREADS"):
            child_env[key] = str(threads)
    if os.name == "nt":
        flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(subprocess, "DETACHED_PROCESS", 0)
    else:
        kwargs["start_new_session"] = True
    try:
        process = subprocess.Popen(
            command, cwd=str(ROOT), stdin=subprocess.DEVNULL, stdout=log,
            stderr=subprocess.STDOUT, close_fds=True, creationflags=flags,
            env=child_env, **kwargs,
        )
        try:
            log_event("process_spawned", source="dashboard_ai",
                      message=f"Spawned {Path(command[1]).name if len(command) > 1 else command[0]}",
                      pid=process.pid, script=Path(command[1]).name if len(command) > 1 else None,
                      log_file=str(log_path), low_resource=bool(low_resource))
        except Exception:
            pass
        return process
    except Exception as exc:
        try:
            log_event("process_spawn_failed", source="dashboard_ai", level="error",
                      message=f"{type(exc).__name__}: {exc}",
                      script=Path(command[1]).name if len(command) > 1 else None,
                      log_file=str(log_path), error_type=type(exc).__name__)
        except Exception:
            pass
        raise
    finally:
        log.close()


def _stop_pid(pid: int) -> None:
    if not _pid_alive(pid):
        return
    if os.name == "nt":
        result = subprocess.run(["taskkill.exe", "/PID", str(pid), "/T", "/F"],
                                capture_output=True, text=True, timeout=15, check=False)
        if result.returncode not in (0, 128):
            raise AIAPIError((result.stderr or result.stdout or "Could not stop process").strip())
    else:
        os.kill(pid, signal.SIGTERM)


def _tail(path: Path, limit: int = 18) -> str:
    try:
        # Status polling must not reread an entire long-running worker log.
        with path.open("rb") as stream:
            offset = max(0, stream.seek(0, os.SEEK_END) - 64 * 1024)
            stream.seek(offset)
            tail = stream.read(64 * 1024)
        if offset and b"\n" in tail:
            tail = tail.split(b"\n", 1)[1]
        lines = tail.decode("utf-8", errors="replace").splitlines()
        return "\n".join(lines[-limit:])
    except OSError:
        return ""


def _training_control() -> dict[str, Any]:
    meta = _read_json(_TRAIN_PROCESS) or {}
    progress = _read_json(_TRAIN_PROGRESS) or {}
    pid = int(meta.get("pid") or 0)
    running = _pid_alive(pid)
    now_ms = int(time.time() * 1000)
    started_at = int(meta.get("started_at_ms") or 0)
    updated_at = int(progress.get("updated_at_ms") or 0)
    progress_age = max(0, (now_ms - updated_at) // 1000) if updated_at else None
    progress_status = str(progress.get("status") or meta.get("status") or "idle")
    if running:
        status = "stalled" if progress_age is not None and progress_age >= 90 else "running"
    else:
        status = "interrupted" if progress_status in {"starting", "running", "queued"} else progress_status
    return {"status": status, "running": running, "pid": pid or None,
            "started_at_ms": started_at or None, "elapsed_seconds": max(0, (now_ms - started_at) // 1000) if started_at else None,
            "progress_age_seconds": progress_age, "days": progress.get("days", meta.get("days")),
            "progress": progress, "log_file": str(_OUTPUT / "dual_training.log"),
            "log_tail": _tail(_OUTPUT / "dual_training.log", 35)}


def _walkforward_control() -> dict[str, Any]:
    meta = _read_json(_WALKFORWARD_PROCESS) or {}
    progress = _read_json(_WALKFORWARD_PROGRESS) or {}
    pid = int(meta.get("pid") or 0)
    running = _pid_alive(pid)
    now_ms = int(time.time() * 1000)
    started_at = int(meta.get("started_at_ms") or 0)
    updated_at = int(progress.get("updated_at_ms") or 0)
    progress_age = max(0, (now_ms - updated_at) // 1000) if updated_at else None
    progress_status = str(progress.get("status") or meta.get("status") or "idle")
    report = _read_json(_OUTPUT / "walkforward_replay_report.json") or {}
    if report.get("model_version") != MODEL_VERSION:
        report = {}
    reports = {}
    for mode in ("receipt_time", "event_time"):
        previous = _read_json(_OUTPUT / f"walkforward_{mode}_report.json") or {}
        if previous.get("model_version") == MODEL_VERSION:
            reports[mode] = previous
    if report:
        reports.setdefault("event_time" if report.get("event_time") else "receipt_time", report)
    for snapshot in reports.values():
        snapshot["series"] = {sid: item for sid, item in snapshot.get("series", {}).items()
                              if sid in SERIES and config.profile(sid).matches(item)}
    if not running and report and int(report.get("completed_at_ms") or 0) > updated_at:
        progress_status = report.get("status", "idle")
        progress = {"status": progress_status, "message": "Historical replay report available"}
    if running:
        status = "stalled" if progress_age is not None and progress_age >= 300 else "running"
    else:
        status = "interrupted" if progress_status in {"starting", "running", "queued", "stopping"} else progress_status
    return {
        "status": status, "running": running, "pid": pid or None,
        "started_at_ms": started_at or None,
        "elapsed_seconds": max(0, (now_ms - started_at) // 1000) if started_at else None,
        "progress_age_seconds": progress_age,
        "days": progress.get("days", meta.get("days")),
        "progress": progress,
        "report": report,
        "reports": reports,
        "event_time": bool(meta.get("event_time")),
        "log_file": str(_OUTPUT / "walkforward_replay.log"),
        "log_tail": _tail(_OUTPUT / "walkforward_replay.log", 35),
    }


def _validate_scope(series_ids):
    """Accept internal series IDs or canonical graph names; return internal IDs."""
    if series_ids is None:
        return None
    if not isinstance(series_ids, list) or not series_ids:
        raise AIAPIError("Invalid series selection")
    normalized = []
    for value in series_ids:
        resolved = resolve_series(value) if isinstance(value, str) else None
        if not isinstance(value, str) or resolved not in SERIES:
            raise AIAPIError("Invalid series selection")
        normalized.append(resolved)
    if len(set(normalized)) != len(normalized):
        raise AIAPIError("Invalid series selection")
    return normalized


def _start_walkforward(days: int, *, event_time: bool = False, series_ids=None) -> dict[str, Any]:
    series_ids = _validate_scope(series_ids)
    scope_names = _scope_graph_names(series_ids)
    if not 30 <= days <= 365:
        raise AIAPIError("Walk-forward history must be between 30 and 365 days")
    with _CONTROL_LOCK:
        if _training_control()["running"]:
            raise AIAPIError("Wait for batch model training to finish before starting historical replay.")
        if _walkforward_control()["running"]:
            raise AIAPIError("Walk-forward historical replay is already running.")
        _OUTPUT.mkdir(parents=True, exist_ok=True)
        _write_json(_WALKFORWARD_PROGRESS, {
            "status": "starting", "phase": "launching_process", "percent": 1,
            "days": days, "message": "Launching isolated causal historical replay",
            "updated_at_ms": int(time.time() * 1000),
        })
        command = [
            sys.executable, "-u", str(ROOT / "run_ai_walkforward_replay.py"),
            "--days", str(days), "--root", str(ROOT),
            "--progress-file", str(_WALKFORWARD_PROGRESS),
        ]
        if event_time:
            command.append("--event-time")
        for sid in series_ids or ():
            command.extend(["--series", sid])
        try:
            process = _spawn(
                command, _OUTPUT / "walkforward_replay.log",
                low_resource=True, thread_limit=1,
            )
        except Exception as exc:
            _write_json(_WALKFORWARD_PROGRESS, {
                "status": "failed", "phase": "spawn_failed", "percent": 0,
                "days": days, "error": f"{type(exc).__name__}: {exc}",
                "message": "Could not launch walk-forward replay",
            })
            _control_log("walkforward_spawn_failed", f"{type(exc).__name__}: {exc}",
                         scope=series_ids, level="error", days=days)
            raise
        meta = {
            "pid": process.pid, "started_at_ms": int(time.time() * 1000),
            "days": days, "status": "running", "event_time": event_time,
            "graph_names": scope_names,
        }
        _write_json(_WALKFORWARD_PROCESS, meta)
        _control_log("walkforward_started", "Walk-forward historical replay launched",
                     scope=series_ids, days=days, event_time=bool(event_time),
                     pid=process.pid, graph_names=scope_names)
        return {"ok": True, "walkforward": meta}


def _stop_walkforward() -> dict[str, Any]:
    with _CONTROL_LOCK:
        control = _walkforward_control()
        if not control["running"] or not control["pid"]:
            return {"ok": True, "status": "not_running"}
        _stop_pid(int(control["pid"]))
        meta = _read_json(_WALKFORWARD_PROCESS) or {}
        _write_json(_WALKFORWARD_PROGRESS, {
            "status": "stopping", "phase": "stopping",
            "percent": int((control.get("progress") or {}).get("percent") or 0),
            "days": control.get("days"),
            "message": "Stop requested; completed historical segments remain safely stored",
        })
        _control_log("walkforward_stopping", "Walk-forward stop requested",
                     scope=meta.get("graph_names"), pid=control.get("pid"))
        return {"ok": True, "status": "stopping"}


def _find_worker_pid() -> int | None:
    """Find a worker started by the batch launcher before PID tracking was added."""
    try:
        if os.name == "nt":
            script = ("$self=$PID; $p=Get-CimInstance Win32_Process | Where-Object { "
                      "$_.ProcessId -ne $self -and $_.CommandLine -and "
                      "($_.CommandLine -match 'run_ai_dual_worker[.]py' -or "
                      "$_.CommandLine -match 'ai_engine[.]dual_worker') } | "
                      "Select-Object -First 1 -ExpandProperty ProcessId; "
                      "if ($p) { [int]$p }")
            result = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
                                    capture_output=True, text=True, timeout=5, check=False)
            value = (result.stdout or "").strip()
            return int(value) if result.returncode == 0 and value.isdigit() else None
        result = subprocess.run(["ps", "-eo", "pid=,args="], capture_output=True, text=True, timeout=5, check=False)
        for line in (result.stdout or "").splitlines():
            if "run_ai_dual_worker.py" in line or "-m ai_engine.dual_worker" in line:
                parts = line.strip().split(None, 1)
                if parts and parts[0].isdigit() and int(parts[0]) != os.getpid():
                    return int(parts[0])
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    return None


def _worker_control() -> dict[str, Any]:
    meta = _read_json(_WORKER_PID) or {}
    worker_status = _read_json(_OUTPUT / "dual_worker_status.json") or {}
    pid = int(meta.get("pid") or 0)
    running = _pid_alive(pid)
    if not running:
        now_ms = int(time.time() * 1000)
        last_scan_ms = int(meta.get("last_scan_ms") or 0)
        if now_ms - last_scan_ms >= 30_000:
            discovered = _find_worker_pid()
            if discovered:
                pid = discovered
                running = True
                _write_json(_WORKER_PID, {"pid": pid, "started_at_ms": meta.get("started_at_ms") or now_ms, "discovered": True})
            else:
                _write_json(_WORKER_PID, {"pid": 0, "last_scan_ms": now_ms})
    now_ms = int(time.time() * 1000)
    last_cycle_timestamp = int(worker_status.get("timestamp_ms") or 0) or None
    heartbeat_timestamp = int(worker_status.get("heartbeat_timestamp_ms") or last_cycle_timestamp or 0) or None
    heartbeat_age = max(0, now_ms - heartbeat_timestamp) if heartbeat_timestamp else None
    cycle_age = max(0, now_ms - last_cycle_timestamp) if last_cycle_timestamp else None
    auto_training_progress = _read_json(_OUTPUT / "dual_worker_training_progress.json") or {}
    auto_training = worker_status.get("auto_training") or {}
    training_in_progress = auto_training.get("status") == "running"
    watcher_stale = bool(running and heartbeat_age is not None and heartbeat_age >= 60_000 and not training_in_progress)
    status = ("stalled" if watcher_stale else "running") if running else ("stale" if cycle_age is not None and cycle_age < 10 * 60_000 else "stopped")
    return {"status": status, "running": running, "watcher_stale": watcher_stale,
            "pid": pid or None, "started_at_ms": meta.get("started_at_ms"),
            "last_cycle_timestamp_ms": last_cycle_timestamp,
            "last_cycle_age_ms": cycle_age,
            "heartbeat_timestamp_ms": heartbeat_timestamp,
            "heartbeat_age_ms": heartbeat_age,
            "last_source_check_ms": worker_status.get("last_source_check_ms"),
            "source_watch_status": worker_status.get("source_watch_status"),
            "last_source_check_error": worker_status.get("last_source_check_error"),
            "worker": worker_status,
            "auto_training_progress": auto_training_progress,
            "log_tail": _tail(_OUTPUT / "dual_worker.log")}


def _model_artifact_status(report: dict[str, Any] | None) -> dict[str, Any]:
    """Cheap filesystem validation for the four batch artifacts shown in model cards."""
    result: dict[str, Any] = {}
    for sid in SERIES:
        result[sid] = {}
        for model_key in config.profile(sid).tree_models:
            try:
                path = model_artifact_path(_OUTPUT, sid, model_key, report)
                stat = path.stat()
                result[sid][model_key] = {
                    "exists": True,
                    "size_bytes": int(stat.st_size),
                    "modified_at_ms": int(stat.st_mtime * 1000),
                    "relative_path": str(path.relative_to(_OUTPUT.resolve()))
                    if path.is_absolute() else str(path),
                }
            except (OSError, ValueError):
                result[sid][model_key] = {"exists": False, "size_bytes": 0, "modified_at_ms": None}
            river_path = active_state(_OUTPUT, report) / f"river_{sid.lower()}_{model_key}_v5.joblib"
            try:
                river_stat = river_path.stat()
                result[sid].setdefault("river", {})[model_key] = {
                    "exists": True,
                    "size_bytes": int(river_stat.st_size),
                    "modified_at_ms": int(river_stat.st_mtime * 1000),
                }
            except OSError:
                result[sid].setdefault("river", {})[model_key] = {
                    "exists": False, "size_bytes": 0, "modified_at_ms": None,
                }
    return result


def _start_training(days: int, series_ids=None) -> dict[str, Any]:
    series_ids = _validate_scope(series_ids)
    scope_names = _scope_graph_names(series_ids)
    if not 30 <= days <= 365:
        raise AIAPIError("Training window must be between 30 and 365 days")
    with _CONTROL_LOCK:
        if _training_control()["running"]:
            raise AIAPIError("Training is already running")
        if _worker_control()["running"]:
            raise AIAPIError("Stop the AI Worker before retraining. This prevents model files changing while predictions are being generated.")
        if _walkforward_control()["running"]:
            raise AIAPIError("Wait for the historical walk-forward replay to finish before batch retraining.")
        _OUTPUT.mkdir(parents=True, exist_ok=True)
        _write_json(_TRAIN_PROGRESS, {"status": "starting", "phase": "launching_process", "percent": 1,
                                      "days": days, "message": "Launching isolated training process", "updated_at_ms": int(time.time() * 1000)})
        command = [sys.executable, "-u", str(ROOT / "run_ai_training_job.py"), "--days", str(days),
                   "--root", str(ROOT), "--progress-file", str(_TRAIN_PROGRESS)]
        for sid in series_ids or ():
            command.extend(["--series", sid])
        try:
            process = _spawn(command, _OUTPUT / "dual_training.log", low_resource=True)
        except Exception as exc:
            _write_json(_TRAIN_PROGRESS, {"status": "failed", "phase": "spawn_failed", "percent": 0,
                                          "days": days, "error": f"{type(exc).__name__}: {exc}",
                                          "message": "Could not launch training process"})
            _control_log("training_spawn_failed", f"{type(exc).__name__}: {exc}",
                         scope=series_ids, level="error", days=days)
            raise
        meta = {"pid": process.pid, "started_at_ms": int(time.time() * 1000), "days": days,
                "status": "running", "series_ids": series_ids or list(SERIES_ORDER),
                "graph_names": scope_names}
        _write_json(_TRAIN_PROCESS, meta)
        _write_json(_TRAIN_PROGRESS, {"status": "running", "phase": "launching_process", "percent": 1,
                                      "days": days, "message": "Training process launched",
                                      "updated_at_ms": int(time.time() * 1000),
                                      "graph_names": scope_names})
        _control_log("training_started", "Batch model training launched", scope=series_ids,
                     days=days, pid=process.pid, series_ids=series_ids or list(SERIES_ORDER),
                     graph_names=scope_names)
        return {"ok": True, "training": meta}


def _stop_training() -> dict[str, Any]:
    with _CONTROL_LOCK:
        control = _training_control()
        if not control["running"] or not control["pid"]:
            return {"ok": True, "status": "not_running"}
        _stop_pid(int(control["pid"]))
        meta = _read_json(_TRAIN_PROCESS) or {}
        _write_json(_TRAIN_PROGRESS, {"status": "stopped", "phase": "stopped", "percent": 0,
                                      "message": "Training stopped by dashboard", "updated_at_ms": int(time.time() * 1000)})
        _control_log("training_stopped", "Training stop requested", level="warning",
                     scope=meta.get("graph_names") or meta.get("series_ids"),
                     pid=control.get("pid"))
        return {"ok": True, "status": "stopped"}


def _start_worker(days: int, interval: int) -> dict[str, Any]:
    if not 30 <= days <= 365 or not 5 <= interval <= 300:
        raise AIAPIError("Worker days must be 30–365 and source-check interval must be 5–300 seconds")
    with _CONTROL_LOCK:
        if _worker_control()["running"]:
            return {"ok": True, "status": "already_running"}
        report = _read_json(_OUTPUT / "dual_training_report.json")
        if (not report or report.get("status") != "ready_for_shadow"
                or int(report.get("model_version", 0)) != MODEL_VERSION
                or int(report.get("feature_version", 0)) != FEATURE_VERSION):
            raise AIAPIError("Train LightGBM and CatBoost first, then start the online worker")
        compatible = {item["series_id"] for item in report.get("series", [])
                      if item.get("series_id") in SERIES and config.profile(item["series_id"]).matches(item)}
        if not compatible:
            raise AIAPIError("No compatible trained graph; train the configured candidates first")
        for sid in compatible:
            if sid in report.get("unavailable", {}):
                continue
            for model_key in config.profile(sid).tree_models:
                model_file = model_artifact_path(_OUTPUT, sid, model_key, report)
                if not model_file.is_file():
                    raise AIAPIError(f"Required trained model is missing: {model_file.name}")
                generation = str(series_generation(report, sid) or "")
                if generation:
                    try:
                        artifact = joblib.load(model_file)
                    except Exception as exc:
                        raise AIAPIError(f"Could not load {sid}/{model_key}: {type(exc).__name__}: {exc}") from exc
                    if not isinstance(artifact, dict):
                        raise AIAPIError(f"Invalid model artifact payload for {sid}/{model_key}")
                    if artifact.get("model_generation_id") != generation:
                        raise AIAPIError(
                            f"Model generation mismatch for {sid}/{model_key}. "
                            "Retrain both signals before starting the worker."
                        )
                    if (int(artifact.get("model_version", -1)) != MODEL_VERSION
                            or int(artifact.get("feature_version", -1)) != FEATURE_VERSION
                            or not config.profile(sid).matches(artifact)
                            or artifact.get("series_id") != sid
                            or artifact.get("model_key") != model_key):
                        raise AIAPIError(f"Model artifact contract mismatch for {sid}/{model_key}")
        command = [sys.executable, str(ROOT / "run_ai_dual_worker.py"), "--days", str(days), "--interval", str(interval)]
        process = _spawn(command, _OUTPUT / "dual_worker.log", low_resource=True)
        _write_json(_WORKER_PID, {"pid": process.pid, "started_at_ms": int(time.time() * 1000)})
        _control_log("worker_started", "AI live worker launched", days=days,
                     interval_seconds=interval, pid=process.pid, graph_names=list(GRAPH_NAMES.values()))
        return {"ok": True, "status": "starting", "pid": process.pid}


def _stop_worker() -> dict[str, Any]:
    with _CONTROL_LOCK:
        control = _worker_control()
        if not control["running"] or not control["pid"]:
            return {"ok": True, "status": "not_running"}
        _stop_pid(int(control["pid"]))
        _control_log("worker_stopping", "AI live worker stop requested", level="warning",
                     pid=control.get("pid"))
        return {"ok": True, "status": "stopping"}


def _body(handler, maximum: int = 2 * 1024 * 1024) -> dict[str, Any]:
    try:
        length = int(handler.headers.get("Content-Length") or 0)
    except (TypeError, ValueError) as exc:
        raise AIAPIError("Invalid Content-Length") from exc
    if length < 0 or length > maximum:
        raise AIAPIError("Request body is too large")
    try:
        payload = json.loads(handler.rfile.read(length).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AIAPIError("Request body must be valid JSON") from exc
    if not isinstance(payload, dict):
        raise AIAPIError("Request body must be a JSON object")
    return payload


def _canonical(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    from collector_v4.grid import canonical_rows_by_time
    return canonical_rows_by_time(rows, model_time=True)


def _generate_holdout_replay(
    series_id: str,
    requested_slots: list[int],
    registry: dict[str, dict[str, Any]],
    report: dict[str, Any] | None,
    source_cache: dict[str, list[dict[str, Any]]],
    state: AIStateStore,
) -> dict[str, Any]:
    """Generate missing chart points only inside the model's untouched chronological holdout.

    The trained model was fit before its calibration and holdout windows. Replaying only
    the recorded holdout interval is therefore a valid out-of-sample historical forecast;
    it does not fit on, or learn from, the target values being displayed.
    """
    if (not report or report.get("status") != "ready_for_shadow"
            or int(report.get("model_version", 0)) != MODEL_VERSION
            or int(report.get("feature_version", 0)) != FEATURE_VERSION):
        return {"generated": 0, "reason": "current_model_generation_report_unavailable"}
    series_report = next((item for item in report.get("series", []) if item.get("series_id") == series_id), None)
    if not series_report:
        return {"generated": 0, "reason": "series_training_report_missing"}
    model_key = str(series_report.get("winner_by_selection_pinball") or series_report.get("winner_by_holdout_pinball") or "")
    model_meta = (series_report.get("models") or {}).get(model_key) or {}
    if model_key not in {"lightgbm", "catboost"}:
        return {"generated": 0, "reason": "winning_candidate_missing"}
    holdout_start = int(model_meta.get("holdout_start_timestamp_ms") or 0)
    holdout_end = int(model_meta.get("holdout_end_timestamp_ms") or 0)
    eligible = [slot for slot in requested_slots if holdout_start <= slot <= holdout_end]
    if not eligible:
        return {"generated": 0, "reason": "requested_window_outside_model_holdout",
                "holdout_start_timestamp_ms": holdout_start, "holdout_end_timestamp_ms": holdout_end}

    model_path = model_artifact_path(ROOT / "data" / "ai_engine", series_id, model_key, report)
    if not model_path.is_file():
        return {"generated": 0, "reason": f"trained_model_missing:{model_path.name}"}
    own_rows = source_cache.get(series_id, [])
    if not own_rows:
        return {"generated": 0, "reason": "no_source_rows_for_replay"}

    own_ts = np.asarray([int(row["timestamp_ms"]) for row in own_rows], dtype=np.int64)
    own_values = np.asarray([float(row["value"]) for row in own_rows], dtype=np.float64)
    from ai_engine.normal_context import build_context
    gap = config.profile(series_id).max_sample_gap_seconds
    breaks = source_breaks(own_rows, gap)
    context = build_context(own_ts, own_values, breaks=breaks if gap else None, observations=own_rows)
    own_log = np.log1p(context.clean)
    # Native WAN replay uses real observation slots as both origins and targets.
    index_by_ts = {int(timestamp): index for index, timestamp in enumerate(own_ts)}
    own_map = context.raw
    actual_by_ts = {int(row["timestamp_ms"]): float(row["value"]) for row in own_rows}
    peer_by_ts = None

    try:
        from ai_engine.generation_state import verify_candidate
        verify_candidate(model_path, report, series_id, model_key)
        payload = joblib.load(model_path)
        if not config.profile(series_id).matches(payload) or payload.get("model_generation_id") != series_generation(report, series_id):
            return {"generated": 0, "reason": "model_profile_or_generation_mismatch"}
        if payload.get("model_version") != MODEL_VERSION:
            return {"generated": 0, "reason": "model_version_mismatch"}
        if int(payload.get("feature_version", -1)) != FEATURE_VERSION:
            return {"generated": 0, "reason": "feature_schema_mismatch"}
        if payload.get("series_id") != series_id or payload.get("model_key", model_key) != model_key:
            return {"generated": 0, "reason": "model_series_identity_mismatch"}
        model = payload["models"]
        pad50 = float(payload.get("pad50_log", 0.0))
        pad80 = float(payload.get("pad80_log", 0.0))
    except Exception as exc:
        return {"generated": 0, "reason": f"model_load_failed:{type(exc).__name__}:{exc}"}

    replay_rows: list[dict[str, Any]] = []
    for target in eligible:
        if gap:
            index = index_by_ts.get(int(target))
            if index is None or index < 1 or int(target) not in actual_by_ts or int(target) in breaks:
                continue
            origin = int(own_ts[index - 1])
            if int(target) - STEP_MS - context.source_times.get(origin, origin) > gap * 1000:
                continue
            from ai_engine.model import _irregular_feature_vector
            vector = np.asarray([
                _irregular_feature_vector(own_ts, own_log, int(target), own_map, context, gap)
            ], dtype=np.float32)
        else:
            origin = int(target) - STEP_MS
            index = index_by_ts.get(origin)
            if index is None or index < 60 or int(target) not in actual_by_ts:
                continue
            history_ts = own_ts[index - 60:index + 1]
            if not feature_window_ready(history_ts, breaks=breaks) or target in breaks:
                continue
            vector = np.asarray([_feature_vector(own_ts, own_log, index, peer_by_ts, own_map, context)], dtype=np.float32)
        quantiles = predict_quantiles(model_key, model, vector)
        q10 = float(quantiles[0.10][0]); q25 = float(quantiles[0.25][0])
        q50 = float(quantiles[0.50][0]); q75 = float(quantiles[0.75][0]); q90 = float(quantiles[0.90][0])
        sigma = max((q90 - q10) / 2.563, 0.015)
        actual = actual_by_ts[int(target)]
        actual_log = math.log1p(max(actual, 0.0))
        replay_rows.append({
            "target_timestamp_ms": int(target), "forecast_origin_ms": int(origin),
            "expected_log": q50,
            "lower_50_log": q25 - pad50, "upper_50_log": q75 + pad50,
            "lower_80_log": q10 - pad80, "upper_80_log": q90 + pad80,
            "model_z": (actual_log - q50) / sigma,
            "actual": actual, "model_version": MODEL_VERSION,
        })
    persisted = state.upsert_historical_holdout(series_id, replay_rows)
    return {"generated": int(persisted), "model_key": model_key,
            "holdout_start_timestamp_ms": holdout_start, "holdout_end_timestamp_ms": holdout_end,
            "method": "strict_chronological_holdout_no_future_features"}


def _filter_expired(curves, now, clock=()):
    removed = set()
    for key, rows in curves.items():
        valid = [point for point in rows if point.get("status") != "FORECAST_PENDING"
                 or is_current(point.get("forecast_origin_ms"), now, *clock)]
        if len(valid) != len(rows):
            removed.add(key)
            curves[key] = valid
    return removed


def _candidate_model_curves(series_id: str, requested_slots: list[int],
                            dual_state: DualStateStore, include_future: bool,
                            latest_timestamp_ms: int | None = None,
                            walkforward_state: DualStateStore | None = None, clock=()) -> dict[str, list[dict[str, Any]]]:
    if not requested_slots:
        return {key: [] for key in config.profile(series_id).tree_models}
    low, requested_high = min(requested_slots), max(requested_slots)
    # Live charts can refresh their AI overlay faster than the raw dashboard snapshot.
    # Extend the settled query to Collector's latest slot and anchor the future horizon
    # there, so the browser's 120-second source poll cannot freeze AI at page-load time.
    high = max(requested_high, int(latest_timestamp_ms or requested_high))
    live_curves = {
        model_key: dual_state.chart_points(
            series_id, model_key, low, high, high,
            model_version=MODEL_VERSION, include_future=include_future,
            future_limit=10, freshness_ms=10 * 60_000,
        )
        for model_key in config.profile(series_id).tree_models
    }
    _filter_expired(live_curves, int(time.time()*1000), clock)
    if walkforward_state is None:
        return live_curves
    combined: dict[str, list[dict[str, Any]]] = {}
    for model_key in config.profile(series_id).tree_models:
        historical = walkforward_state.chart_points(
            series_id, model_key, low, high, high,
            model_version=MODEL_VERSION, include_future=False,
        )
        by_timestamp = {int(point["timestamp_ms"]): point for point in historical}
        for point in live_curves[model_key]:
            timestamp = int(point["timestamp_ms"])
            # Strict walk-forward replay supersedes the one-window holdout replay;
            # genuinely settled/live candidate records still take precedence.
            if point.get("source_kind") == "live_candidate" or timestamp not in by_timestamp:
                replay = by_timestamp.get(timestamp)
                if replay and replay.get("source_kind") == "walkforward_replay":
                    point = dict(point, walkforward_point=replay)
                by_timestamp[timestamp] = point
        combined[model_key] = [by_timestamp[key] for key in sorted(by_timestamp)]
    return combined


def _source_model_rows(graph: dict[str, Any], latest_timestamp_ms: int) -> list[dict[str, Any]]:
    """Read the same eligible Hot/Cold observations as the worker and canonicalize to 2-minute slots."""
    lower_ms = int(latest_timestamp_ms) - 51 * 86_400_000
    rows, _audit = read_graph_points(
        graph, project_root=ROOT, lower_ms=lower_ms, upper_ms=int(latest_timestamp_ms),
    )
    selected = _canonical(rows)
    output: list[dict[str, Any]] = []
    for row in selected:
        timestamp = int(row.get("baseline_slot_timestamp_ms") or row["timestamp_ms"])
        value = float(row["value"])
        if timestamp > 0 and math.isfinite(value) and value >= 0:
            output.append({**row, "timestamp_ms": timestamp, "value": value})
    return output


def _build_live_preview_bundle(
    registry: dict[str, dict[str, Any]],
    latest_by_series: dict[str, int | None],
    dual_state: DualStateStore,
) -> dict[str, Any]:
    """Build read-only, current-origin forecasts when the background worker lags the live source.

    Preview points are never persisted and never train River. The normal worker remains
    the only writer/learner; this path only keeps the chart current while it catches up.
    """
    series_order = tuple(sid for sid in latest_by_series if sid in registry)

    source_slots = tuple(
        model_slot(int(latest_by_series[sid]), registry[sid]) if latest_by_series.get(sid) else 0
        for sid in series_order
    )
    report = _read_json(ROOT / "data" / "ai_engine" / "dual_training_report.json") or {}
    if report.get("isolated_state"):
        online = active_state(ROOT / "data" / "ai_engine", report)
        if dual_state.path.parent != online:
            dual_state = DualStateStore(online / "dual_comparison_v5.sqlite")
    model_files: list[tuple[str, int, int]] = []
    for sid in series_order:
        for model_key in config.profile(sid).tree_models:
            try:
                path = model_artifact_path(ROOT / "data" / "ai_engine", sid, model_key, report)
            except ValueError:
                continue
            try:
                stat = path.stat()
                model_files.append((str(path), int(stat.st_mtime_ns), int(stat.st_size)))
            except OSError:
                model_files.append((str(path), 0, 0))
            river_path = active_state(ROOT / "data" / "ai_engine", report) / f"river_{sid.lower()}_{model_key}_v5.joblib"
            try:
                stat = river_path.stat()
                model_files.append((str(river_path), int(stat.st_mtime_ns), int(stat.st_size)))
            except OSError:
                model_files.append((str(river_path), 0, 0))
    source_file_versions: list[tuple[str, int, int]] = []
    for sid in series_order:
        store = GraphStore(registry[sid], root=ROOT/"data"/"graphs", initialize=False)
        for path in (store.hot_path, Path(str(store.hot_path)+"-wal"),
                     store.cold_path, Path(str(store.cold_path)+"-wal")):
            try:
                stat = path.stat()
                source_file_versions.append((str(path), int(stat.st_mtime_ns), int(stat.st_size)))
            except OSError:
                source_file_versions.append((str(path), 0, 0))
    for file in (dual_state.path,Path(str(dual_state.path)+"-wal"),
                 *(ROOT/"data"/"quality"/sid/key/"quality.json" for sid in series_order for key in config.profile(sid).tree_models)):
        try:
            model_files.append((str(file),file.stat().st_mtime_ns,0))
        except OSError:
            pass
    cache_key = (MODEL_VERSION, *source_slots, *model_files, *source_file_versions)

    with _LIVE_PREVIEW_LOCK:
        cached = _LIVE_PREVIEW_CACHE.get(cache_key)
        if cached is not None:
            return {
                "models": {
                    sid: {key: [dict(point) for point in points] for key, points in model_map.items()}
                    for sid, model_map in cached["models"].items()
                },
                "reasons": dict(cached["reasons"]),
                "generated_at_ms": cached["generated_at_ms"],
                "cache_hit": True,
            }

        source_rows: dict[str, list[dict[str, Any]]] = {}
        for sid in series_order:
            latest = latest_by_series.get(sid)
            try:
                source_rows[sid] = _source_model_rows(registry[sid], int(latest)) if latest else []
            except Exception:
                source_rows[sid] = []

        result: dict[str, Any] = {
            "models": {sid: {key: [] for key in config.profile(sid).tree_models} for sid in series_order},
            "reasons": {}, "generated_at_ms": int(time.time() * 1000), "cache_hit": False,
        }
        for sid in series_order:
            if not latest_by_series.get(sid):
                result["reasons"][sid] = "source_latest_unavailable"
                continue
            own = source_rows[sid]
            gap = config.profile(sid).max_sample_gap_seconds
            if not own or (len(own) < 2 if gap else len(own) < 61):
                result["reasons"][sid] = ("insufficient_native_history" if gap
                                          else "insufficient_history_for_61_point_live_features")
                continue
            own_ts = [int(row["timestamp_ms"]) for row in own]
            own_values = [float(row["value"]) for row in own]
            from ai_engine.normal_context import build_context
            breaks = source_breaks(own, gap)
            context = build_context(own_ts,own_values, breaks=breaks if gap else None, observations=own)
            normal_values = context.clean
            if not gap and not feature_window_ready(own_ts, gap, breaks):
                result["reasons"][sid] = "last_61_source_slots_are_not_contiguous"
                continue
            latest = own_ts[-1]
            if not is_current(latest, int(time.time()*1000), *graph_timing(registry[sid])):
                result["reasons"][sid] = "source_stale"
                continue

            for model_key in config.profile(sid).tree_models:
                try:
                    model_path = model_artifact_path(ROOT / "data" / "ai_engine", sid, model_key, report)
                except ValueError:
                    result["reasons"][sid] = f"invalid_artifact_path:{model_key}"
                    continue
                river_path = active_state(ROOT / "data" / "ai_engine", report) / f"river_{sid.lower()}_{model_key}_v5.joblib"
                if not model_path.is_file():
                    result["reasons"][sid] = f"missing_model_file:{model_path.name}"
                    continue
                try:
                    from ai_engine.generation_state import verify_candidate
                    verify_candidate(model_path,report,sid,model_key)
                    model_payload = joblib.load(model_path)
                    if not isinstance(model_payload, dict) or model_payload.get("models") is None:
                        raise ValueError("invalid_model_payload")
                    expected_generation = str(series_generation(report, sid) or "")
                    if expected_generation and model_payload.get("model_generation_id") != expected_generation:
                        raise ValueError("model_generation_mismatch")
                    if (int(model_payload.get("model_version", -1)) != MODEL_VERSION
                            or int(model_payload.get("feature_version", -1)) != FEATURE_VERSION
                            or not config.profile(sid).matches(model_payload)
                            or model_payload.get("series_id") != sid
                            or model_payload.get("model_key") != model_key):
                        raise ValueError("model_artifact_contract_mismatch")
                    pad50, pad80, calibration_n = dual_state.calibration_pads(
                        sid, model_key, model_version=MODEL_VERSION,
                        minimum_samples=config.profile(sid).online_calibration_samples,
                    )
                    if pad50 is None:
                        pad50 = float(model_payload.get("pad50_log", 0.0))
                    if pad80 is None:
                        pad80 = float(model_payload.get("pad80_log", 0.0))
                except Exception as exc:
                    result["reasons"][sid] = f"model_load_failed:{model_key}:{type(exc).__name__}"
                    continue

                river_model = None
                river_ready = False
                try:
                    from ai_engine.river_online import load_model, predict_correction
                    river_model, river_updates = load_model(river_path)
                    from ai_engine.adaptive import river_gain
                    gain = river_gain(model_payload,river_updates,dual_state,sid,model_key)
                    river_ready = bool(river_path.is_file() and river_updates > 0 and gain > 0)
                except Exception:
                    # Batch model prediction remains available when the optional
                    # River package/state is unavailable; never block the live chart.
                    predict_correction = lambda _model, _features: 0.0

                model_points: list[dict[str, Any]] = []
                try:
                    # Never synthesize a prediction for a target already observed.
                    working_ts = list(own_ts)
                    working_values = list(normal_values)
                    for step in range(1, 11):
                        origin = int(working_ts[-1])
                        features = live_feature_dict(
                            working_ts, working_values,
                            [], [], context=context, max_gap_seconds=gap,
                            irregular=bool(gap),
                        )
                        river_features = river_feature_dict(features, config.profile(sid).feature_names)
                        correction = (
                            gain * float(predict_correction(river_model, river_features))
                            if river_ready and river_model is not None else 0.0
                        )
                        prediction = predict_live_payload(
                            model_payload, model_key, features, correction,
                            pad50_override=float(pad50), pad80_override=float(pad80),
                        )
                        target = origin + STEP_MS
                        forecast_row = {
                            "target_timestamp_ms": target,
                            "forecast_origin_ms": int(own_ts[-1]) if gap else origin,
                            **prediction,
                            "actual": None,
                            "model_version": MODEL_VERSION,
                            "river_correction_log": correction,
                            "impulse_excluded": False,
                        }
                        point = DualStateStore._chart_point(
                            forecast_row, model_key, source_kind="live_preview",
                        )
                        point["river_applied"] = river_ready
                        point["preview_only"] = True
                        point["preview_generated_at_ms"] = result["generated_at_ms"]
                        point["calibration_samples"] = int(calibration_n)
                        model_points.append(point)
                        working_ts.append(target)
                        working_values.append(max(0.0, float(np.expm1(prediction["expected_log"]))))
                except Exception as exc:
                    result["reasons"][sid] = f"live_preview_failed:{model_key}:{type(exc).__name__}:{exc}"
                    continue
                from ai_engine.adaptive import preview_bands
                preview_bands(ROOT,sid,model_key,latest,series_generation(report, sid),
                              model_points[-10:],dict(zip(own_ts,own_values)))
                result["models"][sid][model_key] = model_points
            if sid not in result["reasons"]:
                result["reasons"][sid] = "current_source_preview_ready"

        _LIVE_PREVIEW_CACHE[cache_key] = {
            "models": {
                sid: {key: [dict(point) for point in points] for key, points in model_map.items()}
                for sid, model_map in result["models"].items()
            },
            "reasons": dict(result["reasons"]),
            "generated_at_ms": result["generated_at_ms"],
        }
        while len(_LIVE_PREVIEW_CACHE) > 8:
            _LIVE_PREVIEW_CACHE.pop(next(iter(_LIVE_PREVIEW_CACHE)))
        return result


def candidate_curves(payload: dict[str, Any]) -> dict[str, Any]:
    """Refresh model curves and provide a read-only current-source preview if the worker lags."""
    requested = payload.get("series_timestamps")
    if not isinstance(requested, dict) or not requested:
        raise AIAPIError("series_timestamps must be a non-empty object")
    if set(requested) - SERIES:
        unknown = sorted(set(requested) - SERIES)
        raise AIAPIError(f"Unsupported series: {', '.join(unknown)}")
    include_future = payload.get("include_future", True) is True
    normalized: dict[str, list[int]] = {}
    total = 0
    for sid, raw in requested.items():
        if not isinstance(raw, list):
            continue
        values = sorted({_canonical_slot(int(x)) for x in raw
                         if isinstance(x, (int, float)) and not isinstance(x, bool)
                         and math.isfinite(float(x)) and 0 < int(x) <= 9_007_199_254_740_991})
        if len(values) > 10_000:
            raise AIAPIError(f"Too many timestamps requested for {sid}")
        total += len(values)
        normalized[sid] = values
    if total > 20_000:
        raise AIAPIError("At most 20,000 timestamps may be requested")

    active_report = _read_json(_OUTPUT / "dual_training_report.json") or {}
    trained = {r["series_id"]: r for r in active_report.get("series", [])}
    dual_state = DualStateStore(active_state(_OUTPUT, active_report) / "dual_comparison_v5.sqlite")
    event_time = payload.get("event_time") is True
    walkforward_state = DualStateStore(replay_path(ROOT / "data" / "ai_engine", event_time))
    items: dict[str, Any] = {}
    registry: dict[str, dict[str, Any]] = {}
    latest_by_series: dict[str, int | None] = {sid: None for sid in normalized}
    worker_status = _read_json(ROOT / "data" / "ai_engine" / "dual_worker_status.json") or {}
    if include_future:
        try:
            registry = load_v4_registry(ROOT)
            for source_sid in normalized:
                if source_sid not in registry:
                    continue
                try:
                    now = int(time.time()*1000)
                    cutoff = due_slot(now, 0) if registry[source_sid].get("max_sample_gap_seconds") else now
                    latest_by_series[source_sid] = latest_eligible_timestamp_ms(
                        registry[source_sid], project_root=ROOT, before_ms=cutoff+1,
                    )
                except Exception:
                    latest_by_series[source_sid] = None
        except Exception:
            registry = {}

    preview_bundle: dict[str, Any] | None = None
    for sid, slots in normalized.items():
        if not slots:
            items[sid] = {
                "status": "no_timestamps", "models": {key: [] for key in config.profile(sid).tree_models},
                "future_horizon_points": 0, "future_points_by_model": {key: 0 for key in config.profile(sid).tree_models},
            }
            continue

        low, requested_high = min(slots), max(slots)
        source_latest = latest_by_series.get(sid) if include_future else None
        source_slot = model_slot(int(source_latest), registry[sid]) if source_latest else None
        chart_latest = max(requested_high, source_slot or requested_high)
        worker_series = (worker_status.get("series") or {}).get(sid) or {}
        worker_latest_raw = worker_series.get("latest_timestamp_ms")
        worker_latest = (
            int(worker_latest_raw)
            if isinstance(worker_latest_raw, (int, float)) and math.isfinite(float(worker_latest_raw))
            else None
        )
        worker_slot = _canonical_slot(worker_latest) if worker_latest else None
        worker_lag_slots = (
            max(0, (source_slot - worker_slot) // GRID_MS)
            if source_slot is not None and worker_slot is not None else None
        )
        worker_lag_ms = (
            max(0, source_slot - worker_slot)
            if source_slot is not None and worker_slot is not None else None
        )

        replay_ok = walkforward_state.replay_compatible(sid)
        profile_ok = sid in trained and config.profile(sid).matches(trained[sid])
        recovering = (include_future and worker_series.get("status") == "recovering_history"
                      and not worker_status.get("stopped_ms")
                      and 0 <= time.time()*1000 - (worker_status.get("heartbeat_timestamp_ms") or 0) < 120_000)
        models = _candidate_model_curves(
            sid, slots, dual_state, include_future and profile_ok and not recovering,
            latest_timestamp_ms=chart_latest,
            walkforward_state=walkforward_state if replay_ok else None, clock=graph_timing(registry.get(sid, {})),
        )
        future_counts = {
            key: sum(1 for point in points if point.get("status") == "FORECAST_PENDING")
            for key, points in models.items()
        }

        # A lagging/stopped worker must not freeze the model overlay. Generate a
        # non-persistent causal preview from the latest eligible Hot+Cold source
        # snapshot. The background worker remains the sole writer and River learner.
        needs_preview = bool(
            include_future and profile_ok and not recovering and registry and sid in registry and
            (
                worker_latest is None
                or (worker_lag_slots is not None and worker_lag_slots > 0)
                or any(future_counts.get(key, 0) < 10 for key in config.profile(sid).tree_models)
            )
        )
        preview_used = False
        preview_reason = None
        preview_generated_at_ms = None
        if needs_preview:
            if preview_bundle is None:
                preview_bundle = _build_live_preview_bundle(
                    registry, latest_by_series, dual_state,
                )
            preview_reason = (preview_bundle.get("reasons") or {}).get(sid)
            preview_generated_at_ms = preview_bundle.get("generated_at_ms")
            preview_models = (preview_bundle.get("models") or {}).get(sid) or {}
            for model_key in config.profile(sid).tree_models:
                existing_future = [p for p in models.get(model_key,[]) if p.get("status")=="FORECAST_PENDING"]
                if len(existing_future)==10 and all(p.get("forecast_origin_ms")==source_slot for p in existing_future):
                    continue
                preview_points = preview_models.get(model_key) or []
                if not preview_points:
                    continue
                # Preserve immutable settled ledger records. Replace only pending
                # future points with a preview calculated from the newest source.
                by_timestamp = {
                    int(point["timestamp_ms"]): point
                    for point in models.get(model_key, [])
                    if point.get("status") != "FORECAST_PENDING"
                }
                for point in preview_points:
                    timestamp = int(point["timestamp_ms"])
                    existing = by_timestamp.get(timestamp)
                    if existing is not None and existing.get("source_kind") == "live_candidate":
                        continue
                    by_timestamp[timestamp] = point
                models[model_key] = [by_timestamp[key] for key in sorted(by_timestamp)]
        now_ms = int(time.time()*1000)
        clock = graph_timing(registry.get(sid, {}))
        expired = _filter_expired(models, now_ms, clock)
        stale = bool(include_future and (expired or not is_current(source_slot, now_ms, *clock)))
        if include_future:
            for model_key, rows in models.items():
                models[model_key] = [p for p in rows if p.get("status")!="FORECAST_PENDING"
                    or (source_slot and p.get("forecast_origin_ms")==source_slot and
                        p["timestamp_ms"]>chart_latest)]
        future_counts = {k: sum(p.get("status") == "FORECAST_PENDING" for p in rows)
                         for k, rows in models.items()}
        preview_used = any(p.get("preview_only") and p.get("status")=="FORECAST_PENDING"
                           for rows in models.values() for p in rows)
        if not preview_used:
            preview_generated_at_ms = None
            if recovering:
                preview_reason = "recovering_history"
            elif stale:
                preview_reason = "source_stale"
            elif preview_reason == "current_source_preview_ready":
                preview_reason = None
        worker_status_timestamp = worker_status.get("timestamp_ms")
        worker_status_age_ms = None
        if isinstance(worker_status_timestamp, (int, float)) and math.isfinite(float(worker_status_timestamp)):
            worker_status_age_ms = max(0, int(time.time() * 1000) - int(worker_status_timestamp))

        items[sid] = {
            "status": "stale" if stale else "ready" if any(models.values()) else "waiting_for_model_worker",
            "stale": stale,
            "models": models,
            "future_horizon_points": max(future_counts.values(), default=0),
            "future_points_by_model": future_counts,
            "walkforward_metrics": {
                key: walkforward_state.walkforward_metrics(sid, key, low, requested_high, MODEL_VERSION)
                for key in config.profile(sid).tree_models if replay_ok
            },
            "walkforward_summary": dict(walkforward_state.walkforward_summary(sid, MODEL_VERSION),
                                        event_time=int(event_time)) if replay_ok else {},
            "model_version": MODEL_VERSION,
            "generated_at_ms": int(time.time() * 1000),
            "source_latest_timestamp_ms": chart_latest,
            "source_latest_slot_timestamp_ms": source_slot,
            "worker_latest_timestamp_ms": worker_latest,
            "worker_lag_ms": worker_lag_ms,
            "worker_lag_slots": worker_lag_slots,
            "worker_status_timestamp_ms": worker_status_timestamp,
            "worker_status_age_ms": worker_status_age_ms,
            "live_preview_used": preview_used,
            "live_preview_reason": preview_reason,
            "live_preview_generated_at_ms": preview_generated_at_ms,
        }
    return {"ok": True, "mode": "ai_candidate_curves", "items": items}


def shadow_curves(payload: dict[str, Any]) -> dict[str, Any]:
    requested = payload.get("series_timestamps")
    if not isinstance(requested, dict) or not requested:
        raise AIAPIError("series_timestamps must be a non-empty object")
    if set(requested) - SERIES:
        unknown = sorted(set(requested) - SERIES)
        raise AIAPIError(f"Unsupported series: {', '.join(unknown)}")
    normalized: dict[str, list[int]] = {}
    total = 0
    for sid, raw in requested.items():
        if not isinstance(raw, list):
            continue
        values = sorted({int(x) for x in raw if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x)) and 0 < int(x) <= 9_007_199_254_740_991})
        if len(values) > 10_000:
            raise AIAPIError(f"Too many timestamps requested for {sid}")
        total += len(values)
        normalized[sid] = values
    if total > 20_000:
        raise AIAPIError("At most 20,000 timestamps may be requested")
    online = active_state(ROOT / "data" / "ai_engine")
    state = AIStateStore(online / "ai_state_v5.sqlite")
    dual_state = DualStateStore(online / "dual_comparison_v5.sqlite")
    include_future = payload.get("include_future", True) is True
    items: dict[str, Any] = {}
    registry = load_v4_registry(ROOT)
    report_path = ROOT / "data" / "ai_engine" / "dual_training_report.json"
    try:
        training_report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else None
    except (OSError, ValueError):
        training_report = None
    source_cache: dict[str, list[dict[str, Any]]] = {}
    source_cache_loaded = False
    all_slots = [slot for values in normalized.values() for slot in values]
    replay_meta: dict[str, Any] = {}
    for sid, timestamps in normalized.items():
        if not timestamps:
            items[sid] = {"status": "no_timestamps", "points": []}
            continue
        slot_to_requested: dict[int, int] = {}
        for timestamp in timestamps:
            slot_to_requested[_canonical_slot(timestamp)] = timestamp
        requested_slots = sorted(slot_to_requested)
        clock = graph_timing(registry.get(sid, {}))
        model_curves = _candidate_model_curves(sid, requested_slots, dual_state, include_future, clock=clock)
        model_future_counts = {
            key: sum(1 for point in rows if point.get("status") == "FORECAST_PENDING")
            for key, rows in model_curves.items()
        }
        points = state.get_points(sid, requested_slots)
        points = [p for p in points if int(p["timestamp_ms"]) in slot_to_requested]
        present_slots = {int(point["timestamp_ms"]) for point in points}
        missing_slots = [slot for slot in requested_slots if slot not in present_slots]
        if missing_slots:
            if not source_cache_loaded:
                # Load requested source signals only when chart points are missing. Normal
                # refreshes with already persisted AI points do not rescan Collector V4.
                all_slots = [slot for values in normalized.values() for slot in values]
                # Include all six exact weekly lags for the first target.
                replay_context_slots = 6 * 5_040 + 61
                lower = max(1, min(all_slots) - replay_context_slots * GRID_MS) if all_slots else 1
                upper = max(all_slots) if all_slots else lower
                for source_sid in normalized:
                    graph = registry.get(source_sid)
                    if graph:
                        raw, _audit = read_graph_points(graph, project_root=ROOT, lower_ms=lower, upper_ms=upper)
                        source_cache[source_sid] = _canonical(raw)
                source_cache_loaded = True
            replay_meta[sid] = _generate_holdout_replay(
                sid, missing_slots, registry, training_report, source_cache, state
            )
            points = state.get_points(sid, requested_slots)
            points = [p for p in points if int(p["timestamp_ms"]) in slot_to_requested]
        selected = {"selected": points}
        _filter_expired(selected, int(time.time()*1000), clock)
        points = selected["selected"]
        if not points:
            reason = replay_meta.get(sid, {}).get("reason", "No selected-model legacy points exist for this time window.")
            items[sid] = {
                "status": "shadow_ready" if any(model_curves.values()) else "model_not_ready",
                "reason": reason, "points": [], "models": model_curves,
                "future_horizon_points": max(model_future_counts.values(), default=0),
                "future_points_by_model": model_future_counts,
                "historical_replay": replay_meta.get(sid),
            }
            continue
        graph = registry.get(sid)
        impulse_map: dict[int, dict[str, Any]] = {}
        try:
            raw, _audit = read_graph_points(
                graph, project_root=ROOT,
                lower_ms=max(1, min(requested_slots) - 30 * 60_000),
                upper_ms=max(requested_slots),
            )
            rows = _canonical(raw)
            if rows:
                signal = compute_short_term_impulse_signal(
                    [int(r["timestamp_ms"]) for r in rows],
                    [float(r["value"]) for r in rows],
                )
                for i, row in enumerate(rows):
                    impulse_map[int(row["timestamp_ms"])] = {
                        "spike_score": float(signal["spike_score"][i]) if math.isfinite(float(signal["spike_score"][i])) else None,
                        "spike_detected": bool(signal["spike_detected"][i]),
                        "spike_direction": str(signal["spike_direction"][i] or ""),
                        "spike_step_log1p": float(signal["spike_step_log1p"][i]) if math.isfinite(float(signal["spike_step_log1p"][i])) else None,
                        "spike_reference_step_log1p": float(signal["spike_reference_step_log1p"][i]) if math.isfinite(float(signal["spike_reference_step_log1p"][i])) else None,
                        "spike_deviation_log1p": float(signal["spike_deviation_log1p"][i]) if math.isfinite(float(signal["spike_deviation_log1p"][i])) else None,
                        "spike_scale_log1p": float(signal["spike_scale_log1p"][i]) if math.isfinite(float(signal["spike_scale_log1p"][i])) else None,
                    }
        except Exception:
            impulse_map = {}
        for point in points:
            slot = int(point["timestamp_ms"])
            point["baseline_slot_timestamp_ms"] = slot
            point["timestamp_ms"] = int(slot_to_requested.get(slot, slot))
            point.update(impulse_map.get(slot, {}))
        items[sid] = {
            "status": "shadow_ready" if points else "model_not_ready",
            "source": "ai_engine_v6_dual_lightgbm_catboost_with_river_residual_correction",
            "points": points,
            "point_count": len(points),
            "models": model_curves,
            "future_horizon_points": max(model_future_counts.values(), default=0),
            "future_points_by_model": model_future_counts,
            "historical_replay": replay_meta.get(sid),
        }
    return {"ok": True, "mode": "ai_shadow", "source_policy": "collector_v4_sqlite_read_only",
            "historical_replay": replay_meta, "items": items}


def _live_health_summary(worker_control: dict[str, Any], comparison: dict[str, Any],
                         report: dict[str, Any] | None, artifacts: dict[str, Any]) -> dict[str, Any]:
    """Current system health from persisted evidence, not from assumptions about model accuracy."""
    now_ms = int(time.time() * 1000)
    timing = _read_json(ROOT / "collector_v4" / "registry.json") or {}
    graphs = {g.get("series_id"): g for g in timing.get("graphs", []) if isinstance(g, dict)}
    worker = worker_control.get("worker") or {}
    series = worker.get("series") or {}
    metrics = comparison.get("metrics") or []
    training = worker.get("auto_training") or {}
    heartbeat_age = worker_control.get("heartbeat_age_ms")
    running = bool(worker_control.get("running"))
    heartbeat_ok = running and heartbeat_age is not None and heartbeat_age < 60_000
    current_version = bool(report and report.get("status") == "ready_for_shadow"
                           and int(report.get("model_version") or 0) == MODEL_VERSION
                           and int(report.get("feature_version") or 0) == FEATURE_VERSION)
    signals: dict[str, Any] = {}
    compatible = {item["series_id"] for item in (report or {}).get("series", [])
                  if item.get("series_id") in SERIES and config.profile(item["series_id"]).matches(item)}
    for sid in sorted(SERIES):
        item = series.get(sid) or {}
        lag, grace = graph_timing({**timing, **graphs.get(sid, {})})
        timestamp = int(item.get("latest_timestamp_ms") or 0)
        age_ms = max(0, now_ms - timestamp) if timestamp else None
        # A two-minute cadence permits a modest ingestion grace period.
        source_state = ("waiting" if age_ms is None else
                        "fresh" if is_current(_canonical_slot(timestamp), now_ms, lag, grace) else "stale")
        model_status = {}
        for model_key in config.profile(sid).tree_models:
            evidence = next((m for m in metrics if m.get("series_id") == sid and m.get("model_key") == model_key), {})
            artifact = (artifacts.get(sid) or {}).get(model_key) or {}
            river = (item.get("river_model_cards") or {}).get(model_key) or {}
            model_status[model_key] = {
                "artifact_ready": bool(artifact.get("exists")) and current_version and sid in compatible,
                "settled_samples_7d": int(evidence.get("n") or 0),
                "success_rate_5pct": evidence.get("success_rate_5pct"),
                "wape_pct": evidence.get("wape_pct"),
                "coverage_80_pct": (float(evidence["coverage_80"]) * 100
                                    if evidence.get("coverage_80") is not None else None),
                "mean_width_80_log1p": evidence.get("mean_width_80_log1p"),
                "last_settled_at_ms": evidence.get("last_settled_at_ms"),
                "river_updates": int(river.get("updates_persisted") or 0),
                "river_last_target_ms": river.get("last_update_target_timestamp_ms"),
            }
        signals[sid] = {
            "arrival": freshness(timestamp or None, now_ms, lag, grace),
            "source_error": item.get("reason") if item.get("status") == "source_unavailable" else None,
            "source_state": source_state, "latest_source_ms": timestamp or None,
            "source_age_ms": age_ms,
            "cycle_status": (item.get("status") or "waiting") if sid in compatible else "training_required",
            "feature_count": len(config.profile(sid).feature_names),
            "feature_health": item.get("feature_health") or {},
            "live_selection_gate": (item.get("model_selection_policy") or {}).get("feature_gate"),
            "next_forecast_ms": item.get("next_forecast_timestamp_ms"),
            "forecast_horizon_points": int(item.get("forecast_horizon_points") or 0),
            "last_cycle_river_updates": int(item.get("river_updates_this_cycle") or 0),
            "last_cycle_impulses_skipped": int(item.get("impulse_samples_excluded") or 0),
            "drift_detected": bool((item.get("adaptation") or {}).get("drift_detected")),
            "drift_status": str((item.get("adaptation") or {}).get("drift_status") or (
                "insufficient_evidence"
                if (item.get("adaptation") or {}).get("ewma_abs_error") is None
                or (item.get("adaptation") or {}).get("reference_abs_error") is None
                else "drift" if (item.get("adaptation") or {}).get("drift_detected")
                else "stable"
            )),
            "drift_observations": int((item.get("adaptation") or {}).get("drift_observations") or 0),
            "models": model_status,
        }
    available = [sid for sid in signals if sid in compatible and sid not in ((report or {}).get("unavailable") or {})]
    ready = bool(available) and all(model["artifact_ready"] for sid in available
                                    for model in signals[sid]["models"].values())
    problems = []
    for sid, reason in (report or {}).get("refresh_failures", {}).items():
        problems.append(f"{sid}: refresh failed; retained previous generation: {reason}")
    if not running:
        problems.append("AI worker process is stopped")
    elif not heartbeat_ok and training.get("status") != "running":
        problems.append("AI watcher heartbeat is stale or missing")
    if not current_version:
        problems.append("No compatible trained model generation")
    if current_version and not ready:
        problems.append("One or more batch model artifacts are missing")
    if worker_control.get("last_source_check_error"):
        problems.append(str(worker_control["last_source_check_error"]))
    if training.get("status") == "failed":
        problems.append(str(training.get("error") or "Automatic model retraining failed"))
    for sid, item in signals.items():
        if item["source_state"] == "stale":
            problems.append(f"{sid}: latest telemetry outside the arrival window")
        if sid not in available:
            problems.append(f"{sid}: training required or insufficient history")
        elif item["cycle_status"] in ("failed", "source_unavailable", "waiting_for_contiguous_source"):
            problems.append(f"{sid}: {item['cycle_status']}")
        if item["drift_detected"]:
            problems.append(f"{sid}: drift detected")
        state = series.get(sid) or {}
        guard = (state.get("live_behavior") or {}).get("guard") or {}
        if guard.get("event_reference_available") is False or guard.get("guard_state") == "REFERENCE_UNCERTAIN":
            problems.append(f"{sid}: event reference unavailable; River is protected")
        elif guard.get("protected_current") and guard.get("reference_expired"):
            problems.append(f"{sid}: extended protection ({guard['guard_age_slots']} slots); River paused")
        for key, reason in ((state.get("impulse_diagnostics") or {}).get("missing_forecast_reason") or {}).items():
            problems.append(f"{sid} / {key}: one-step forecast unavailable ({reason})")
        for key, reason in ((state.get("impulse_diagnostics") or {}).get("river_eligibility") or {}).items():
            if reason in ("archive_unavailable", "missing_evidence", "uncertain_reference"):
                problems.append(f"{sid} / {key}: River paused ({reason})")
        for key, message in (state.get("model_errors") or {}).items():
            problems.append(f"{sid} / {key}: {message}")
    # The worker may be healthy while waiting for the first observations or initial retraining.
    healthy = heartbeat_ok and current_version and ready and not problems and all(
        item["source_state"] == "fresh" for item in signals.values())
    if healthy:
        overall = "healthy"
    elif running and training.get("status") == "running" and not worker_control.get("last_source_check_error"):
        overall = "training"
    elif not running:
        overall = "stopped"
    elif problems:
        overall = "degraded"
    else:
        overall = "waiting"
    return {
        "generated_at_ms": now_ms, "overall": overall, "heartbeat_ok": heartbeat_ok,
        "worker_running": running, "model_generation_ready": current_version and ready,
        "ready_tree_models": sum(int(model["artifact_ready"]) for sid in available
                                 for model in signals[sid]["models"].values()),
        "last_cycle_ms": worker_control.get("last_cycle_timestamp_ms"),
        "last_source_check_ms": worker_control.get("last_source_check_ms"),
        "watch_status": worker_control.get("source_watch_status"),
        "training_status": training.get("status") or "not_reported",
        "schedule_driver": training.get("driver") or (worker.get("batch_training") or {}).get("schedule_driver"),
        "problems": problems, "signals": signals,
        "evaluation_policy": "Settled forecasts from last 7 days only; candidate models are not independent samples and must not be added together",
    }


def _status_payload():
    # A burst of polls must share one seven-day comparison. Never hold the
    # cache lock during compression or socket I/O.
    with _STATUS_CACHE_LOCK:
        cached = _STATUS_CACHE.get("payload")
        fresh = time.monotonic() - float(_STATUS_CACHE.get("at") or 0.0) < _STATUS_CACHE_SECONDS
        if cached is None or not fresh:
            output = ROOT / "data" / "ai_engine"
            report_path = output / "dual_training_report.json"
            report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else None
            online = active_state(output, report or {})
            store = AIStateStore(online / "ai_state_v5.sqlite")
            worker_path = output / "dual_worker_status.json"
            worker = json.loads(worker_path.read_text(encoding="utf-8")) if worker_path.is_file() else None
            comparison = DualStateStore(online / "dual_comparison_v5.sqlite").comparison(7, model_version=MODEL_VERSION)
            worker_control = _worker_control()
            artifacts = _model_artifact_status(report)
            payload = {
                "ok": True, "expected_contract": model_contract(),
                "live_health": _live_health_summary(worker_control, comparison, report, artifacts),
                "state": store.status(), "training_report": report, "worker": worker,
                "dual_training_report": report, "dual_worker": worker,
                "dual_comparison": comparison,
                "model_artifacts": artifacts,
                "training_control": _training_control(),
                "worker_control": worker_control,
                "walkforward_control": _walkforward_control(),
                "graph_names": dict(GRAPH_NAMES),
                "engine": "lightgbm_catboost_river_v6",
            }
            _STATUS_CACHE["at"] = time.monotonic()
            _STATUS_CACHE["payload"] = payload
        return _STATUS_CACHE["payload"]


def handle_ai_get(handler, path: str, parsed) -> bool:
    if path == "/api/ai/status":
        try:
            handler.send_json(200, _status_payload())
        except Exception as exc:
            try:
                log_event("ai_status_error", source="dashboard_ai", level="error",
                          message=f"{type(exc).__name__}: {exc}")
            except Exception:
                pass
            handler.send_json(503, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
        return True
    return False


def handle_ai_post(handler, path: str, parsed) -> bool:
    if path in {
        "/api/ai/train/start", "/api/ai/train/stop",
        "/api/ai/worker/start", "/api/ai/worker/stop",
        "/api/ai/walkforward/start", "/api/ai/walkforward/stop",
    }:
        try:
            payload = _body(handler, maximum=16 * 1024)
            if path == "/api/ai/train/start":
                result = _start_training(int(payload.get("days", 100)), payload.get("series_ids"))
            elif path == "/api/ai/train/stop":
                result = _stop_training()
            elif path == "/api/ai/worker/start":
                result = _start_worker(int(payload.get("days", 100)), int(payload.get("interval", 10)))
            elif path == "/api/ai/worker/stop":
                result = _stop_worker()
            elif path == "/api/ai/walkforward/start":
                result = _start_walkforward(int(payload.get("days", 100)), event_time=payload.get("event_time") is True,
                                            series_ids=payload.get("series_ids"))
            else:
                result = _stop_walkforward()
            with _STATUS_CACHE_LOCK:
                _STATUS_CACHE["at"] = 0.0
                _STATUS_CACHE["payload"] = None
            handler.send_json(202, result)
        except (AIAPIError, TypeError, ValueError) as exc:
            handler.send_json(409 if "already" in str(exc).lower() or "stop the ai worker" in str(exc).lower() else 400,
                              {"ok": False, "error": str(exc)})
        except Exception as exc:
            handler.send_json(503, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
        return True
    if path == "/api/ai/forecast-curves":
        try:
            result = candidate_curves(_body(handler, maximum=2 * 1024 * 1024))
            handler.send_json(200, result)
        except AIAPIError as exc:
            handler.send_json(400, {"ok": False, "error": str(exc)})
        except Exception as exc:
            handler.send_json(503, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
        return True
    if path == "/api/ai/shadow-curves":
        try:
            result = shadow_curves(_body(handler))
            handler.send_json(200, result)
        except AIAPIError as exc:
            handler.send_json(400, {"ok": False, "error": str(exc)})
        except Exception as exc:
            handler.send_json(503, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
        return True
    return False
