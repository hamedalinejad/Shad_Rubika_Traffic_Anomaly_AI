"""Unified, bounded operational logging for the monitoring platform.

One central JSONL file stores system, collector, dashboard, training and AI
events. Each registered graph also gets its own JSONL file named with the
graph's canonical, unique graph_name (the exact name used by its source query).
The writer is deliberately best-effort: logging failures must never interrupt
collection, inference, training or HTTP handling.
"""
from __future__ import annotations

import json
import math
import os
import re
import threading
import time
from contextlib import contextmanager, ExitStack
from pathlib import Path
from typing import Any

LOG_VERSION = 1
FILE_MAX_BYTES = 32 * 1024 * 1024
CENTRAL_RELATIVE = Path("data") / "logs" / "system.jsonl"
GRAPH_DIR_RELATIVE = Path("data") / "logs" / "graphs"
GRAPH_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,159}$")
_RESERVED_WINDOWS_NAMES = {
    "con", "prn", "aux", "nul",
    *(f"com{i}" for i in range(1, 10)),
    *(f"lpt{i}" for i in range(1, 10)),
}

_path_locks: dict[str, threading.RLock] = {}
_path_locks_guard = threading.Lock()
_registry_cache: dict[str, dict[str, Any]] = {}
_registry_cache_guard = threading.Lock()
_logger_cache: dict[str, "UnifiedLog"] = {}
_logger_cache_guard = threading.Lock()


def project_root(root: Path | str | None = None) -> Path:
    if root is None:
        return Path(__file__).resolve().parent
    return Path(root).resolve()


def safe_graph_name(value: Any) -> str | None:
    """Return a safe filename/identity value or None for unsafe input."""
    name = str(value or "").strip()
    if not name or name in {".", ".."} or ".." in name:
        return None
    if not GRAPH_NAME_PATTERN.fullmatch(name):
        return None
    if name.split(".", 1)[0].casefold() in _RESERVED_WINDOWS_NAMES:
        return None
    return name


def _registry_index(root: Path) -> dict[str, Any]:
    path = root / "collector_v4" / "registry.json"
    try:
        stamp = (path.stat().st_mtime_ns, path.stat().st_size)
    except OSError:
        return {"stamp": None, "aliases": {}, "graphs": {}, "order": []}
    key = str(path)
    with _registry_cache_guard:
        cached = _registry_cache.get(key)
        if cached and cached.get("stamp") == stamp:
            return cached
    aliases: dict[str, str] = {}
    graphs: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        rows = payload.get("graphs") if isinstance(payload, dict) else []
        if isinstance(rows, list):
            for row in rows:
                if not isinstance(row, dict):
                    continue
                graph_id = str(row.get("graph_id") or "").strip()
                series_id = str(row.get("series_id") or "").strip()
                graph_name = str(
                    row.get("graph_name") or row.get("value_alias") or graph_id or series_id
                ).strip()
                safe = safe_graph_name(graph_name)
                if not safe:
                    continue
                if graph_name not in graphs:
                    order.append(graph_name)
                graphs[graph_name] = dict(row, graph_name=graph_name)
                for alias in (
                    graph_name, graph_id, series_id,
                    row.get("value_alias"), row.get("display_name"),
                    row.get("legacy_store_id"),
                ):
                    text = str(alias or "").strip()
                    if text:
                        aliases[text.casefold()] = graph_name
    except (OSError, ValueError, TypeError):
        pass
    result = {"stamp": stamp, "aliases": aliases, "graphs": graphs, "order": order}
    with _registry_cache_guard:
        _registry_cache[key] = result
    return result


def resolve_graph_name(value: Any, root: Path | str | None = None) -> str | None:
    """Resolve graph_id, series_id, alias or exact graph_name to graph_name."""
    text = str(value or "").strip()
    if not text:
        return None
    index = _registry_index(project_root(root))
    mapped = index["aliases"].get(text.casefold())
    if mapped:
        return mapped
    return safe_graph_name(text)


def registered_graph_names(root: Path | str | None = None) -> list[str]:
    return list(_registry_index(project_root(root))["order"])


def _safe_json(value: Any) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): _safe_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_safe_json(item) for item in value]
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _line_bytes(record: dict[str, Any], *, max_bytes: int) -> bytes:
    try:
        line = (json.dumps(record, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
    except (ValueError, TypeError):
        safe = _safe_json(record)
        line = (json.dumps(safe, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
    if len(line) > max_bytes // 2:
        summary = {
            "v": record.get("v", LOG_VERSION),
            "kind": record.get("kind", "unknown"),
            "timestamp_ms": record.get("timestamp_ms", int(time.time() * 1000)),
            "level": record.get("level", "info"),
            "source": record.get("source", "system"),
            "graph_name": record.get("graph_name"),
            "message": "record_exceeded_half_log_capacity",
            "original_kind": record.get("kind"),
        }
        line = (json.dumps(_safe_json(summary), ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
    return line


def _replace_file(source: Path, target: Path) -> None:
    delays = (0.03, 0.07, 0.15, 0.3, 0.6, 1.0, None)
    for delay in delays:
        try:
            os.replace(source, target)
            return
        except OSError as exc:
            if delay is None or not _is_transient_file_error(exc):
                raise
            time.sleep(delay)


def _lock_for(path: Path) -> threading.RLock:
    key = str(path).casefold()
    with _path_locks_guard:
        lock = _path_locks.get(key)
        if lock is None:
            lock = _path_locks[key] = threading.RLock()
        return lock


def _is_transient_file_error(exc: OSError) -> bool:
    return isinstance(exc, PermissionError) or getattr(exc, "winerror", None) in {5, 32, 33}


def _lock_path_for(path: Path) -> Path:
    return path.with_name(f".{path.name}.lock")


@contextmanager
def _cross_process_lock(path: Path, *, wait_seconds: float = 2.0):
    """Advisory OS lock serializing JSONL append/compaction across processes."""
    lock_path = _lock_path_for(path)
    deadline = time.monotonic() + max(0.0, float(wait_seconds))
    handle = None
    locked = False
    try:
        while handle is None:
            try:
                lock_path.parent.mkdir(parents=True, exist_ok=True)
                handle = lock_path.open("a+b", buffering=0)
            except OSError as exc:
                remaining = deadline - time.monotonic()
                if not _is_transient_file_error(exc) or remaining <= 0:
                    raise TimeoutError(f"Log lock open failed: {lock_path.name}") from exc
                time.sleep(min(0.05, remaining))
        if os.name == "nt":
            import msvcrt
            import random
            while not locked:
                handle.seek(0)
                try:
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                    locked = True
                except OSError as exc:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError(f"Log lock busy: {lock_path.name}") from exc
                    time.sleep(min(random.uniform(0.008, 0.024), remaining))
        else:
            import fcntl
            while not locked:
                try:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    locked = True
                except OSError as exc:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError(f"Log lock busy: {lock_path.name}") from exc
                    time.sleep(min(0.015, remaining))
        yield
    finally:
        if handle is not None:
            if locked:
                try:
                    if os.name == "nt":
                        import msvcrt
                        handle.seek(0)
                        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                    else:
                        import fcntl
                        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass
            try:
                handle.close()
            except OSError:
                pass


@contextmanager
def _best_effort_lock(path: Path, *, wait_seconds: float = 0.75):
    with ExitStack() as stack:
        try:
            stack.enter_context(_cross_process_lock(path, wait_seconds=wait_seconds))
        except OSError:
            pass
        yield


def _open_retry(path: Path, mode: str, *, attempts: int = 4):
    for attempt in range(attempts):
        try:
            return path.open(mode)
        except OSError as exc:
            if not _is_transient_file_error(exc) or attempt == attempts - 1:
                raise
            time.sleep(0.02 * (attempt + 1))
    raise OSError(f"Unable to open log file: {path}")


def _compact(path: Path, max_bytes: int, raw: bytes) -> bytes:
    """Keep anchors and the newest tail of an oversized JSONL log."""
    lines = raw.splitlines(keepends=True)
    anchors: dict[str, bytes] = {}
    for old_line in lines:
        try:
            item = json.loads(old_line)
        except (ValueError, TypeError):
            continue
        if not isinstance(item, dict):
            continue
        kind = item.get("kind")
        if kind in {"formula_config", "training_complete", "head_training"}:
            key = f"{kind}:{item.get('graph_name') or item.get('signal')}:{item.get('model')}"
            anchors[key] = old_line if old_line.endswith(b"\n") else old_line + b"\n"
    anchor_bytes = b"".join(anchors[key] for key in sorted(anchors))
    tail_budget = max(1024, (max_bytes * 3 // 4) - len(anchor_bytes))
    retained = raw[-tail_budget:]
    if b"\n" in retained:
        retained = retained.split(b"\n", 1)[1]
    if anchor_bytes:
        retained_lines = set(retained.splitlines())
        anchor_lines = [
            item for item in anchor_bytes.splitlines(keepends=True)
            if item.rstrip(b"\r\n") not in retained_lines
        ]
        retained = b"".join(anchor_lines) + retained
    return retained


def append_jsonl(path: Path, record: dict[str, Any], *, max_bytes: int = FILE_MAX_BYTES) -> bool:
    """Concurrency-safe, bounded single-line append; never raises."""
    try:
        max_bytes = max(2048, int(max_bytes))
        line = _line_bytes(record, max_bytes=max_bytes)
        path = Path(path)
        with _lock_for(path):
            path.parent.mkdir(parents=True, exist_ok=True)
            with _cross_process_lock(path, wait_seconds=2.0):
                try:
                    size = path.stat().st_size
                except OSError:
                    size = 0
                if size and size + len(line) > max_bytes:
                    # The file never exceeds max_bytes plus one line because it is
                    # compacted before every overflowing append; read the whole
                    # bounded file so anchors placed at the head survive repeated
                    # rotations instead of falling out of a tail-only window.
                    with _open_retry(path, "rb") as existing:
                        raw = existing.read(max_bytes * 2)
                    retained = _compact(path, max_bytes, raw)
                    temporary = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.compact.tmp")
                    with temporary.open("wb") as destination:
                        destination.write(retained)
                    try:
                        _replace_file(temporary, path)
                    finally:
                        try:
                            temporary.unlink(missing_ok=True)
                        except OSError:
                            pass
                with _open_retry(path, "ab") as stream:
                    stream.write(line)
                    stream.flush()
        return True
    except (OSError, ValueError, TypeError, OverflowError):
        return False


def _event_graph_names(event: dict[str, Any], root: Path) -> list[str]:
    raw_values: list[Any] = []
    for key in ("graph_names", "graph_ids", "series_ids", "graph_name", "graph_id",
                "series_id", "signal", "current_series"):
        value = event.get(key)
        if isinstance(value, (list, tuple, set)):
            raw_values.extend(value)
        elif value:
            raw_values.append(value)
    series = event.get("series")
    if isinstance(series, dict):
        raw_values.extend(series.keys())
        for item in series.values():
            if isinstance(item, dict):
                for key in ("graph_name", "series_id", "graph_id", "signal"):
                    if item.get(key):
                        raw_values.append(item[key])
    elif isinstance(series, list):
        for item in series:
            if isinstance(item, dict):
                for key in ("graph_name", "series_id", "graph_id", "signal"):
                    if item.get(key):
                        raw_values.append(item[key])
    result: list[str] = []
    seen: set[str] = set()
    for raw in raw_values:
        name = resolve_graph_name(raw, root)
        if name and name.casefold() not in seen:
            seen.add(name.casefold())
            result.append(name)
    return result


def _project_for_graph(record: dict[str, Any], graph_name: str, root: Path) -> dict[str, Any]:
    projected = dict(record)
    projected["graph_name"] = graph_name
    projected["graph_names"] = [graph_name]
    series = record.get("series")
    if isinstance(series, dict):
        projected["series"] = {
            sid: row for sid, row in series.items()
            if resolve_graph_name(sid, root) == graph_name
        }
    elif isinstance(series, list):
        projected["series"] = [
            row for row in series
            if isinstance(row, dict)
            and resolve_graph_name(row.get("graph_name") or row.get("series_id") or row.get("graph_id"), root) == graph_name
        ]
    locks = record.get("worker_snapshot_locks")
    if isinstance(locks, dict):
        projected["worker_snapshot_locks"] = {
            sid: row for sid, row in locks.items()
            if resolve_graph_name(sid, root) == graph_name
        }
    return projected


def _runtime_sample():
    """Sample the emitting process without starting a monitor or child process."""
    sample = dict(pid=os.getpid(), cpu_seconds=round(time.process_time(), 3),
                  python_threads=threading.active_count())
    if os.name == "nt":
        import ctypes as ct
        kernel = ct.windll.kernel32
        process = ct.c_void_p(-1)  # GetCurrentProcess pseudo-handle
        class Memory(ct.Structure):
            _fields_ = [("length", ct.c_uint32), ("load", ct.c_uint32),
                        ("total", ct.c_uint64), ("available", ct.c_uint64),
                        ("other", ct.c_uint64 * 5)]
        class Counters(ct.Structure):
            _fields_ = [("length", ct.c_uint32), ("faults", ct.c_uint32),
                        ("peak", ct.c_size_t), ("rss", ct.c_size_t),
                        ("quotas", ct.c_size_t * 4), ("commit", ct.c_size_t),
                        ("peak_commit", ct.c_size_t)]
        mem, counters = Memory(), Counters()
        mem.length, counters.length = ct.sizeof(mem), ct.sizeof(counters)
        if kernel.GlobalMemoryStatusEx(ct.byref(mem)):
            sample.update(memory_load_pct=mem.load, available_bytes=mem.available)
        if ct.windll.psapi.GetProcessMemoryInfo(process, ct.byref(counters), counters.length):
            sample.update(rss_bytes=counters.rss, commit_bytes=counters.commit, page_faults=counters.faults)
        io = (ct.c_uint64 * 6)()
        if kernel.GetProcessIoCounters(process, ct.byref(io)):
            sample.update(read_bytes=io[3], write_bytes=io[4])
        handles = ct.c_uint32()
        if kernel.GetProcessHandleCount(process, ct.byref(handles)):
            sample["handles"] = handles.value
    return sample


class UnifiedLog:
    def __init__(self, root: Path | str | None = None, *, max_bytes: int = FILE_MAX_BYTES):
        self.root = project_root(root)
        self.max_bytes = int(max_bytes)
        self.central_path = self.root / CENTRAL_RELATIVE
        self.graph_dir = self.root / GRAPH_DIR_RELATIVE
        self._next_sample = 0.

    def graph_path(self, graph_name: str) -> Path | None:
        name = resolve_graph_name(graph_name, self.root)
        if not name or safe_graph_name(name) != name:
            return None
        return self.graph_dir / f"{name}.jsonl"

    def record(self, event: dict[str, Any]) -> bool:
        """Write one event to the central log and each related graph log."""
        try:
            timestamp = event.get("timestamp_ms")
            record = dict(event)
            if type(timestamp) is not int:
                record["timestamp_ms"] = int(time.time() * 1000)
            record.setdefault("v", LOG_VERSION)
            record.setdefault("level", "info")
            record.setdefault("source", "system")
            graph_names = _event_graph_names(record, self.root)
            if len(graph_names) == 1:
                record["graph_name"] = graph_names[0]
                record.pop("graph_names", None)
            elif graph_names:
                record["graph_names"] = graph_names
                record.pop("graph_name", None)
            now = time.monotonic()
            if now >= self._next_sample:
                self._next_sample = now + 60
                try:
                    record["runtime_sample"] = _runtime_sample()
                except Exception:
                    pass
            central_ok = append_jsonl(self.central_path, record, max_bytes=self.max_bytes)
            for name in graph_names:
                path = self.graph_path(name)
                if path is None:
                    continue
                projected = record if len(graph_names) == 1 else _project_for_graph(record, name, self.root)
                append_jsonl(path, projected, max_bytes=self.max_bytes)
            return central_ok
        except Exception:
            return False


def default_log(root: Path | str | None = None) -> UnifiedLog:
    base = project_root(root)
    key = str(base).casefold()
    with _logger_cache_guard:
        logger = _logger_cache.get(key)
        if logger is None:
            logger = _logger_cache[key] = UnifiedLog(base)
        return logger


def log_event(
    kind: str,
    *,
    graph_name: Any = None,
    graph_id: Any = None,
    series_id: Any = None,
    level: str = "info",
    source: str = "system",
    message: str | None = None,
    root: Path | str | None = None,
    **fields: Any,
) -> bool:
    """Record a structured system/operational event. Never raises."""
    try:
        now = fields.pop("timestamp_ms", None)
        event: dict[str, Any] = {
            "v": LOG_VERSION,
            "kind": str(kind or "event"),
            "timestamp_ms": now if type(now) is int else int(time.time() * 1000),
            "level": str(level or "info").lower(),
            "source": str(source or "system"),
            "pid": os.getpid(),
        }
        if graph_name is not None:
            resolved = resolve_graph_name(graph_name, root)
            if resolved:
                event["graph_name"] = resolved
            else:
                # Keep the raw identity only for diagnostics; routing rejects it.
                event["graph_identity_rejected"] = str(graph_name)[:160]
        if graph_id is not None:
            event["graph_id"] = str(graph_id)
        if series_id is not None:
            event["series_id"] = str(series_id)
        if message is not None:
            event["message"] = str(message)[:2000]
        event.update(fields)
        return default_log(root).record(event)
    except Exception:
        return False


def _bounded_tail(path: Path, byte_limit: int = 256 * 1024) -> tuple[list[bytes], bool]:
    if not path.is_file():
        return [], False
    with _lock_for(path), _best_effort_lock(path, wait_seconds=0.75):
        for attempt in range(4):
            try:
                size = path.stat().st_size
                with path.open("rb") as stream:
                    offset = max(0, size - byte_limit)
                    stream.seek(offset)
                    raw = stream.read(byte_limit)
                truncated = offset > 0
                lines = raw.splitlines()
                if truncated and lines:
                    lines = lines[1:]
                return lines, truncated
            except OSError as exc:
                if not _is_transient_file_error(exc) or attempt == 3:
                    return [], False
                time.sleep(0.02 * (attempt + 1))
    return [], False


def _filter_records(
    path: Path, *, limit: int = 200, kind: str | None = None,
    level: str | None = None, since_ms: int | None = None, byte_limit: int = 256 * 1024,
) -> dict[str, Any]:
    lines, truncated = _bounded_tail(path, byte_limit)
    try:
        size = path.stat().st_size
    except OSError:
        size = 0
    records: list[dict[str, Any]] = []
    invalid = 0
    wanted_kind = str(kind).strip().casefold() if kind else None
    wanted_level = str(level).strip().casefold() if level else None
    for raw in reversed(lines):
        if len(records) >= limit:
            break
        try:
            item = json.loads(raw)
        except (ValueError, UnicodeError, TypeError):
            invalid += 1
            continue
        if not isinstance(item, dict):
            invalid += 1
            continue
        if wanted_kind and str(item.get("kind") or "").casefold() != wanted_kind:
            continue
        if wanted_level and str(item.get("level") or "info").casefold() != wanted_level:
            continue
        if since_ms is not None:
            stamp = item.get("timestamp_ms")
            if type(stamp) is not int or stamp < int(since_ms):
                continue
        records.append(item)
    records.reverse()
    return {
        "exists": path.is_file(),
        "size_bytes": size,
        "content_tail_truncated": truncated,
        "invalid_lines_in_tail": invalid,
        "returned_records": len(records),
        "records": records,
    }


def read_logs(
    root: Path | str | None = None, *, graph_name: Any = None, limit: int = 200,
    kind: str | None = None, level: str | None = None, since_ms: int | None = None,
) -> dict[str, Any]:
    """Read bounded central and (optionally) one graph log for API inspection."""
    base = project_root(root)
    limit = max(1, min(int(limit), 1000))
    logger = default_log(base)
    resolved = resolve_graph_name(graph_name, base) if graph_name else None
    central = _filter_records(logger.central_path, limit=limit, kind=kind, level=level, since_ms=since_ms)
    central["path"] = CENTRAL_RELATIVE.as_posix()
    result: dict[str, Any] = {"ok": True, "central": central}
    if graph_name:
        path = logger.graph_path(resolved) if resolved else None
        if path is None:
            result["graph"] = {
                "requested_graph_name": str(graph_name), "resolved_graph_name": None,
                "error": "invalid_or_unknown_graph_name", "exists": False,
                "records": [],
            }
        else:
            graph = _filter_records(path, limit=limit, kind=kind, level=level, since_ms=since_ms)
            graph.update(path=GRAPH_DIR_RELATIVE.joinpath(f"{resolved}.jsonl").as_posix(),
                         graph_name=resolved)
            result["graph"] = graph
    return result


def log_summary(root: Path | str | None = None, *, tail_bytes: int = 64 * 1024) -> dict[str, Any]:
    """Bounded operational view of central and per-graph log files."""
    base = project_root(root)
    logger = default_log(base)
    registered = registered_graph_names(base)
    files: list[dict[str, Any]] = []
    names_present: set[str] = set()
    try:
        graph_files = sorted(logger.graph_dir.glob("*.jsonl")) if logger.graph_dir.is_dir() else []
    except OSError:
        graph_files = []
    for path in graph_files:
        name = path.stem
        if safe_graph_name(name) != name:
            continue
        names_present.add(name.casefold())
        files.append(_file_summary(path, graph_name=name, tail_bytes=tail_bytes))
    for name in registered:
        if name.casefold() not in names_present:
            files.append(_file_summary(logger.graph_path(name), graph_name=name, tail_bytes=tail_bytes))
    files.sort(key=lambda item: str(item.get("graph_name") or "").casefold())
    alerts = _recent_alerts(logger.central_path, limit=20)
    monitoring = _monitoring(registered, files, alerts)
    return {
        "ok": True,
        "log_root": (Path("data") / "logs").as_posix(),
        "central_file": CENTRAL_RELATIVE.as_posix(),
        "central": _file_summary(logger.central_path, graph_name=None, tail_bytes=tail_bytes),
        "graph_files_directory": GRAPH_DIR_RELATIVE.as_posix(),
        "registered_graphs": registered,
        "graph_logs": files,
        "recent_alerts": alerts,
        "monitoring": monitoring,
        "policy": {
            "max_file_bytes": logger.max_bytes,
            "rotation": "retain newest tail and latest formula_config, training_complete and head_training anchors",
            "files_per_graph": 1,
            "graph_filename": "<exact graph_name>.jsonl",
        },
    }


def _monitoring(registered: list[str], files: list[dict[str, Any]], alerts: list[dict[str, Any]]) -> dict[str, Any]:
    """Deterministic intelligence over bounded log tails, not a health guess."""
    now_ms = int(time.time() * 1000)
    by_name = {str(item.get("graph_name") or ""): item for item in files}
    graphs = []
    for name in registered:
        item = by_name.get(name) or {"graph_name": name, "exists": False}
        flags = []
        if not item.get("exists"):
            flags.append("missing_log")
        age = item.get("last_write_age_seconds")
        if item.get("exists") and isinstance(age, (int, float)) and age > 3600:
            flags.append("stale_log")
        if int(item.get("tail_errors") or 0) > 0:
            flags.append("recent_errors")
        if int(item.get("tail_warnings") or 0) > 0:
            flags.append("recent_warnings")
        if not item.get("records_in_tail"):
            flags.append("no_records")
        last_error_age = None
        if item.get("last_error_timestamp_ms"):
            last_error_age = round(max(0, now_ms - int(item["last_error_timestamp_ms"])) / 1000, 1)
        graphs.append({
            "graph_name": name,
            "status": ("critical" if "recent_errors" in flags or "missing_log" in flags
                       else "degraded" if flags else "healthy"),
            "flags": flags,
            "last_kind": item.get("last_kind"),
            "last_message": item.get("last_message"),
            "last_timestamp_ms": item.get("last_timestamp_ms"),
            "last_write_age_seconds": age,
            "last_error_age_seconds": last_error_age,
            "tail_errors": int(item.get("tail_errors") or 0),
            "tail_warnings": int(item.get("tail_warnings") or 0),
            "size_bytes": int(item.get("size_bytes") or 0),
        })
    statuses = [row["status"] for row in graphs]
    overall = "critical" if "critical" in statuses else "degraded" if "degraded" in statuses else "healthy"
    return {
        "status": overall if graphs else "unknown",
        "checked_at_ms": now_ms,
        "graphs": graphs,
        "recent_alert_count": len(alerts),
        "definitions": {
            "critical": "registered graph has recent errors in its bounded log tail or no graph log file",
            "degraded": "warnings, stale writer (>1h), or empty bounded tail",
            "healthy": "no warning/error in the inspected bounded tail and writer is recent",
            "scope": "bounded per-file tail inspection only; no full scan and no service execution",
        },
    }


def _file_summary(path: Path | None, *, graph_name: str | None, tail_bytes: int) -> dict[str, Any]:
    if path is None:
        return {"graph_name": graph_name, "exists": False, "size_bytes": 0, "records_in_tail": 0}
    try:
        stat = path.stat()
        exists = True
        size = int(stat.st_size)
        modified = int(stat.st_mtime * 1000)
    except OSError:
        return {"graph_name": graph_name, "exists": False, "size_bytes": 0, "records_in_tail": 0}
    lines, truncated = _bounded_tail(path, tail_bytes)
    kinds: dict[str, int] = {}
    levels: dict[str, int] = {}
    last_timestamp = None
    last_kind = None
    last_message = None
    last_error_timestamp = None
    last_warning_timestamp = None
    error_count = 0
    warning_count = 0
    valid = 0
    for raw in lines:
        try:
            item = json.loads(raw)
        except (ValueError, TypeError, UnicodeError):
            continue
        if not isinstance(item, dict):
            continue
        valid += 1
        kind = str(item.get("kind") or "unknown")
        level = str(item.get("level") or "info").lower()
        kinds[kind] = kinds.get(kind, 0) + 1
        levels[level] = levels.get(level, 0) + 1
        stamp = item.get("timestamp_ms")
        is_error = level in {"error", "fatal", "critical"} or kind == "error"
        is_warning = level in {"warn", "warning"}
        error_count += int(is_error)
        warning_count += int(is_warning)
        if is_error and type(stamp) is int and (last_error_timestamp is None or stamp >= last_error_timestamp):
            last_error_timestamp = stamp
        if is_warning and type(stamp) is int and (last_warning_timestamp is None or stamp >= last_warning_timestamp):
            last_warning_timestamp = stamp
        if type(stamp) is int and (last_timestamp is None or stamp >= last_timestamp):
            last_timestamp = stamp
            last_kind = kind
            last_message = str(item.get("message") or item.get("error") or item.get("status") or "")[:300] or None
    result: dict[str, Any] = {
        "graph_name": graph_name,
        "path": (GRAPH_DIR_RELATIVE.joinpath(f"{graph_name}.jsonl").as_posix()
                 if graph_name else CENTRAL_RELATIVE.as_posix()),
        "exists": exists,
        "size_bytes": size,
        "modified_at_ms": modified,
        "records_in_tail": valid,
        "tail_truncated": truncated,
        "tail_kinds": kinds,
        "tail_levels": levels,
        "tail_errors": error_count,
        "tail_warnings": warning_count,
        "last_timestamp_ms": last_timestamp,
        "last_kind": last_kind,
        "last_message": last_message,
        "last_error_timestamp_ms": last_error_timestamp,
        "last_warning_timestamp_ms": last_warning_timestamp,
    }
    if modified:
        result["last_write_age_seconds"] = round(max(0, time.time() - modified / 1000), 1)
    return result


def _recent_alerts(path: Path, *, limit: int = 20) -> list[dict[str, Any]]:
    lines, _ = _bounded_tail(path, 128 * 1024)
    alerts: list[dict[str, Any]] = []
    for raw in reversed(lines):
        if len(alerts) >= limit:
            break
        try:
            item = json.loads(raw)
        except (ValueError, TypeError, UnicodeError):
            continue
        if not isinstance(item, dict):
            continue
        level = str(item.get("level") or "info").lower()
        if level in {"warn", "warning", "error", "fatal", "critical"} or item.get("kind") in {
            "error", "incident_health", "forecast_gap", "training_failed", "snapshot_lock_slow",
        }:
            alerts.append({
                "timestamp_ms": item.get("timestamp_ms"),
                "kind": item.get("kind"),
                "level": level,
                "source": item.get("source"),
                "graph_name": item.get("graph_name"),
                "message": item.get("message") or item.get("error") or item.get("stage"),
            })
    alerts.reverse()
    return alerts
