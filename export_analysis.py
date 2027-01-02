"""Create one bounded, movable analysis archive without original source databases.

Collects AI diagnostics, foundation events, collector repair summaries,
central/system logs (path-sanitized), graph logs, worker status, and a
manifest that lists every included source with its time range and counts.
"""
from __future__ import annotations

import argparse
import json
import platform
import re
import sqlite3
import sys
import time
import zipfile
from contextlib import closing, nullcontext
from pathlib import Path
from typing import Any

from ai_engine.contracts import LOG_SCHEMA_VERSION

_SENSITIVE_PATH = re.compile(
    r"(?i)(?:[A-Za-z]:\\|\\\\|/)(?:Users|home|Documents and Settings)[/\\][^/\\\s\"']+"
)
_ABS_PATH = re.compile(r"(?i)(?:[A-Za-z]:\\|\\\\)[^\s\"']+")
_WINDOWS_SLASH_PATH = re.compile(r"(?i)\b[A-Z]:/(?:[^/\s\"']+/)*[^/\s\"']+")
_POSIX_ABS_PATH = re.compile(
    r"(?i)(?<![A-Za-z0-9:/])/(?:home|users|root|mnt|tmp|opt|var|srv|etc|workspace|app|data|usr|private|volumes|proc|run|media|boot|dev)/[^\s\"'<>]+"
)
_SECRET_ASSIGNMENT = re.compile(
    r"(?i)([\"']?\b(?:password|passwd|token|secret|api[_-]?token|api[_-]?key|access[_-]?key|client[_-]?secret|authorization)\b[\"']?\s*[:=]\s*)(?:\"[^\"]*\"|'[^']*'|[^,\s;]+)"
)
_BEARER_TOKEN = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{12,}")
_URL_CREDENTIALS = re.compile(r"(?i)(https?://)([^/@\s:]+):([^/@\s]+)@")
_FILE_URI = re.compile(r"(?i)\bfile:(?:/{1,3})[^\s\"'<>]+")
_SENSITIVE_KEY = re.compile(r"(?i)(password|passwd|token|secret|api[_-]?key|access[_-]?key|client[_-]?secret|authorization)")


def _sanitize_text(text: str, root_name: str = "project") -> str:
    if not text:
        return text
    text = _SECRET_ASSIGNMENT.sub(r"\1<redacted>", text)
    text = _BEARER_TOKEN.sub("Bearer <redacted>", text)
    text = _URL_CREDENTIALS.sub(r"\1<redacted>@", text)
    text = _FILE_URI.sub(f"<{root_name}>", text)
    text = _ABS_PATH.sub(f"<{root_name}>", text)
    text = _WINDOWS_SLASH_PATH.sub(f"<{root_name}>", text)
    text = _POSIX_ABS_PATH.sub(f"<{root_name}>", text)
    text = _SENSITIVE_PATH.sub(f"<{root_name}>", text)
    return text


def _sanitize_record(obj: Any, root_name: str = "project") -> Any:
    if isinstance(obj, dict):
        cleaned = {}
        for index, (key, value) in enumerate(obj.items()):
            safe_key = _sanitize_text(str(key), root_name)
            if safe_key in cleaned:
                safe_key = f"{safe_key}#{index}"
            cleaned[safe_key] = (
                "<redacted>" if _SENSITIVE_KEY.search(str(key))
                else _sanitize_record(value, root_name)
            )
        return cleaned
    if isinstance(obj, list):
        return [_sanitize_record(v, root_name) for v in obj]
    if isinstance(obj, str):
        return _sanitize_text(obj, root_name)
    return obj


def _load_graph_entries(root: Path) -> list[dict[str, Any]]:
    registry = root / "collector_v4" / "registry.json"
    try:
        data = json.loads(registry.read_text(encoding="utf-8"))
        graphs = data.get("graphs") or []
        entries = [dict(g) for g in graphs if isinstance(g, dict) and g.get("graph_id")]
        if entries:
            return entries
    except (OSError, ValueError, TypeError):
        pass
    return [
        {"graph_id": "shad_rubika_traffic", "graph_name": "shad-rubika-traffic",
         "series_id": "SHAD_RUBIKA_TRAFFIC"},
        {"graph_id": "shad_rubika_sessions", "graph_name": "shad-rubika-sessions",
         "series_id": "SHAD_RUBIKA_SESSIONS"},
    ]


def _load_graph_ids(root: Path) -> list[str]:
    return [str(g["graph_id"]) for g in _load_graph_entries(root)]


def _select_graph_entries(entries: list[dict[str, Any]], requested: str | None) -> list[dict[str, Any]]:
    if not requested or requested.strip().lower() in {"all", "*"}:
        return entries
    aliases: dict[str, dict[str, Any]] = {}
    for graph in entries:
        for key in ("graph_id", "graph_name", "series_id", "display_name"):
            value = graph.get(key)
            if value:
                aliases[str(value).casefold()] = graph
    selected: list[dict[str, Any]] = []
    seen: set[str] = set()
    for token in requested.split(","):
        name = token.strip()
        if not name:
            continue
        graph = aliases.get(name.casefold())
        if graph is None:
            raise ValueError(f"Unknown graph selection: {name}")
        graph_id = str(graph["graph_id"])
        if graph_id not in seen:
            selected.append(graph)
            seen.add(graph_id)
    if not selected:
        raise ValueError("No graphs selected; use --graphs all or provide registered graph IDs/names")
    return selected


def _load_quality_targets(root: Path, graphs: list[dict[str, Any]]) -> list[tuple[str, str]]:
    config_path = root / "config" / "graph_configs.json"
    try:
        config_data = json.loads(config_path.read_text(encoding="utf-8"))
        defaults = config_data.get("default") or {}
        overrides = config_data.get("graphs") or {}
    except (OSError, ValueError, TypeError):
        defaults, overrides = {}, {}
    targets: list[tuple[str, str]] = []
    for graph in graphs:
        sid = str(graph.get("series_id") or "")
        gid = str(graph.get("graph_id") or "")
        if not sid:
            continue
        profile = overrides.get(gid) or {}
        models: list[str] = []
        for key in ("tree_models", "foundation_models"):
            selected = profile.get(key, defaults.get(key, []))
            if isinstance(selected, list):
                models.extend(str(item) for item in selected if item)
        if not models:
            models = ["catboost", "lightgbm", "chronos", "toto"]
        targets.extend((sid, model) for model in dict.fromkeys(models))
    return targets


def _filter_jsonl(
    path: Path, cutoff_ms: int, *, sanitize: bool = False, root_name: str = "project", max_lines: int = 200_000,
) -> tuple[list[bytes], dict[str, Any]]:
    meta: dict[str, Any] = {
        "path": path.name, "exists": path.is_file(), "records": 0, "invalid": 0,
        "first_ms": None, "last_ms": None,
    }
    if not path.is_file():
        return [], meta
    selected: list[bytes] = []
    try:
        with path.open("rb") as src:
            for raw in src:
                if len(selected) >= max_lines:
                    meta["truncated"] = True
                    break
                try:
                    record = json.loads(raw)
                except (ValueError, UnicodeError):
                    meta["invalid"] += 1
                    continue
                if not isinstance(record, dict):
                    meta["invalid"] += 1
                    continue
                stamp = record.get("timestamp_ms")
                if type(stamp) is not int:
                    stamp = record.get("ts_ms") or record.get("time_ms")
                if type(stamp) is not int:
                    meta["invalid"] += 1
                    continue
                if stamp < cutoff_ms:
                    continue
                if sanitize:
                    record = _sanitize_record(record, root_name)
                    line = (json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
                else:
                    line = raw.rstrip(b"\r\n") + b"\n"
                selected.append(line)
                meta["records"] += 1
                meta["first_ms"] = stamp if meta["first_ms"] is None else min(meta["first_ms"], stamp)
                meta["last_ms"] = stamp if meta["last_ms"] is None else max(meta["last_ms"], stamp)
    except OSError as exc:
        meta["error"] = type(exc).__name__
    return selected, meta


def _add_json_file(
    z: zipfile.ZipFile, arcname: str, path: Path, manifest_sources: list,
    *, root_name: str = "project", required: bool = False,
) -> None:
    entry = {"name": arcname, "required": required, "path": path.name, "sanitized": True}
    if not path.is_file():
        entry["status"] = "missing"
        manifest_sources.append(entry)
        return
    try:
        obj = json.loads(path.read_bytes())
        data = json.dumps(
            _sanitize_record(obj, root_name), ensure_ascii=False, separators=(",", ":"),
        ).encode("utf-8")
        z.writestr(arcname, data)
        stat = path.stat()
        entry.update(status="ok", bytes=len(data), modified_ms=int(stat.st_mtime * 1000))
        for key in ("timestamp_ms", "trained_at_ms", "completed_at_ms", "updated_at_ms"):
            value = obj.get(key) if isinstance(obj, dict) else None
            if type(value) is int:
                entry["source_timestamp_ms"] = value
                break
        manifest_sources.append(entry)
    except (OSError, ValueError, TypeError) as exc:
        entry.update(status="error", error=type(exc).__name__)
        manifest_sources.append(entry)


def _collector_repair_summary(
    root: Path, graph_entries: list[dict[str, Any]], cutoff_ms: int, z: zipfile.ZipFile,
    root_name: str = "project",
) -> dict:
    """Build a V4-aware collector report per registered graph without exporting raw databases."""
    registry_path = root / "collector_v4" / "registry.json"
    try:
        registry = json.loads(registry_path.read_text(encoding="utf-8"))
        default_interval = int(registry.get("collection_interval_seconds") or 120)
    except (OSError, ValueError, TypeError):
        default_interval = 120

    report: dict[str, Any] = {}
    for graph in graph_entries:
        graph_id = str(graph.get("graph_id") or "")
        if not graph_id:
            continue
        folder = root / "data" / "graphs" / graph_id
        hot_path = folder / "hot" / f"{graph_id}_hot.sqlite"
        cold_path = folder / "cold" / f"{graph_id}_cold.sqlite"
        metadata_path = folder / "metadata.json"
        native_irregular = bool(graph.get("max_sample_gap_seconds"))
        expected_interval = None if native_irregular else int(graph.get("interval_seconds") or default_interval)
        max_gap = graph.get("max_sample_gap_seconds")
        detail: dict[str, Any] = {
            "graph_id": graph_id,
            "series_id": graph.get("series_id"),
            "display_name": graph.get("display_name") or graph.get("graph_name") or graph_id,
            "sampling": {
                "native_irregular": native_irregular,
                "expected_interval_seconds": expected_interval,
                "collector_poll_interval_seconds": default_interval,
                "max_sample_gap_seconds": max_gap,
                "cadence_semantics": (
                    "observed_native_irregular_sampling"
                    if native_irregular else "regular_configured_interval"
                ),
                "repair_policy": (
                    "native_observed_gap_audit_no_fixed_grid_repair"
                    if native_irregular else "canonical_interval_gap_repair"
                ),
            },
            "status": "not_initialized",
        }
        report[graph_id] = detail

        metadata = {}
        if metadata_path.is_file():
            try:
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                detail["metadata_status"] = "ok"
                detail["collection_metadata"] = {
                    "initial_collection": metadata.get("initial_collection"),
                    "last_collection_status": metadata.get("last_collection_status"),
                    "last_collection_attempt_utc": metadata.get("last_collection_attempt_utc"),
                    "last_successful_collection_utc": metadata.get("last_successful_collection_utc"),
                    "coverage": metadata.get("coverage"),
                    "last_collection_quality": metadata.get("last_collection_quality"),
                }
            except (OSError, ValueError, TypeError):
                detail["metadata_status"] = "error"
        else:
            detail["metadata_status"] = "missing"

        if not hot_path.is_file():
            detail["store_status"] = "missing_hot_store"
            detail["status"] = "not_initialized"
            continue

        try:
            hot_times: list[int] = []
            cold_times: list[int] = []
            hot_stats = None
            cold_stats = None
            with closing(sqlite3.connect(hot_path.resolve().as_uri() + "?mode=ro", uri=True, timeout=3)) as db:
                db.row_factory = sqlite3.Row
                db.execute("BEGIN")
                names = {str(row[0]) for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                detail["tables"] = sorted(names)
                if "raw_points" in names:
                    hot_times = [int(row[0]) for row in db.execute(
                        "SELECT timestamp_ms FROM raw_points WHERE grid_status!='future_timestamp' "
                        "ORDER BY timestamp_ms DESC LIMIT 10001"
                    ).fetchall()]
                    if "store_stats" in names:
                        row = db.execute(
                            "SELECT total_points,eligible_points,first_timestamp_ms,last_timestamp_ms "
                            "FROM store_stats WHERE id=1"
                        ).fetchone()
                        hot_stats = tuple(row) if row else None
                    else:
                        row = db.execute(
                            "SELECT COUNT(*),COUNT(*),MIN(timestamp_ms),MAX(timestamp_ms) "
                            "FROM raw_points WHERE grid_status!='future_timestamp'"
                        ).fetchone()
                        hot_stats = tuple(row) if row else None
                    detail["grid_status_counts"] = {
                        str(row[0]): int(row[1]) for row in db.execute(
                            "SELECT grid_status,COUNT(*) FROM raw_points GROUP BY grid_status"
                        )
                    }
                if "collection_runs" in names:
                    detail["collection_runs"] = {
                        "status_counts": {
                            str(row[0]): int(row[1]) for row in db.execute(
                                "SELECT status,COUNT(*) FROM collection_runs GROUP BY status"
                            )
                        },
                        "latest": (
                            dict(db.execute(
                                "SELECT run_id,started_at_utc,finished_at_utc,mode,requested_from_ms,"
                                "requested_to_ms,points_received,points_inserted,status,error "
                                "FROM collection_runs ORDER BY run_id DESC LIMIT 1"
                            ).fetchone())
                            if db.execute("SELECT 1 FROM collection_runs LIMIT 1").fetchone() else None
                        ),
                    }
                if "collection_chunks" in names:
                    chunk_columns = {str(row[1]) for row in db.execute("PRAGMA table_info(collection_chunks)")}
                    backfill_sql = (
                        "SUM(CASE WHEN historical_backfill=1 THEN 1 ELSE 0 END)"
                        if "historical_backfill" in chunk_columns else "0"
                    )
                    detail["collection_chunks"] = {
                        "status_counts": [
                            dict(row) for row in db.execute(
                                "SELECT status,COUNT(*) AS count,"
                                "SUM(points_received) AS points_received,"
                                "SUM(points_inserted) AS points_inserted,"
                                "SUM(missing_points) AS missing_points,"
                                "SUM(conflicts) AS conflicts,"
                                "SUM(invalid_points) AS invalid_points,"
                                f"{backfill_sql} AS historical_backfill_count "
                                "FROM collection_chunks GROUP BY status ORDER BY status"
                            )
                        ],
                        "unresolved_count": int(db.execute(
                            "SELECT COUNT(*) FROM collection_chunks "
                            "WHERE status NOT IN ('success','delegated')"
                        ).fetchone()[0]),
                    }
                if "repair_slots" in names:
                    detail["repair_slots"] = {
                        "outstanding_by_reason": {
                            str(row[0]): int(row[1]) for row in db.execute(
                                "SELECT reason,COUNT(*) FROM repair_slots GROUP BY reason"
                            )
                        },
                        "recent": [dict(row) for row in db.execute(
                            "SELECT slot,attempts,reason,due,last_attempt FROM repair_slots "
                            "ORDER BY slot DESC LIMIT 100"
                        )],
                    }
                    if "repair_scan" in names:
                        scan = db.execute("SELECT full_ms,low,high FROM repair_scan WHERE id=1").fetchone()
                        detail["repair_slots"]["scan"] = dict(scan) if scan else None
                if "observed_changes" in names:
                    arc = f"{graph_id}_changes.jsonl"
                    with z.open(arc, "w") as stream:
                        for item in db.execute(
                            "SELECT * FROM observed_changes WHERE slot>=? ORDER BY slot", (cutoff_ms,)
                        ):
                            safe_item = _sanitize_record(dict(item), root_name)
                            stream.write(
                                (json.dumps(safe_item, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
                            )
                    detail["changes_exported"] = True

            if cold_path.is_file():
                with closing(sqlite3.connect(cold_path.resolve().as_uri() + "?mode=ro", uri=True, timeout=3)) as cold:
                    cold.execute("BEGIN")
                    cold_names = {str(row[0]) for row in cold.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                    if "raw_points" in cold_names:
                        cold_times = [int(row[0]) for row in cold.execute(
                            "SELECT timestamp_ms FROM raw_points WHERE grid_status!='future_timestamp' "
                            "ORDER BY timestamp_ms DESC LIMIT 10001"
                        ).fetchall()]
                        if "store_stats" in cold_names:
                            row = cold.execute(
                                "SELECT total_points,eligible_points,first_timestamp_ms,last_timestamp_ms "
                                "FROM store_stats WHERE id=1"
                            ).fetchone()
                            cold_stats = tuple(row) if row else None

            def _stat(index: int) -> int:
                hot_value = int(hot_stats[index] or 0) if hot_stats is not None else 0
                cold_value = int(cold_stats[index] or 0) if cold_stats is not None else 0
                return hot_value + cold_value

            all_times = sorted(set(hot_times + cold_times))
            deltas = sorted(right - left for left, right in zip(all_times, all_times[1:]) if right > left)
            gap_counts: dict[str, int] = {}
            for delta in deltas:
                seconds = int(round(delta / 1000.0))
                key = str(seconds)
                gap_counts[key] = gap_counts.get(key, 0) + 1
            median_gap = deltas[len(deltas) // 2] / 1000.0 if deltas else None
            p90_gap = deltas[min(len(deltas) - 1, int((len(deltas) - 1) * 0.9))] / 1000.0 if deltas else None
            max_gap_ms = int(float(max_gap) * 1000) if max_gap is not None else None
            expected_ms = expected_interval * 1000 if expected_interval is not None else None
            detail["store"] = {
                "hot_points": int(hot_stats[0]) if hot_stats else 0,
                "cold_points": int(cold_stats[0]) if cold_stats else 0,
                "eligible_points": _stat(1),
                "first_timestamp_ms": min(
                    [int(x) for x in (hot_stats[2] if hot_stats else None, cold_stats[2] if cold_stats else None) if x is not None],
                    default=None,
                ),
                "last_timestamp_ms": max(
                    [int(x) for x in (hot_stats[3] if hot_stats else None, cold_stats[3] if cold_stats else None) if x is not None],
                    default=None,
                ),
                "recent_timestamps_used_for_cadence": len(all_times),
            }
            detail["observed_cadence"] = {
                "gap_count": len(deltas),
                "median_gap_seconds": round(median_gap, 3) if median_gap is not None else None,
                "p90_gap_seconds": round(p90_gap, 3) if p90_gap is not None else None,
                "max_gap_seconds": round(deltas[-1] / 1000.0, 3) if deltas else None,
                "gap_distribution_seconds": dict(sorted(gap_counts.items(), key=lambda item: (-item[1], int(item[0])))[:12]),
                "gaps_over_max_sample_gap": (
                    sum(delta > max_gap_ms for delta in deltas) if max_gap_ms is not None else None
                ),
                "missing_expected_interval_slots_estimate": (
                    None if native_irregular else
                    sum(max(0, int(round(delta / expected_ms)) - 1) for delta in deltas)
                ),
                "interpretation": (
                    "native observed intervals; no synthetic 120-second missing-slot count"
                    if native_irregular else "estimated against the configured collection interval"
                ),
            }
            required_tables = {"raw_points", "collection_runs", "collection_chunks"}
            detail["store_status"] = "ok" if required_tables.issubset(names) else "partial_schema"
            detail["status"] = (
                "ok" if detail["store_status"] == "ok" and detail["metadata_status"] == "ok"
                else "partial"
            )
        except (OSError, sqlite3.Error, TypeError, ValueError, KeyError) as exc:
            detail["error"] = type(exc).__name__
            detail["status"] = "error"
    return report


def export(root: Path, hours: int, graphs: str | None = None):
    root = Path(root).resolve()
    root_name = root.name or "project"
    cutoff = int(time.time() * 1000) - hours * 3_600_000
    graph_entries = _select_graph_entries(_load_graph_entries(root), graphs)
    graph_ids = [str(g["graph_id"]) for g in graph_entries]
    manifest_sources: list[dict[str, Any]] = []

    log = root / "data" / "ai_engine" / "ai_diagnostics.jsonl"
    anchors: dict[tuple, bytes] = {}
    selected: list[bytes] = []
    invalid = unsupported = 0
    versions: set[int] = set()
    first = last = None
    with (log.open("rb") if log.exists() else nullcontext([])) as src:
        for line in src:
            try:
                record = json.loads(line)
            except (ValueError, UnicodeError):
                invalid += 1
                continue
            if not isinstance(record, dict) or type(record.get("timestamp_ms")) is not int:
                invalid += 1
                continue
            version = record.get("v")
            if type(version) is not int or not 4 <= version <= LOG_SCHEMA_VERSION:
                unsupported += 1
                continue
            stamp = record["timestamp_ms"]
            safe_record = _sanitize_record(record, root_name)
            line = (json.dumps(safe_record, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
            if stamp >= cutoff:
                versions.add(version)
                first = stamp if first is None else min(first, stamp)
                last = stamp if last is None else max(last, stamp)
                selected.append(line)
            elif record.get("kind") in ("formula_config", "training_complete", "head_training"):
                anchors[record["kind"], record.get("signal"), record.get("model")] = line

    log.parent.mkdir(parents=True, exist_ok=True)
    target = log.parent / "analysis.zip"
    tmp = target.with_suffix(f".{time.time_ns()}.zip.tmp")

    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        z.writestr("ai_diagnostics.jsonl", b"".join([*anchors.values(), *selected]))
        manifest_sources.append({
            "name": "ai_diagnostics.jsonl",
            "status": "ok" if log.exists() else "missing",
            "required": True,
            "records_in_window": len(selected),
            "sanitized": True,
            "context_anchors": len(anchors),
            "invalid_lines": invalid,
            "unsupported_versions": unsupported,
            "first_ms": first,
            "last_ms": last,
            "schema_versions": sorted(versions),
        })

        replay = log.parent / "walkforward_replay_report.json"
        if replay.is_file():
            try:
                report = json.loads(replay.read_bytes())
                if isinstance(report, dict) and report.get("status") in (
                    "completed", "partial", "insufficient_history", "source_unavailable",
                ):
                    summary = {
                        "status": report["status"], "event_time": report.get("event_time", False),
                        "receipt_policy": report.get("receipt_policy"),
                        "completed_at_ms": report.get("completed_at_ms"),
                        "model_version": report.get("model_version"),
                        "series": {
                            sid: {k: item[k] for k in (
                                "paired_comparison", "issued_evaluation", "late_or_unknown_receipts",
                                "evaluation_after_ms", "rejected_receipts", "source_rows", "rows",
                                "feature_rows", "predicted_points_in_this_run", "reason", "status",
                            ) if k in item}
                            for sid, item in (report.get("series") or {}).items()
                        },
                    }
                    z.writestr("walkforward_summary.json", json.dumps(
                        _sanitize_record(summary, root_name), allow_nan=False, ensure_ascii=False,
                    ))
                    manifest_sources.append({"name": "walkforward_summary.json", "status": "ok", "sanitized": True})
            except (ValueError, TypeError, OSError, AttributeError):
                manifest_sources.append({"name": "walkforward_summary.json", "status": "error"})

        foundation: list[bytes] = []
        for name in ("foundation_events.previous.jsonl", "foundation_events.jsonl"):
            file = root / "data" / "foundation" / name
            try:
                for line in file.read_bytes().splitlines():
                    try:
                        record = json.loads(line)
                        if isinstance(record, dict) and int(record.get("timestamp_ms", 0)) >= cutoff:
                            safe_record = _sanitize_record(record, root_name)
                            foundation.append((json.dumps(
                                safe_record, ensure_ascii=False, separators=(",", ":"),
                            ) + "\n").encode("utf-8"))
                    except (TypeError, ValueError):
                        continue
            except FileNotFoundError:
                continue
        if foundation:
            z.writestr("foundation_events.jsonl", b"".join(foundation))
        manifest_sources.append({
            "name": "foundation_events.jsonl",
            "status": "ok" if foundation else "empty_or_missing",
            "records": len(foundation),
            "sanitized": True,
        })

        repair = _collector_repair_summary(root, graph_entries, cutoff, z, root_name=root_name)
        z.writestr("collector_repair.json", json.dumps(
            _sanitize_record(repair, root_name), ensure_ascii=False, separators=(",", ":"),
        ))
        collector_status = "ok" if all(item.get("status") == "ok" for item in repair.values()) else "partial"
        manifest_sources.append({
            "name": "collector_repair.json", "status": collector_status,
            "required": True, "graphs": list(repair.keys()), "sanitized": True,
        })
        for graph_id, detail in repair.items():
            if detail.get("changes_exported"):
                manifest_sources.append({
                    "name": f"{graph_id}_changes.jsonl", "status": "ok", "sanitized": True,
                })

        system_path = root / "data" / "logs" / "system.jsonl"
        system_lines, system_meta = _filter_jsonl(system_path, cutoff, sanitize=True, root_name=root_name)
        if system_lines:
            z.writestr("system.jsonl", b"".join(system_lines))
        system_meta["name"] = "system.jsonl"
        system_meta["status"] = "ok" if system_meta.get("exists") else "missing"
        system_meta["required"] = True
        system_meta["sanitized"] = True
        manifest_sources.append(system_meta)

        graph_log_dir = root / "data" / "logs" / "graphs"
        for graph in graph_entries:
            graph_name = str(graph.get("graph_name") or graph.get("graph_id"))
            gpath = graph_log_dir / f"{graph_name}.jsonl"
            g_lines, g_meta = _filter_jsonl(gpath, cutoff, sanitize=True, root_name=root_name)
            arc = f"graph_logs/{gpath.name}"
            if g_lines:
                z.writestr(arc, b"".join(g_lines))
            g_meta["name"] = arc
            g_meta["status"] = "ok" if g_meta.get("exists") else "missing"
            g_meta["required"] = True
            g_meta["sanitized"] = True
            manifest_sources.append(g_meta)

        ai_dir = root / "data" / "ai_engine"
        for fname, required in (
            ("dual_worker_status.json", True),
            ("dual_training_report.json", True),
            ("dual_worker_training_progress.json", False),
            ("dual_training_progress.json", False),
            ("last_good.json", False),
            ("worker_status.json", False),
        ):
            _add_json_file(
                z, f"worker/{fname}", ai_dir / fname, manifest_sources,
                root_name=root_name, required=required,
            )

        quality_root = root / "data" / "quality"
        for sid, model in _load_quality_targets(root, graph_entries):
            quality_path = quality_root / sid / model / "quality.json"
            _add_json_file(
                z, f"quality/{sid}/{model}/quality.json", quality_path, manifest_sources,
                root_name=root_name, required=True,
            )

        missing_required = [
            item["name"] for item in manifest_sources
            if item.get("required") and item.get("status") != "ok"
        ]
        status = (
            "missing" if not log.exists()
            else "empty_window" if not selected
            else "partial" if invalid or unsupported or missing_required
            else "ok"
        )
        range_payload = dict(
            requested_hours=hours, from_ms=cutoff, records=len(selected),
            diagnostics_status=status, schema_versions=sorted(versions),
            context_records=len(anchors), first_record_ms=first, last_record_ms=last,
            invalid_lines=invalid, unsupported_versions=unsupported,
            system_log_records=system_meta.get("records", 0), graphs_in_repair=graph_ids,
            selected_graphs=graph_ids, missing_required_sources=missing_required,
            quality_artifacts_expected=len(_load_quality_targets(root, graph_entries)),
            note="Earlier configuration/training records are included for context. Windows overlap. system.jsonl and graph_logs are path-sanitized.",
        )
        z.writestr("range.json", json.dumps(range_payload, separators=(",", ":")))
        manifest_sources.append({"name": "range.json", "status": "ok"})

        manifest = {
            "created_at_ms": int(time.time() * 1000), "requested_hours": hours,
            "cutoff_ms": cutoff, "project_root_name": root_name,
            "selected_graphs": graph_ids, "missing_required_sources": missing_required,
            "diagnostics_status": status, "sources": manifest_sources,
            "note": "Full training failure text lives in system.jsonl. Mirrors are not re-counted.",
        }
        z.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))

    for attempt in range(6):
        try:
            tmp.replace(target)
            break
        except PermissionError:
            if attempt == 5:
                target = target.with_name(f"analysis-{time.time_ns()}.zip")
                tmp.replace(target)
                break
            time.sleep(0.1 * (attempt + 1))

    size = target.stat().st_size
    print(target, size, "bytes")
    if status != "ok":
        print(f"WARNING: AI diagnostics {status}: {len(selected)} in range, {invalid} invalid, {unsupported} unsupported")
    return target, status, size, len(selected), invalid, unsupported


def _write_run_log(root, *, hours, target, status, size, records, invalid, unsupported, exit_code, error=None):
    log_dir = root / "data" / "ai_engine"
    log_dir.mkdir(parents=True, exist_ok=True)
    path = log_dir / "export_last_run.json"
    payload = {
        "timestamp_ms": int(time.time() * 1000), "executable": sys.executable,
        "python_version": sys.version.split()[0], "platform": platform.platform(),
        "cwd": str(Path.cwd()), "project_root": str(root), "hours": hours,
        "target": str(target) if target else None,
        "target_name": target.name if target else None,
        "bytes": size, "diagnostics_status": status, "records": records,
        "invalid_lines": invalid, "unsupported_versions": unsupported,
        "exit_code": exit_code, "error": error,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    with (log_dir / "export_runs.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export bounded analysis archive.")
    parser.add_argument("--hours", type=int, default=72)
    parser.add_argument(
        "--graphs", default="all",
        help="Comma-separated registered graph_id, series_id or graph_name values; default: all",
    )
    args = parser.parse_args()
    if args.hours < 1:
        parser.error("Use positive hours")
    root = Path(__file__).resolve().parent
    target = None
    status = "error"
    size = records = invalid = unsupported = 0
    err_msg = None
    exit_code = 1
    try:
        target, status, size, records, invalid, unsupported = export(root, args.hours, args.graphs)
        if status == "ok":
            exit_code = 0
        elif status in ("missing", "empty_window"):
            exit_code = 2
        elif status == "partial":
            exit_code = 3
        else:
            exit_code = 1
    except SystemExit:
        raise
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
        print(f"ERROR: {err_msg}", file=sys.stderr)
        status = "error"
        exit_code = 1
    try:
        log_path = _write_run_log(
            root, hours=args.hours, target=target, status=status, size=size,
            records=records, invalid=invalid, unsupported=unsupported,
            exit_code=exit_code, error=err_msg,
        )
        print(f"run_log: {log_path}")
    except Exception as log_exc:
        print(f"WARNING: could not write run log: {type(log_exc).__name__}", file=sys.stderr)
    sys.exit(exit_code)
