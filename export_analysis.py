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


def _sanitize_text(text: str, root_name: str = "project") -> str:
    if not text:
        return text
    text = _SENSITIVE_PATH.sub(f"<{root_name}>", text)
    text = _ABS_PATH.sub(f"<{root_name}>", text)
    return text


def _sanitize_record(obj: Any, root_name: str = "project") -> Any:
    if isinstance(obj, dict):
        return {k: _sanitize_record(v, root_name) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_record(v, root_name) for v in obj]
    if isinstance(obj, str):
        return _sanitize_text(obj, root_name)
    return obj


def _load_graph_ids(root: Path) -> list[str]:
    registry = root / "collector_v4" / "registry.json"
    try:
        data = json.loads(registry.read_text(encoding="utf-8"))
        graphs = data.get("graphs") or []
        ids = [str(g["graph_id"]) for g in graphs if isinstance(g, dict) and g.get("graph_id")]
        if ids:
            return ids
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return ["shad_rubika_traffic", "shad_rubika_sessions"]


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


def _add_json_file(z: zipfile.ZipFile, arcname: str, path: Path, manifest_sources: list) -> None:
    if not path.is_file():
        manifest_sources.append({"name": arcname, "status": "missing", "path": str(path.name)})
        return
    try:
        data = path.read_bytes()
        try:
            obj = json.loads(data)
            obj = _sanitize_record(obj)
            data = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        except (ValueError, TypeError):
            pass
        z.writestr(arcname, data)
        manifest_sources.append({"name": arcname, "status": "ok", "bytes": len(data), "path": path.name})
    except OSError as exc:
        manifest_sources.append({"name": arcname, "status": "error", "error": type(exc).__name__})


def _collector_repair_summary(root: Path, graph_ids: list[str], cutoff_ms: int, z: zipfile.ZipFile) -> dict:
    repair: dict[str, Any] = {}
    for graph in graph_ids:
        folder = root / "data" / "graphs" / graph
        path = folder / "hot" / f"{graph}_hot.sqlite"
        detail: dict[str, Any] = {}
        repair[graph] = detail
        if not path.is_file():
            detail["status"] = "not_initialized"
            continue
        try:
            with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=3)) as db:
                db.row_factory = sqlite3.Row
                db.execute("BEGIN")
                names = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                if "repair_slots" in names:
                    detail["outstanding"] = dict(db.execute("SELECT reason, count(*) FROM repair_slots GROUP BY reason"))
                    detail["recent_missing"] = [dict(r) for r in db.execute(
                        "SELECT slot, attempts, reason, due, last_attempt FROM repair_slots ORDER BY slot DESC LIMIT 100")]
                    scan = db.execute("SELECT full_ms, low, high FROM repair_scan WHERE id=1").fetchone()
                    detail["scan"] = dict(scan) if scan else None
                if "observed_changes" in names:
                    arc = f"{graph}_changes.jsonl"
                    with z.open(arc, "w") as stream:
                        for item in db.execute("SELECT * FROM observed_changes WHERE slot>=? ORDER BY slot", (cutoff_ms,)):
                            stream.write((json.dumps(dict(item), separators=(",", ":")) + "\n").encode("utf-8"))
                    detail["changes_exported"] = True
                if "samples" in names or "points" in names:
                    table = "samples" if "samples" in names else "points"
                    try:
                        row = db.execute(f"SELECT COUNT(*) AS n, MIN(slot) AS lo, MAX(slot) AS hi FROM {table}").fetchone()
                        if row:
                            detail["sample_span"] = {"count": row["n"], "min_slot": row["lo"], "max_slot": row["hi"]}
                    except sqlite3.Error:
                        pass
        except (OSError, sqlite3.Error) as exc:
            detail["error"] = type(exc).__name__
            detail["status"] = "error"
    return repair


def export(root: Path, hours: int):
    root = Path(root).resolve()
    root_name = root.name or "project"
    cutoff = int(time.time() * 1000) - hours * 3_600_000
    graph_ids = _load_graph_ids(root)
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
            line = line.rstrip(b"\r\n") + b"\n"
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
            "records_in_window": len(selected),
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
                    z.writestr("walkforward_summary.json", json.dumps(summary, allow_nan=False))
                    manifest_sources.append({"name": "walkforward_summary.json", "status": "ok"})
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
                            foundation.append(line + b"\n")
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
        })

        repair = _collector_repair_summary(root, graph_ids, cutoff, z)
        z.writestr("collector_repair.json", json.dumps(repair, separators=(",", ":")))
        manifest_sources.append({"name": "collector_repair.json", "status": "ok", "graphs": list(repair.keys())})

        system_path = root / "data" / "logs" / "system.jsonl"
        system_lines, system_meta = _filter_jsonl(system_path, cutoff, sanitize=True, root_name=root_name)
        if system_lines:
            z.writestr("system.jsonl", b"".join(system_lines))
        system_meta["name"] = "system.jsonl"
        system_meta["sanitized"] = True
        manifest_sources.append(system_meta)

        graph_log_dir = root / "data" / "logs" / "graphs"
        if graph_log_dir.is_dir():
            for gpath in sorted(graph_log_dir.glob("*.jsonl")):
                g_lines, g_meta = _filter_jsonl(gpath, cutoff, sanitize=True, root_name=root_name)
                arc = f"graph_logs/{gpath.name}"
                if g_lines:
                    z.writestr(arc, b"".join(g_lines))
                g_meta["name"] = arc
                g_meta["sanitized"] = True
                manifest_sources.append(g_meta)

        ai_dir = root / "data" / "ai_engine"
        for fname in ("dual_worker_status.json", "dual_worker_training_progress.json", "report.json", "worker_status.json"):
            _add_json_file(z, f"worker/{fname}", ai_dir / fname, manifest_sources)

        status = (
            "missing" if not log.exists()
            else "empty_window" if not selected
            else "partial" if invalid or unsupported
            else "ok"
        )
        range_payload = dict(
            requested_hours=hours, from_ms=cutoff, records=len(selected),
            diagnostics_status=status, schema_versions=sorted(versions),
            context_records=len(anchors), first_record_ms=first, last_record_ms=last,
            invalid_lines=invalid, unsupported_versions=unsupported,
            system_log_records=system_meta.get("records", 0), graphs_in_repair=graph_ids,
            note="Earlier configuration/training records are included for context. Windows overlap. system.jsonl and graph_logs are path-sanitized.",
        )
        z.writestr("range.json", json.dumps(range_payload, separators=(",", ":")))
        manifest_sources.append({"name": "range.json", "status": "ok"})

        manifest = {
            "created_at_ms": int(time.time() * 1000), "requested_hours": hours,
            "cutoff_ms": cutoff, "project_root_name": root_name,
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
        target, status, size, records, invalid, unsupported = export(root, args.hours)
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
