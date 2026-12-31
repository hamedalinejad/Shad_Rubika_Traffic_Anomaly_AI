"""Idempotent Collector V4 History Sync (Grafana or CSV).

No existing valid canonical slot is overwritten. Native source timestamps and
raw numeric values are preserved. All mutations reuse GraphStore's guarded
Hot/Cold writer and verified migration path; never write SQLite directly here.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import csv
import hashlib
import io
import json
import math
import time
from collections import defaultdict
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Callable

from collector_v4 import collector
from collector_v4.baseline_source import EXCLUDED_QUALITY, _numeric_equal
from collector_v4.storage import GraphStore, ROOT, write_json_atomic
from graph_identity import graph_name_for
from system_log import log_event

from collector_v4.grid import (STEP_MS, PHASE_MS, TOLERANCE_MS, DAY_MS, LAG_SECONDS,
                               canonical_slot, due_slot, interval_end, model_slot)
MAX_DAYS = 365
MAX_CSV_BYTES = 16 * 1024 * 1024
MAX_CSV_ROWS = 500_000
RECOGNIZED_TIME_FIELDS = ("timestamp_ms", "timestamp", "time", "clock", "datetime")
RECOGNIZED_VALUE_FIELDS = ("value_raw", "value", "traffic", "sessions", "count")


def window_for_days(now_ms: int, days: int, source_lag_seconds: int = LAG_SECONDS) -> tuple[int, int]:
    if not 1 <= int(days) <= MAX_DAYS:
        raise ValueError(f"Days must be 1..{MAX_DAYS}")
    upper = due_slot(now_ms, max(0, int(source_lag_seconds))) + STEP_MS
    return max(0, upper - int(days) * DAY_MS), upper


def expected_slots(start_ms: int, end_ms: int) -> range:
    first = start_ms + ((PHASE_MS - start_ms) % STEP_MS)
    return range(first, end_ms, STEP_MS)


def _existing_slots(store: GraphStore, start_ms: int, end_ms: int) -> tuple[set[int], set[int]]:
    """Returns eligible slots and unusable slots without modifying either store."""
    from collector_v4.baseline_source import _snapshots
    with _snapshots(store, wait_seconds=30) as snapshots:
        return _existing_slots_unlocked(store, start_ms, end_ms, snapshots)


def _existing_slots_unlocked(store: GraphStore, start_ms: int, end_ms: int, snapshots=None):
    eligible: set[int] = set()
    unusable: set[int] = set()
    gap_ms = int(store.graph.get("max_sample_gap_seconds", 0))*1000
    lower = max(0, int(start_ms) - (gap_ms+STEP_MS if gap_ms else TOLERANCE_MS))
    upper = int(end_ms) if gap_ms else int(end_ms) + TOLERANCE_MS
    # Conflicts can be recorded in Hot even when the authoritative raw row
    # lives in Cold; merge exclusions from both stores before counting slots.
    conflicted: set[int] = set()
    for path in (store.hot_path, store.cold_path):
        with (nullcontext(snapshots[path]) if snapshots else store._connect(path)) as db:
            conflicted.update(int(x[0]) for x in db.execute(
                "SELECT DISTINCT timestamp_ms FROM conflicts WHERE timestamp_ms BETWEEN ? AND ?",
                (lower, upper),
            ))
    # Preserve the same numeric identity check as the dashboard during a
    # partial Hot-to-Cold move. Only native timestamps in both stores can clash.
    hot: dict[int, object] = {}
    valid_times: set[int] = set()
    for path in (store.hot_path, store.cold_path):
        with (nullcontext(snapshots[path]) if snapshots else store._connect(path)) as db:
            for ts, val, quality, raw in db.execute(
                "SELECT timestamp_ms,value,grid_status,coalesce(value_raw,value) FROM raw_points "
                "WHERE timestamp_ms BETWEEN ? AND ? ORDER BY timestamp_ms",
                (lower, upper),
            ):
                ts = int(ts)
                slot = model_slot(ts, store.graph)
                if not gap_ms and not start_ms <= slot < end_ms:
                    continue
                if path == store.hot_path:
                    hot[ts] = raw
                elif ts in hot and not _numeric_equal(hot[ts], raw):
                    conflicted.add(ts)
                valid = (
                    str(quality or "unknown").strip().casefold() not in EXCLUDED_QUALITY
                    and ts not in conflicted
                    and val is not None and math.isfinite(float(val)) and float(val) >= 0
                )
                if valid:
                    valid_times.add(ts)
                else:
                    if start_ms <= slot < end_ms:
                        unusable.add(slot)
    previous = None
    for ts in (sorted(valid_times) if gap_ms else valid_times):
        slot = model_slot(ts, store.graph)
        if ts in conflicted:
            if start_ms <= slot < end_ms:
                unusable.add(slot)
            continue
        if start_ms <= slot < end_ms:
            eligible.add(slot)
        if gap_ms:
            # Coverage only: silence within the configured maximum interval
            # is normal. Never write a generated observation into storage.
            eligible.update(expected_slots(max(start_ms, ts), min(end_ms, ts+gap_ms+1)))
            # A long silence can fall between two audit checkpoints.
            # Mark the final empty interval even if it is still within tolerance.
            if previous is not None and ts-previous > gap_ms and slot-STEP_MS > interval_end(previous):
                eligible.discard(slot-STEP_MS)
            previous = ts
    return eligible, unusable - eligible


def _gaps(slots: list[int], max_slots: int = 90) -> list[tuple[int, int]]:
    """Merge consecutive missing slots, cap remote requests to three hours."""
    if not slots:
        return []
    result: list[tuple[int, int]] = []
    first = previous = slots[0]
    for ts in slots[1:]:
        if ts != previous + STEP_MS or (previous - first) // STEP_MS + 1 >= max_slots:
            result.append((first, previous))
            first = ts
        previous = ts
    result.append((first, previous))
    return result


def _gap_audit(missing: list[int], unusable: set[int], *, max_slots: int = 90) -> list[dict[str, int | str]]:
    """Describe each bounded repair task, including unusable slots within it."""
    reports: list[dict[str, int | str]] = []
    for first, last in _gaps(missing, max_slots=max_slots):
        count = ((last - first) // STEP_MS) + 1
        unusable_count = sum(1 for ts in range(first, last + STEP_MS, STEP_MS) if ts in unusable)
        reports.append({
            "start_ms": int(first),
            "end_ms": int(last),
            "missing_slots": int(count),
            "unusable_slots": int(unusable_count),
            "repair_method": "fill-missing-review-unusable" if unusable_count else "fill-missing-slots",
        })
    return reports


def preview_history(
    graph_id: str, days: int, *, root: Path = ROOT, now_ms: int | None = None,
    offset: int = 0, limit: int = 100,
) -> dict[str, Any]:
    """Read-only Hot/Cold inventory and paginated repair-gap preview."""
    if not 1 <= int(days) <= MAX_DAYS:
        raise ValueError(f"Days must be 1..{MAX_DAYS}")
    if int(offset) < 0 or not 1 <= int(limit) <= 500:
        raise ValueError("Invalid gap pagination")
    cfg = collector.load_registry()
    graph = next((g for g in cfg["graphs"]
                  if g["graph_id"] == graph_id or graph_name_for(g) == graph_id
                  or g.get("series_id") == graph_id), None)
    if graph is None:
        raise ValueError("Unknown registered query")
    graph_id = graph["graph_id"]
    now = int(now_ms if now_ms is not None else time.time() * 1000)
    start, end = window_for_days(now, int(days),
                                 int(cfg.get("expected_source_lag_seconds", LAG_SECONDS))
                                 + int(cfg.get("arrival_grace_seconds", 0)))
    store = GraphStore(graph, root=Path(root) / "data" / "graphs", hot_days=int(cfg.get("hot_days", 100)))
    eligible, unusable = _existing_slots(store, start, end)
    expected = len(expected_slots(start, end))
    missing = [ts for ts in expected_slots(start, end) if ts not in eligible]
    gap_reports = _gap_audit(missing, unusable, max_slots=90)
    page = gap_reports[int(offset):int(offset) + int(limit)]
    missing_count = len(missing)
    coverage = (len(eligible) / expected * 100.0) if expected else 100.0
    return {
        "ok": True,
        "read_only": True,
        "graph_name": graph_name_for(graph),
        "graph_id": graph_id,
        "series_id": graph["series_id"],
        "display_name": graph.get("display_name", graph_id),
        "max_sample_gap_seconds": graph.get("max_sample_gap_seconds"),
        "days": int(days),
        "window_from_ms": int(start),
        "first_expected_slot_ms": int(next(iter(expected_slots(start, end)))),
        "window_to_exclusive_ms": int(end),
        "last_expected_slot_ms": int(end - STEP_MS),
        "maturity_lag_seconds": int(cfg.get("expected_source_lag_seconds", LAG_SECONDS)) + int(cfg.get("arrival_grace_seconds", 0)),
        "scanned_at_ms": now,
        "expected_slots": int(expected),
        "eligible_slots": int(len(eligible)),
        "missing_slots": int(missing_count),
        "unusable_slots": int(len(unusable)),
        "coverage_pct": round(coverage, 3),
        "missing_pct": round((missing_count / expected * 100.0), 3) if expected else 0.0,
        "gap_range_count": int(len(gap_reports)),
        "gap_offset": int(offset),
        "gap_limit": int(limit),
        "gap_ranges": page,
        "has_more_gaps": int(offset) + len(page) < len(gap_reports),
        "next_gap_offset": int(offset) + len(page),
        "max_slots_per_grafana_task": 90,
        "max_task_duration_minutes": 180,
    }


def _timestamp(value: str) -> int:
    raw = value.strip()
    if not raw:
        raise ValueError("Blank timestamp")
    if raw.lstrip("+-").isdigit():
        number = int(raw)
        # Accept only Unix seconds or milliseconds; never silently guess ns/us.
        if 1_000_000_000 <= number <= 9_999_999_999:
            return number * 1000
        if 1_000_000_000_000 <= number <= 9_999_999_999_999:
            return number
        raise ValueError("CSV timestamps must be Unix seconds, milliseconds, or timezone-aware ISO8601")
    parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("ISO8601 CSV timestamps must include an explicit timezone")
    return int(parsed.timestamp() * 1000)


def parse_csv(content: bytes, start_ms: int, end_ms: int,
              value_aliases: tuple[str, ...] = (), *, native=False) -> dict[str, Any]:
    """Keep distinct source times for irregular graphs; otherwise select the nearest sample."""
    if len(content) > MAX_CSV_BYTES:
        raise ValueError("CSV exceeds the 16-MiB maximum")
    text = content.decode("utf-8-sig", errors="strict")
    sample = text[:8192]
    try:
        delimiter = csv.Sniffer().sniff(sample, delimiters=",;\t").delimiter
    except csv.Error:
        delimiter = ","
    reader = csv.DictReader(io.StringIO(text, newline=""), delimiter=delimiter)
    if not reader.fieldnames:
        raise ValueError("CSV header missing")
    fields = {str(f).strip().lower(): f for f in reader.fieldnames if f}
    time_field = next((fields[f] for f in RECOGNIZED_TIME_FIELDS if f in fields), None)
    value_field = next((fields[f] for f in (*RECOGNIZED_VALUE_FIELDS, *(alias.strip().casefold() for alias in value_aliases)) if f in fields), None)
    if not time_field or not value_field:
        raise ValueError("CSV requires timestamp_ms/timestamp/time/clock and value/value_raw columns")

    candidates: dict[int, tuple[int, int, str]] = {}
    ambiguous: set[int] = set()
    counts = defaultdict(int)
    for row in reader:
        counts["csv_rows"] += 1
        if counts["csv_rows"] > MAX_CSV_ROWS:
            raise ValueError("CSV exceeds the 500,000-row limit")
        try:
            ts = _timestamp(str(row.get(time_field) or ""))
            raw_value = str(row.get(value_field) or "").strip()
            val = Decimal(raw_value)
            if not val.is_finite() or val < 0 or val > Decimal("1e30"):
                raise ValueError("CSV value must be finite, non-negative and <=1e30")
        except (ValueError, InvalidOperation, OverflowError, TypeError):
            counts["invalid_csv_rows"] += 1
            continue
        slot, delta = (interval_end(ts), 0) if native else canonical_slot(ts)
        if not (start_ms <= slot < end_ms):
            counts["outside_window"] += 1
            continue
        if delta > 30_000:
            # Legacy diagnostic only. Delayed samples remain eligible.
            counts["off_grid_csv_rows"] += 1
            counts["delayed_csv_rows"] += 1
        canonical_raw = format(val, "f")
        if native:
            slot, delta = ts, 0
        current = candidates.get(slot)
        if current is None or delta < current[1]:
            candidates[slot] = (ts, delta, canonical_raw)
            ambiguous.discard(slot)
        elif delta == current[1] and Decimal(canonical_raw) != Decimal(current[2]):
            ambiguous.add(slot)
        else:
            counts["duplicate_csv_rows"] += 1
    for slot in ambiguous:
        candidates.pop(slot, None)
    counts["ambiguous_slots"] = len(ambiguous)
    return {"points": {slot: (entry[0], entry[2]) for slot, entry in candidates.items()},
            "audit": dict(counts)}


def _progress(path: Path | None, **fields: Any) -> None:
    if path:
        write_json_atomic(path, {"updated_at_ms": int(time.time() * 1000), **fields})


def sync_history(
    graph_id: str, days: int, *, mode: str = "grafana", root: Path = ROOT,
    csv_content: bytes | None = None, now_ms: int | None = None,
    progress_file: Path | None = None, recovery_only: bool = False,
    remote_fetcher: Callable[[dict, int, int], list[tuple[int, Any]]] | None = None,
) -> dict[str, Any]:
    """Repair mature history. Explicit native sync also checks populated intervals."""
    if mode not in {"grafana", "csv"}:
        raise ValueError("mode must be grafana or csv")
    if not 1 <= int(days) <= MAX_DAYS:
        raise ValueError("days must be 1..365")
    cfg = collector.load_registry()
    graph = next((g for g in cfg["graphs"]
                  if g["graph_id"] == graph_id or graph_name_for(g) == graph_id
                  or g.get("series_id") == graph_id), None)
    if graph is None:
        raise ValueError("Unknown registered query")
    graph_id = graph["graph_id"]
    if mode == "csv" and csv_content is None:
        raise ValueError("CSV bytes required")
    now = int(now_ms if now_ms is not None else time.time() * 1000)
    start, end = window_for_days(now, int(days),
                                 int(cfg.get("expected_source_lag_seconds", LAG_SECONDS))
                                 + int(cfg.get("arrival_grace_seconds", 0)))
    store = GraphStore(graph, root=Path(root) / "data" / "graphs", hot_days=int(cfg.get("hot_days", 100)))
    _progress(progress_file, status="running", phase="scanning_hot_cold", percent=1,
              graph_id=graph_id, mode=mode, days=days,
              message="Scanning canonical two-minute slots across Hot and Cold")
    eligible, unusable = _existing_slots(store, start, end)
    missing = [ts for ts in expected_slots(start, end) if ts not in eligible]
    native = bool(graph.get("max_sample_gap_seconds"))
    csv_data = parse_csv(csv_content, start, end, value_aliases=(str(graph.get("value_alias", "")),),
                         native=native) if mode == "csv" else None
    if mode == "csv":
        candidates = csv_data["points"]
        if native:
            missing_csv = sorted(candidates)
            tasks = [missing_csv[i:i + 2_000] for i in range(0, len(missing_csv), 2_000)]
        else:
            tasks = [missing[i:i + 2_000] for i in range(0, len(missing), 2_000)]
    else:
        # A populated slot can still contain additional native samples.
        tasks = _gaps(list(expected_slots(start, end)) if native and not recovery_only else missing, max_slots=90)
    _progress(progress_file, status="running", phase="syncing", percent=3,
              graph_id=graph_id, days=days, mode=mode, expected_slots=len(expected_slots(start, end)),
              already_complete=len(eligible), missing_before=len(missing),
              task_count=len(tasks), message="Checking native timestamps" if native else "Filling missing slots")

    client = None
    query_hash = "csv:" + hashlib.sha256(csv_content).hexdigest() if csv_content is not None else "grafana:" + hashlib.sha256((Path(root) / graph["query_file"]).read_bytes()).hexdigest()
    if mode == "grafana" and remote_fetcher is None and tasks:
        client = collector._client(cfg)
    counters = defaultdict(int)
    failed_ranges = []
    for i, task in enumerate(tasks):
        if mode == "csv":
            needed = task
            rows = [candidates[slot] for slot in needed if slot in candidates]
            counters["csv_missing_candidates"] += len(rows)
        else:
            low, high = task
            if native and recovery_only:
                # Recover the leading part of an outage even when tolerance
                # covered those first empty intervals in the inventory.
                padding = math.ceil(graph["max_sample_gap_seconds"]*1000/STEP_MS)*STEP_MS
                low = max(start, low-padding)
                high = min(end-STEP_MS, high+STEP_MS)
            needed = list(range(low, high + STEP_MS, STEP_MS))
            left, right = ((low - STEP_MS + 1, high + 1) if native else
                           (low - TOLERANCE_MS, high + TOLERANCE_MS + 1))
            if remote_fetcher is not None:
                rows = remote_fetcher(graph, left, right)
            else:
                rows, retries, requests, errors = collector._fetch_chunk(
                    client, graph, left, right,
                    collector._max_points_for_range(cfg, graph, store, [(left, right)]),
                    max(0, min(5, int(cfg.get("chunk_retries", 3)))),
                    minimum_split_seconds=int(cfg.get("minimum_payload_chunk_seconds", 60)),
                )
                counters["grafana_requests"] += requests
                counters["grafana_retries"] += retries
                if errors:
                    counters["failed_requests"] += len(errors)
                    failed_ranges.append({"start_ms": low, "end_ms": high,
                                          "error": str(errors[0].get("message", "Fetch error"))[:240]})
            # Fixed feeds select the nearest sample. Irregular feeds group
            # only identical native timestamps, preserving every distinct time.
            candidates: dict[int, tuple[int, int, str]] = {}
            ambiguous: set[int] = set()
            needed_set = set(needed)
            for raw_ts, raw_value in rows:
                try:
                    ts = int(raw_ts)
                    slot, distance = (model_slot(ts, graph), 0) if native else canonical_slot(ts)
                    if slot not in needed_set:
                        continue
                    value = Decimal(str(raw_value))
                    if not value.is_finite() or value < 0 or value > Decimal("1e30"):
                        counters["invalid_source_rows"] += 1
                        continue
                    raw = format(value, "f")
                    if native:
                        slot, distance = ts, 0
                    cur = candidates.get(slot)
                    if cur is None or distance < cur[1]:
                        candidates[slot] = (ts, distance, raw)
                        ambiguous.discard(slot)
                    elif distance == cur[1] and Decimal(raw) != Decimal(cur[2]):
                        ambiguous.add(slot)
                except (ValueError, TypeError, InvalidOperation):
                    counters["invalid_source_rows"] += 1
            for slot in ambiguous:
                candidates.pop(slot, None)
            counters["ambiguous_source_slots"] += len(ambiguous)
            rows = [(v[0], v[2]) for v in candidates.values()]

        # Re-evaluate the exact needed slots immediately before insertion,
        # so a concurrent collector or another migration cannot be overwritten.
        with store.data_snapshot_lock(wait_seconds=30):
            if native:
                # GraphStore deduplicates by native timestamp and records conflicts.
                keep = rows
            else:
                latest_eligible, _ = _existing_slots_unlocked(store, min(needed), max(needed) + STEP_MS)
                keep = [(int(ts), val) for ts, val in rows if canonical_slot(int(ts))[0] not in latest_eligible]
            if keep:
                stats = store._insert_points_unlocked(keep, query_hash, historical_backfill=True,
                                           max_source_lag_seconds=float(cfg.get("max_source_lag_seconds", 1800)))
                counters["inserted_raw_points"] += stats["inserted"]
                counters["already_present_native"] += stats["already_present"]
                counters["conflicts"] += stats["conflicts"]
                counters["invalid_insert_rows"] += stats["invalid"]
        if (i + 1) % 8 == 0 or i + 1 == len(tasks):
            _progress(progress_file, status="running", phase="syncing",
                      percent=min(97, 3 + 94 * (i + 1) / max(1, len(tasks))),
                      graph_id=graph_id, days=days, mode=mode,
                      completed_tasks=i + 1, task_count=len(tasks),
                      inserted_raw_points=counters["inserted_raw_points"],
                      failed_requests=counters["failed_requests"],
                      message=f"Processed {i + 1}/{len(tasks)} ranges")

    # Move after sync, under GraphStore's snapshot lock; Hot->Cold verification
    # commits Cold first and deletes from Hot only after a full-row comparison.
    _progress(progress_file, status="running", phase="hot_cold_verification", percent=98,
              graph_id=graph_id, days=days, mode=mode, message="Verifying Hot/Cold placement and remaining gaps")
    moved = store.move_expired(now, refresh=False)
    store.refresh_metadata()
    eligible_after, unusable_after = _existing_slots(store, start, end)
    outstanding = [slot for slot in expected_slots(start, end) if slot not in eligible_after]
    ambiguous = counters["ambiguous_source_slots"] + (csv_data["audit"]["ambiguous_slots"] if csv_data else 0)
    result = {
        "status": "partial" if outstanding or failed_ranges or counters["conflicts"] or ambiguous else "completed",
        "max_sample_gap_seconds": graph.get("max_sample_gap_seconds"),
        "conflicts": counters["conflicts"],
        "graph_name": graph_name_for(graph),
        "graph_id": graph_id, "series_id": graph["series_id"], "days": int(days),
        "source": mode, "window_from_ms": start, "window_to_ms": end,
        "expected_slots": len(expected_slots(start, end)),
        "eligible_before": len(eligible), "missing_before": len(missing),
        "eligible_after": len(eligible_after), "missing_after": len(outstanding),
        "unusable_before": len(unusable), "unusable_after": len(unusable_after),
        "inserted_raw_points": counters["inserted_raw_points"], "moved_to_cold": moved,
        "failed_requests": counters["failed_requests"], "failed_ranges": failed_ranges[:30],
        "ambiguous_source_slots": ambiguous,
        "remaining_gaps_preview": _gaps(outstanding)[:30],
        "csv_audit": csv_data["audit"] if csv_data is not None else None,
        "completed_at_ms": int(time.time() * 1000),
    }
    _progress(progress_file, **result, phase="complete", percent=100,
              message="History sync complete" if result["status"] == "completed" else "History sync partial")
    if graph.get("graph_name"):
        try:
            log_event(
                "history_sync", graph_name=graph["graph_name"], graph_id=graph_id,
                series_id=graph.get("series_id"), source="collector_v4_history_sync",
                level="info" if result["status"] == "completed" else "warning",
                message=f"history sync {result['status']}",
                status=result["status"], mode=mode, days=int(days),
                inserted_raw_points=result["inserted_raw_points"],
                missing_after=result["missing_after"], failed_requests=result["failed_requests"],
                conflicts=result["conflicts"], moved_to_cold=result["moved_to_cold"],
                root=str(root),
            )
        except Exception:
            pass
    return result


def main():
    parser = argparse.ArgumentParser(description="Gap-only Collector V4 History Sync")
    parser.add_argument("--graph", required=True)
    parser.add_argument("--days", type=int, required=True)
    parser.add_argument("--mode", choices=("grafana", "csv"), default="grafana")
    parser.add_argument("--csv-file")
    parser.add_argument("--progress-file")
    parser.add_argument("--root", default=str(ROOT))
    args = parser.parse_args()
    progress = Path(args.progress_file) if args.progress_file else None
    try:
        content = Path(args.csv_file).read_bytes() if args.csv_file else None
        result = sync_history(args.graph, args.days, mode=args.mode,
                              root=Path(args.root), csv_content=content,
                              progress_file=progress)
        print(json.dumps(result, indent=2, ensure_ascii=False))
    except Exception as exc:
        _progress(progress, status="failed", phase="failed", percent=0,
                  error=f"{type(exc).__name__}: {exc}", message="History sync failed")
        raise
    finally:
        # Uploaded CSV is transient, never retained in the data directory.
        if args.csv_file:
            try:
                Path(args.csv_file).unlink(missing_ok=True)
            except OSError:
                pass


if __name__ == "__main__":
    main()
