"""Initial, incremental and recovery collection for Formula V4 graph stores."""
from __future__ import annotations

import hashlib
import json
import math
import re
import sys
import time
import threading
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, as_completed, wait
from datetime import datetime, timezone
from pathlib import Path

# Make direct execution independent of the caller's current working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from collector_v4.grafana_client import GrafanaClient, GrafanaClientError
from collector_v4.extract import extract_points, EmptyResultError
from collector_v4.storage import GraphStore, ROOT
from collector_v4.grid import LAG_SECONDS, canonical_slot, due_slot, next_poll
from graph_identity import graph_name_for, safe_graph_name
from system_log import log_event

CONFIG = Path(__file__).with_name("registry.json")
# A one-hour-or-longer empty historical response is treated as incomplete, not complete history.
_EMPTY_MULTI_HOUR_RETRY_THRESHOLD_MS = 60 * 60 * 1000


def _graph_event(graph, kind, message, *, level="info", fields=None, **extra):
    name = graph.get("graph_name")
    if not name:
        return
    payload = dict(fields or {})
    payload.update(extra)
    try:
        log_event(kind, graph_name=name, graph_id=graph.get("graph_id"),
                  series_id=graph.get("series_id"), level=level,
                  source="collector_v4", message=message, root=globals().get("ROOT"),
                  **payload)
    except Exception:
        pass


def load_registry():
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError("Formula V4 registry must be a JSON object.")
    for option, default in (("expected_source_lag_seconds", LAG_SECONDS), ("arrival_grace_seconds", 60)):
        value = cfg.get(option, default)
        if type(value) is not int or value < 0:
            raise ValueError(f"{option} must be a non-negative integer")
    offsets = cfg.get("collection_offsets_seconds")
    if offsets is not None and (not isinstance(offsets, list) or not offsets
            or not all(type(x) is int and 0 <= x < 120 for x in offsets)
            or offsets != sorted(set(offsets))):
        raise ValueError("collection_offsets_seconds must be ordered, unique integers in 0..119")
    graphs = cfg.get("graphs")
    if not isinstance(graphs, list) or not graphs:
        raise ValueError("Formula V4 registry must contain at least one graph.")
    seen_graphs, seen_series, seen_names = set(), set(), set()
    root = ROOT.resolve()
    for graph in graphs:
        if not isinstance(graph, dict):
            raise ValueError("Every Formula V4 graph entry must be an object.")
        graph_id = str(graph.get("graph_id") or "")
        series_id = str(graph.get("series_id") or "")
        itemid = str(graph.get("itemid") or "")
        legacy = graph.get("legacy_store_id")
        if legacy:
            if not re.fullmatch(r"[A-Za-z0-9_-]+", legacy) or legacy.casefold() in seen_graphs:
                raise ValueError(f"Duplicate or unsafe legacy store: {legacy}")
            seen_graphs.add(legacy.casefold())
        gap = graph.get("max_sample_gap_seconds", 0)
        if type(gap) is not int or (gap and not 120 <= gap <= 3600):
            raise ValueError(f"{graph_id}: invalid max_sample_gap_seconds")
        if graph_id.casefold() in seen_graphs or not re.fullmatch(r"[A-Za-z0-9_-]+", graph_id):
            raise ValueError(f"Duplicate or unsafe graph id: {graph_id}")
        if series_id.casefold() in seen_series or not re.fullmatch(r"[A-Za-z0-9_-]+", series_id):
            raise ValueError(f"Duplicate or unsafe series id: {series_id}")
        if not re.fullmatch(r"[0-9]+", itemid):
            raise ValueError(f"{graph_id}: itemid must contain digits only.")
        if not str(graph.get("value_alias") or "").strip():
            raise ValueError(f"{graph_id}: value_alias is required.")
        explicit_name = str(graph.get("graph_name") or "").strip()
        if explicit_name:
            graph_name = safe_graph_name(explicit_name)
            if not graph_name:
                raise ValueError(f"{graph_id}: unsafe graph_name: {explicit_name}")
            if str(graph.get("value_alias") or "").strip() != graph_name:
                raise ValueError(f"{graph_id}: value_alias must equal the exact canonical graph_name.")
        else:
            graph_name = graph_name_for(graph)
        if graph_name.casefold() in seen_names:
            raise ValueError(f"Duplicate or unsafe graph name: {graph_name}")
        seen_names.add(graph_name.casefold())
        graph["graph_name"] = graph_name
        query_file = str(graph.get("query_file") or "")
        query_path = (root / query_file).resolve()
        if root not in query_path.parents or not query_path.is_file():
            raise ValueError(f"{graph_id}: query_file is missing or outside the project root.")
        graph["itemid"] = itemid
        seen_graphs.add(graph_id.casefold())
        seen_series.add(series_id.casefold())
    return cfg


def validate_registry(cfg=None):
    """Validate every V4 source query without contacting Grafana."""
    cfg = cfg or load_registry()
    validated = []
    for graph in cfg["graphs"]:
        _body(graph, 0, 120_000, 2_000)
        validated.append({
            "graph_name": graph_name_for(graph),
            "graph_id": graph["graph_id"],
            "series_id": graph["series_id"],
            "itemid": graph["itemid"],
            "query_file": graph["query_file"],
        })
    return validated


def _client(cfg):
    return GrafanaClient.from_endpoint({**cfg, "_endpoint_name": cfg.get("endpoint", "main")})


def _body(graph, start_ms, end_ms, max_points):
    template = json.loads((ROOT / graph["query_file"]).read_text(encoding="utf-8"))
    queries = template.get("queries") or []
    if len(queries) != 1:
        raise ValueError(f"{graph['graph_id']}: expected one datasource query")
    query = queries[0]
    source_sql = str(query.get("rawSql") or "")
    datasource = query.get("datasource") if isinstance(query.get("datasource"), dict) else {}
    table_match = re.search(r"\bFROM\s+([A-Za-z0-9_]+)\.history_uint\b", source_sql, re.I)
    itemid_match = re.search(r"\bitemid\s*=\s*['\"]?([0-9]+)['\"]?", source_sql, re.I)
    if (
        str(datasource.get("type") or "").casefold() != "mysql"
        or not str(datasource.get("uid") or "").strip()
        or query.get("rawQuery") is not True
        or str(query.get("format") or "").casefold() != "table"
        or not table_match
        or table_match.group(1).casefold() != "zabbix"
        or not itemid_match
        or itemid_match.group(1) != str(graph["itemid"])
    ):
        raise ValueError(f"{graph['graph_id']}: query must be a raw MySQL table query matching zabbix.history_uint and the registered itemid")
    alias = graph["value_alias"].replace("'", "''")
    if "graph_name" in graph:
        template_alias = re.search(r"\bAS\s+'((?:[^']|'')*)'", source_sql, re.I)
        if template_alias and template_alias.group(1).replace("''", "'") != graph["value_alias"]:
            raise ValueError(
                f"{graph['graph_id']}: query alias must match the canonical graph_name {graph['value_alias']!r}"
            )
    # Zabbix history_uint.clock is integer seconds. Use ceil bounds so the
    # SQL range exactly represents [start_ms, end_ms): no pre-range point is
    # accidentally included and no in-range final second is dropped.
    start_seconds = (int(start_ms) + 999) // 1000
    end_seconds = (int(end_ms) + 999) // 1000
    query["rawSql"] = (
        f"SELECT clock*1000 AS time, CAST(value AS CHAR) AS '{alias}' "
        f"FROM zabbix.history_uint WHERE itemid='{graph['itemid']}' "
        f"AND clock >= {start_seconds} AND clock < {end_seconds} ORDER BY clock ASC"
    )
    query["maxDataPoints"] = max(2000, int(max_points))
    query["intervalMs"] = 1000
    template["from"] = datetime.fromtimestamp(start_ms / 1000, timezone.utc).isoformat()
    template["to"] = datetime.fromtimestamp(end_ms / 1000, timezone.utc).isoformat()
    return template


def _is_payload_too_large(exc: BaseException) -> bool:
    kind = str(getattr(exc, "kind", "") or "").casefold()
    status = getattr(exc, "status", None)
    message = str(exc).casefold()
    return (
        kind == "payload_too_large"
        or status == 413
        or "payload too large" in message
        or "response exceeded" in message
        or "max response size" in message
    )


def _is_retryable_chunk_error(exc: BaseException) -> bool:
    """Retry transport/transient server failures, not auth, query or schema errors."""
    if isinstance(exc, GrafanaClientError):
        kind = str(exc.kind or "").casefold()
        if kind in {"network", "timeout", "json"}:
            return True
        if kind == "http":
            status = int(exc.status or 0)
            return status in {408, 425, 429} or 500 <= status <= 599
        return False
    return isinstance(exc, (TimeoutError, ConnectionError, EmptyResultError))


def _chunk_error(exc: BaseException, *, retryable: bool) -> dict:
    return {
        "retryable": bool(retryable),
        "message": f"{type(exc).__name__}: {exc}"[:1000],
    }


def _fetch_chunk(
    client, graph, start_ms, end_ms, max_points, retries,
    *, request_semaphore=None, minimum_split_seconds=60,
):
    """Fetch a range; retain successful split children if a sibling fails.

    Return (points, retry_count, request_count, errors). A successful split
    parent contributes no error of its own; failed leaf ranges remain visible
    to the caller so their successful siblings can still be persisted.
    """
    for attempt in range(retries + 1):
        try:
            if request_semaphore is not None:
                request_semaphore.acquire()
            try:
                payload = client.query(_body(graph, start_ms, end_ms, max_points))
            finally:
                if request_semaphore is not None:
                    request_semaphore.release()
            try:
                points = extract_points(
                    payload,
                    ["time", "clock*1000", "Time"],
                    [graph["value_alias"], "value", "Value"],
                    preserve_raw_values=True,
                )
            except EmptyResultError as exc:
                if int(end_ms) - int(start_ms) >= _EMPTY_MULTI_HOUR_RETRY_THRESHOLD_MS:
                    raise EmptyResultError(
                        "Empty successful response for a historical range of at least one hour."
                    ) from exc
                points = []
            return points, attempt, attempt + 1, []
        except Exception as exc:
            if _is_payload_too_large(exc):
                minimum_ms = max(1, int(float(minimum_split_seconds) * 1000))
                if int(end_ms) - int(start_ms) > minimum_ms:
                    midpoint = int(start_ms) + (int(end_ms) - int(start_ms)) // 2
                    left = _fetch_chunk(
                        client, graph, start_ms, midpoint, max_points, retries,
                        request_semaphore=request_semaphore,
                        minimum_split_seconds=minimum_split_seconds,
                    )
                    right = _fetch_chunk(
                        client, graph, midpoint, end_ms, max_points, retries,
                        request_semaphore=request_semaphore,
                        minimum_split_seconds=minimum_split_seconds,
                    )
                    return (
                        left[0] + right[0],
                        attempt + left[1] + right[1],
                        attempt + 1 + left[2] + right[2],
                        left[3] + right[3],
                    )
                return [], attempt, attempt + 1, [
                    _chunk_error(exc, retryable=False)
                ]

            retryable = _is_retryable_chunk_error(exc)
            if not retryable:
                return [], attempt, attempt + 1, [
                    _chunk_error(exc, retryable=False)
                ]
            if attempt < retries:
                time.sleep(min(8.0, 0.75 * (2 ** attempt)))
                continue
            return [], attempt, attempt + 1, [
                _chunk_error(exc, retryable=True)
            ]

    return [], retries, retries + 1, [
        {"retryable": True, "message": "Chunk retries exhausted."}
    ]

def _chunk_ranges(start_ms: int, end_ms: int, chunk_days: int):
    chunk_ms = max(1, int(chunk_days)) * 86400000
    # Anchor every chunk boundary to the expected odd-minute 120s phase.
    # Five-day chunks are an exact multiple of 120s, so this prevents a source
    # sample delayed by a few seconds from straddling two historical chunks.
    phase_ms, grid_ms = 60_000, 120_000
    requested_start = max(0, int(start_ms))
    aligned_start = requested_start - ((requested_start - phase_ms) % grid_ms)
    aligned_start = max(0, aligned_start)
    return [
        (cursor, min(int(end_ms), cursor + chunk_ms))
        for cursor in range(aligned_start, int(end_ms), chunk_ms)
    ]


def _classify_lagged_ranges(ranges, *, now_ms: int, max_source_lag_seconds: float):
    """Split long restart gaps at the live-lag boundary.

    Without this split, a seven-day incremental catch-up is incorrectly marked
    stale and hidden from baseline/AI. Preserve the native 120-second slot grid.
    """
    lag_boundary = int(now_ms - max(0.0, float(max_source_lag_seconds)) * 1000)
    # First odd-minute slot at/after the allowed live time horizon.
    boundary = lag_boundary + ((60_000 - lag_boundary) % 120_000)
    classified = []
    for first, last in ranges:
        first, last = int(first), int(last)
        if last <= first:
            continue
        if first < boundary < last:
            classified.extend([(first, boundary, True), (boundary, last, False)])
        else:
            classified.append((first, last, last <= boundary))
    return classified


def _max_points_for_range(cfg, graph, store, ranges):
    durations = [max(1, end - start) for start, end in ranges]
    max_duration_seconds = max(durations, default=86400000) / 1000.0
    cadence = None
    try:
        meta = json.loads(store.metadata_path.read_text(encoding="utf-8"))
        cadence = (meta.get("coverage") or {}).get("inferred_cadence_seconds")
    except (OSError, ValueError, TypeError):
        pass
    if cadence is None:
        cadence = graph.get("fallback_cadence_seconds", cfg.get("fallback_cadence_seconds", 10))
    try:
        cadence = float(cadence)
    except (TypeError, ValueError):
        cadence = 10.0
    if not math.isfinite(cadence) or cadence <= 0:
        cadence = 10.0
    estimated = int(math.ceil(max_duration_seconds / cadence * 1.25))
    hard_cap = max(2000, int(cfg.get("max_data_points_per_chunk", 1_000_000)))
    return min(hard_cap, max(2000, estimated))


def _expected_grid_coverage(start_ms, end_ms, points, *, now_ms, source_lag_seconds=LAG_SECONDS, grace_seconds=0):
    """Audit every mature expected 120-second slot in the requested half-open chunk.

    Source timestamps are mapped to the nearest odd-minute slot for auditing only.
    Raw timestamps remain untouched in storage. Unlike the previous implementation,
    the expected grid is derived from the chunk bounds, not the first/last observed
    samples, so leading, trailing and completely empty gaps are visible.
    """
    grid_ms = 120_000
    phase_ms = 60_000
    cutoff = int(now_ms) - (max(0, int(source_lag_seconds)) + max(0, int(grace_seconds))) * 1000
    # Audit nominal slots, not the raw clock of a sample that may be 60s late.
    mature_end_ms = min(int(end_ms), cutoff + 1)
    first_expected = int(start_ms) + ((phase_ms - int(start_ms)) % grid_ms)
    expected_slots = list(range(first_expected, mature_end_ms, grid_ms))
    expected_set = set(expected_slots)

    timestamps = set()
    for item in points:
        try:
            ts = int(item[0])
        except (TypeError, ValueError, IndexError, OverflowError):
            continue
        if int(start_ms) <= ts < int(end_ms) and canonical_slot(ts)[0] in expected_set:
            timestamps.add(ts)

    ordered = sorted(timestamps)
    deltas = [right - left for left, right in zip(ordered, ordered[1:]) if right > left]
    cadence_ms = sorted(deltas)[len(deltas) // 2] if deltas else None
    mapped_slots: set[int] = set()
    offsets: list[int] = []
    for ts in ordered:
        slot, distance = canonical_slot(ts)
        mapped_slots.add(slot)
        offsets.append(distance)

    missing_slots = [slot for slot in expected_slots if slot not in mapped_slots]
    missing_ranges = []
    for slot in missing_slots:
        if missing_ranges and slot == missing_ranges[-1][1] + grid_ms:
            missing_ranges[-1][1] = slot
        else:
            missing_ranges.append([slot, slot])

    off_grid = sum(1 for offset in offsets if offset > 30_000)  # historical diagnostic only
    expected_count = len(expected_slots)
    observed_count = len(mapped_slots)
    return {
        "expected_points": expected_count,
        "observed_grid_points": observed_count,
        "missing_points": len(missing_slots),
        "coverage_ratio": round(observed_count / expected_count, 6) if expected_count else None,
        "audit_mature": bool(expected_count),
        "off_grid_points": off_grid, "delayed_points": off_grid,
        "missing_ranges": [
            {"start_ms": int(start), "end_ms": int(end)}
            for start, end in missing_ranges[:1000]
        ],
        "observed_intervals": len(deltas),
        "median_interval_seconds": round(cadence_ms / 1000.0, 3) if cadence_ms else None,
        "timestamp_phase_assessment": (
            "not_mature" if not expected_count else
            "odd_minute_phase_60s" if off_grid == 0
            else "odd_minute_phase_with_delayed_or_off_phase_samples"
        ),
        "timestamp_offset_max_ms": max(offsets) if offsets else None,
        "timestamp_offset_p95_ms": (
            float(sorted(offsets)[min(len(offsets) - 1, int(math.ceil(len(offsets) * 0.95)) - 1)])
            if offsets else None
        ),
    }

def _fetch(client, graph, ranges, cfg, store, query_hash, *, historical_ranges=None, request_semaphore=None, rolling_ranges=()):
    ranges = list(dict.fromkeys((int(start), int(end)) for start, end in ranges if end > start))
    if not ranges:
        return {
            "received": 0, "inserted": 0, "already_present": 0,
            "duplicates_in_batch": 0, "conflicts": 0, "invalid": 0,
            "failed_chunks": 0, "retried_chunks": 0, "retries_total": 0,
            "expected_points": 0, "missing_points": 0, "off_grid_points": 0,
        }

    chunk_days = max(1, int(cfg.get("chunk_days", 5)))
    workers = max(1, min(8, int(cfg.get("initial_fetch_workers", 4)), len(ranges)))
    retries = max(0, min(5, int(cfg.get("chunk_retries", 3))))
    minimum_split_seconds = max(1, int(cfg.get("minimum_payload_chunk_seconds", 60)))
    max_points = _max_points_for_range(cfg, graph, store, ranges)
    totals = {
        "received": 0,
        "inserted": 0,
        "already_present": 0,
        "duplicates_in_batch": 0,
        "conflicts": 0,
        "invalid": 0,
        "failed_chunks": 0,
        "retried_chunks": 0,
        "retries_total": 0,
        "expected_points": 0,
        "missing_points": 0,
        "off_grid_points": 0,
    }

    print(
        f"{graph['graph_id']}: fetching {len(ranges)} chunks with {workers} workers "
        f"(maxDataPoints={max_points:,}; chunk target={chunk_days} days)"
    )
    historical_ranges = historical_ranges or set()
    for start, end in ranges:
        store.record_chunk(
            start, end, "in_progress", historical_backfill=(start, end) in historical_ranges, attempts=0
        )

    def submit_next(pool, iterator, pending):
        try:
            start, end = next(iterator)
        except StopIteration:
            return False
        future = pool.submit(
            _fetch_chunk, client, graph, start, end, max_points, retries,
            request_semaphore=request_semaphore,
            minimum_split_seconds=minimum_split_seconds,
        )
        pending[future] = (start, end)
        return True

    # Keep only a fixed-size set of response bodies/Futures alive at a time.
    range_iterator = iter(ranges)
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="v4-fetch") as pool:
        pending = {}
        for _ in range(min(workers, len(ranges))):
            submit_next(pool, range_iterator, pending)
        while pending:
            completed, _ = wait(tuple(pending), return_when=FIRST_COMPLETED)
            for future in completed:
                start, end = pending.pop(future)
                label = datetime.fromtimestamp(start / 1000, timezone.utc).strftime("%Y-%m-%d %H:%M")
                historical_backfill = (start, end) in historical_ranges
                try:
                    fetched = future.result()
                    # Keep compatibility with focused callers/tests that still
                    # provide the original two-field (points, retries) result.
                    if len(fetched) == 2:
                        points, retries_used = fetched
                        request_count = retries_used + 1
                        errors = []
                    else:
                        points, retries_used, request_count, errors = fetched
                    stats = store.insert_points(
                        points, query_hash,
                        historical_backfill=historical_backfill,
                        max_source_lag_seconds=float(cfg.get("max_source_lag_seconds", 1800)),
                        future_tolerance_seconds=float(cfg.get("future_timestamp_tolerance_seconds", 120)),
                    )
                    timing_stats = _expected_grid_coverage(
                        start, end, points, now_ms=int(time.time() * 1000),
                        source_lag_seconds=float(cfg.get("expected_source_lag_seconds", LAG_SECONDS)),
                        grace_seconds=float(cfg.get("arrival_grace_seconds", 60)),
                    )
                    if graph.get("max_sample_gap_seconds"):
                        # The persisted native interval audit in repair.run
                        # owns coverage; a two-minute phase is not required.
                        timing_stats.update(expected_points=0, missing_points=0, off_grid_points=0,
                                            audit_mature=False, missing_ranges=[], coverage_ratio=None,
                                            timestamp_phase_assessment="irregular_native")
                    stats.update(timing_stats)
                    stats["request_attempts"] = int(request_count)
                    rolling = (start,end) in rolling_ranges
                    # Inspect persisted, usable slots after all parallel inserts.
                    # A single HTTP page cannot establish whether a gap is real.
                    if errors:
                        permanent_only = any(not bool(item.get("retryable")) for item in errors)
                        chunk_status = "blocked" if permanent_only else "failed"
                        detail = " | ".join(str(item.get("message") or "Unknown chunk error") for item in errors)
                        store.record_chunk(
                            start, end, chunk_status,
                            historical_backfill=historical_backfill,
                            attempts=request_count, stats=stats, error=detail,
                        )
                        totals["failed_chunks"] += 1
                    elif not rolling and stats.get("audit_mature") and int(stats.get("missing_points", 0)) > 0:
                        # A successful HTTP response is not a complete historical chunk.
                        # Keep it in the durable recovery ledger; retrying the same
                        # source range is safe because inserts are idempotent.
                        missing = int(stats.get("missing_points", 0))
                        detail = (
                            f"Coverage incomplete: {missing}/{int(stats.get('expected_points', 0))} "
                            "expected 120-second slots are missing."
                        )
                        store.record_chunk(
                            start, end, "partial", historical_backfill=historical_backfill,
                            attempts=request_count, stats=stats, error=detail
                        )
                        totals["failed_chunks"] += 1
                    else:
                        # A not-yet-mature live tail is not judged for coverage;
                        # the next overlapping incremental fetch will audit it.
                        store.record_chunk(
                            start, end, "success", historical_backfill=historical_backfill,
                            attempts=request_count, stats=stats
                        )
                    for key in ("received", "inserted", "already_present", "duplicates_in_batch", "conflicts", "invalid",
                                "expected_points", "missing_points", "off_grid_points"):
                        totals[key] += stats.get(key, 0)
                    totals["retried_chunks"] += int(retries_used > 0)
                    totals["retries_total"] += retries_used
                    totals["observed_intervals"] = totals.get("observed_intervals", 0) + stats.get("observed_intervals", 0)
                    outcome = "partial_failure" if errors and stats.get("inserted", 0) else "failed" if errors else "incomplete_coverage" if stats.get("audit_mature") and stats.get("missing_points", 0) else "success"
                    print(
                        f"{graph['graph_id']}: {label} outcome={outcome} received={stats['received']} "
                        f"inserted={stats['inserted']} existing={stats['already_present']} "
                        f"batch_duplicates={stats['duplicates_in_batch']} "
                        f"conflicts={stats['conflicts']} invalid={stats['invalid']} "
                        f"cadence_median={stats.get('median_interval_seconds')}s "
                        f"requests={request_count} retries={retries_used} "
                        f"errors={len(errors)} "
                        f"error_detail={(detail[:240] if errors else 'none')}"
                    )
                except Exception as exc:
                    totals["failed_chunks"] += 1
                    totals["retried_chunks"] += int(retries > 0)
                    totals["retries_total"] += retries
                    detail = f"{type(exc).__name__}: {exc}"
                    try:
                        store.record_chunk(
                            start, end, "failed", historical_backfill=historical_backfill,
                            attempts=retries + 1, error=detail
                        )
                    except Exception as ledger_exc:
                        detail += f" | recovery-ledger error: {type(ledger_exc).__name__}: {ledger_exc}"
                    print(
                        f"ERROR {graph['graph_id']} chunk={label} range={start}..{end}: {detail}"
                    )
                finally:
                    del future
            completed.clear()
            while len(pending) < workers and submit_next(pool, range_iterator, pending):
                pass
    return totals


def _collect_graph_with_store(cfg, graph, store, request_semaphore=None):
    now_ms = int(time.time() * 1000)
    started = datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
    started_monotonic = time.monotonic()
    mode = "initial"
    start_ms = max(0, now_ms - int(cfg.get("initial_history_days", 100)) * 86400000)
    recorded_ok = False
    result = False
    try:
        last = store.latest_timestamp()
        metadata = json.loads(store.metadata_path.read_text(encoding="utf-8"))
        initial = metadata.get("initial_collection") or {}
        initial_status = str(initial.get("status") or "not_started").casefold()
        initial_complete = initial_status in {"success", "success_with_quality_warnings"}
        has_initial_bounds = (
            initial.get("requested_from_ms") is not None
            and initial.get("requested_to_ms") is not None
        )
        initial_in_progress = (
            initial_status in {"initial_backfill", "partial_history", "partial"}
            or (initial_status == "error" and has_initial_bounds)
        )
        has_chunk_history = store.has_chunk_history()
        if initial_in_progress or (has_chunk_history and not initial_complete and last is None):
            mode = "recovery"
        elif last is not None or initial_complete:
            mode = "incremental"
        else:
            mode = "initial"

        if last is None and mode == "initial":
            start_ms = max(0, now_ms - int(cfg.get("initial_history_days", 100)) * 86400000)
        elif last is None:
            # A fully successful but empty initial history must not cause the
            # Collector to re-request 100 days on every two-minute cycle.
            start_ms = max(0, now_ms - max(60, int(cfg.get("incremental_overlap_seconds", 900))) * 1000)
        else:
            # Small overlap catches delayed writes and boundary jitter without
            # downloading two days of already stored observations every cycle.
            overlap_seconds = max(60, int(
                graph.get("incremental_overlap_seconds", cfg.get("incremental_overlap_seconds", 900))
            ))
            start_ms = max(0, last - overlap_seconds * 1000)

        if mode == "initial":
            store.mark_initial_collection_started(
                start_ms, now_ms, chunk_days=int(cfg.get("chunk_days", 5))
            )
        current_ranges = _chunk_ranges(
            start_ms, now_ms, int(cfg.get("chunk_days", 5))
        )
        # Reconstruct any chunk ledger rows missing because the process was
        # interrupted while recording the original range list. Existing success
        # and failure rows are preserved; only absent ranges are inserted.
        initial = metadata.get("initial_collection") or {}
        initial_start = initial.get("requested_from_ms")
        initial_end = initial.get("requested_to_ms")
        initial_chunk_days = initial.get("chunk_days")
        if (
            mode == "recovery"
            and initial_in_progress
            and not initial.get("ledger_seeded")
            and initial_start is not None
            and initial_end is not None
            and initial_chunk_days is not None
            and int(initial_end) > int(initial_start)
        ):
            expected_initial_ranges = _chunk_ranges(
                int(initial_start), int(initial_end), int(initial_chunk_days)
            )
            repaired_rows = store.ensure_initial_backfill_chunks(expected_initial_ranges)
            if repaired_rows:
                print(
                    f"{graph['graph_id']}: reconstructed {repaired_rows} missing initial-backfill ledger range(s)"
                )
            has_chunk_history = store.has_chunk_history()
        recovery_limit = max(1, min(100, int(cfg.get("max_recovery_chunks_per_cycle", 2))))
        recovery_records = store.pending_chunk_records(limit=recovery_limit)
        recovery_ranges = [(start, end) for start, end, _historical in recovery_records]
        # Mark delayed incremental observations as historical rather than stale;
        # split a mixed catch-up/live range on the canonical two-minute grid.
        classified_current = _classify_lagged_ranges(
            current_ranges, now_ms=now_ms,
            max_source_lag_seconds=float(cfg.get("max_source_lag_seconds", 1800)),
        )
        current_ranges = [(a, b) for a, b, _is_historical in classified_current]
        ranges = list(dict.fromkeys(current_ranges + recovery_ranges))
        lag_boundary_ms = now_ms - int(float(cfg.get("max_source_lag_seconds", 1800)) * 1000)
        historical_ranges = {
            (start, end) for start, end, historical in recovery_records
            if historical or start < lag_boundary_ms
        }
        historical_ranges.update((a, b) for a, b, old in classified_current if old)
        if mode == "initial":
            historical_ranges.update(current_ranges)
        # Preflight local query/configuration and credentials only after the
        # initial-backfill bounds are durable. These failures are permanent until
        # an operator corrects configuration, so block the affected ranges rather
        # than rebuilding the same failed work every two-minute cycle.
        try:
            query_hash = hashlib.sha256((ROOT / graph["query_file"]).read_bytes()).hexdigest()
            client = _client(cfg)
        except Exception as exc:
            detail = f"Preflight {type(exc).__name__}: {exc}"
            for start, end in ranges:
                store.record_chunk(
                    start, end, "blocked",
                    historical_backfill=(start, end) in historical_ranges,
                    attempts=0, error=detail,
                )
            raise
        summary = _fetch(
            client, graph, ranges, cfg, store, query_hash,
            historical_ranges=historical_ranges,
            rolling_ranges=(set(current_ranges)-set(recovery_ranges)-historical_ranges
                            if mode!="initial" else set()),
            request_semaphore=request_semaphore,
        )
        cold_moved = store.move_expired(now_ms, refresh=False)
        from collector_v4.repair import run as repair_slots
        repair = repair_slots(store,cfg,graph,client,query_hash,request_semaphore,now_ms,_fetch_chunk)
        try:
            from collector_v4.observed_events import refresh
            event_start = repair['start'] if repair['full_scan'] else repair['end']-2*3600000
            repair["observed_changes"] = refresh(store,graph,event_start,due_slot(now_ms,int(cfg.get("expected_source_lag_seconds",300))))
        except Exception as exc:
            repair["event_index_error"] = f"{type(exc).__name__}: {exc}"[:180]
            print(graph["graph_id"],"event index delayed",repair["event_index_error"],flush=True)
        coverage = store.refresh_metadata()
        ledger_cleanup = store.prune_ledgers(int(cfg.get("ledger_retention_days", 30)))
        pending_after = store.pending_chunk_records(count_only=True)
        with store._connect(store.hot_path) as ledger:
            unresolved_after = int(ledger.execute(
                """SELECT COUNT(*) FROM collection_chunks
                   WHERE status NOT IN ('success','exhausted','delegated')"""
            ).fetchone()[0] or 0)

        quality = {
            "repair": repair,
            "chunks_total": len(ranges),
            "chunks_failed": summary["failed_chunks"],
            "chunks_retried": summary["retried_chunks"],
            "retries_total": summary["retries_total"],
            "recovery_chunks_attempted": len(recovery_ranges),
            "recovery_chunks_pending": pending_after,
            "unresolved_chunks": unresolved_after,
            "points_received": summary["received"],
            "points_inserted": summary["inserted"],
            "points_already_present": summary["already_present"],
            "duplicate_observations_in_batch": summary["duplicates_in_batch"],
            "conflicting_timestamps": summary["conflicts"],
            "invalid_points": summary["invalid"],
            "expected_grid_points": summary["expected_points"],
            "missing_grid_points": summary["missing_points"],
            "off_grid_points": summary["off_grid_points"],
            "source_interval_observations": summary.get("observed_intervals", 0),
            "coverage_ratio": coverage.get("coverage_ratio"),
            "coverage_percent": coverage.get("coverage_percent"),
            "inferred_cadence_seconds": coverage.get("inferred_cadence_seconds"),
            "coverage_basis": coverage.get("coverage_basis"),
            "ledger_cleanup": ledger_cleanup,
        }
        incomplete = (
            summary["failed_chunks"] > 0
            or pending_after > 0
            or unresolved_after > 0
            or repair["remaining"] > 0
        )
        quality_warnings = (
            ledger_cleanup.get("exhausted_gaps",0)>0 or
            summary["conflicts"] > 0
            or summary["invalid"] > 0
            or summary.get("missing_points", 0) > 0
            or summary.get("off_grid_points", 0) > 0
        )
        completed_status = "success_with_quality_warnings" if quality_warnings else "success"
        status = (
            ("partial_history" if incomplete else completed_status)
            if mode in {"initial", "recovery"}
            else ("partial" if incomplete else completed_status)
        )
        store.record_run(
            mode, start_ms, now_ms, summary["received"], summary["inserted"],
            status, started=started, quality=quality,
        )
        recorded_ok = True
        result = not incomplete
        try:
            latest_ms = store.latest_timestamp()
        except Exception:
            latest_ms = last
        coverage_text = (
            f"{quality['coverage_percent']:.2f}%"
            if quality["coverage_percent"] is not None else "n/a"
        )
        print(
            f"{graph['graph_id']}: mode={mode} chunks={len(ranges)} "
            f"received={summary['received']} inserted={summary['inserted']} "
            f"existing={summary['already_present']} "
            f"batch_duplicates={summary['duplicates_in_batch']} "
            f"retries={summary['retried_chunks']} retry_attempts={summary['retries_total']} "
            f"failed={summary['failed_chunks']} pending_recovery={pending_after} "
            f"conflicts={summary['conflicts']} invalid={summary['invalid']} "
            f"gap_slots={repair['remaining']} recovered={repair['recovered']} usable={repair['coverage_pct']}% "
            f"cold_moved={cold_moved} status={status} coverage={coverage_text} "
            f"cadence={quality['inferred_cadence_seconds']}s latest={latest_ms}"
        )
        _graph_event(
            graph, "collector_run",
            f"{mode} {status} received={summary['received']} inserted={summary['inserted']}",
            fields={
                "mode": mode, "status": status, "duration_ms": round((time.monotonic() - started_monotonic) * 1000, 2),
                "received": summary["received"], "inserted": summary["inserted"],
                "already_present": summary["already_present"], "conflicts": summary["conflicts"],
                "invalid": summary["invalid"], "failed_chunks": summary["failed_chunks"],
                "retried_chunks": summary["retried_chunks"], "pending_recovery": pending_after,
                "unresolved_chunks": unresolved_after, "repair_remaining": repair["remaining"],
                "repair_recovered": repair["recovered"], "coverage_percent": quality["coverage_percent"],
                "latest_timestamp_ms": latest_ms, "incomplete": bool(incomplete),
            },
            level="warning" if incomplete or quality_warnings else "info",
        )
        return result
    except Exception as exc:
        if store is not None and not recorded_ok:
            try:
                store.record_run(
                    mode, start_ms, now_ms, 0, 0, "error", str(exc), started=started
                )
            except Exception as record_exc:
                print(f"ERROR {graph['graph_id']}: unable to record failed run: {record_exc}")
        print(f"ERROR {graph['graph_id']}: {type(exc).__name__}: {exc}")
        _graph_event(graph, "collector_error", f"{type(exc).__name__}: {exc}",
                     level="error", fields={"error_type": type(exc).__name__, "mode": mode})
        return result if recorded_ok else False


_initialized = {}


def _prepare_store(store):
    # Avoid running migrations and rebuilding triggers every two minutes.
    def identity():
        return tuple((s.st_dev,s.st_ino) for s in (store.hot_path.stat(),store.cold_path.stat()))
    try:
        if store.metadata_path.is_file() and _initialized.get(store.root)==identity():
            return
    except FileNotFoundError:
        pass
    store.initialize()
    _initialized[store.root]=identity()


def _early_probe(cfg, graph, store, semaphore):
    """Fetch only the next missing live slot. Never run repair or backfill on an early poll."""
    from collector_v4.grid import STEP_MS, TOLERANCE_MS
    from collector_v4.baseline_source import latest_eligible_timestamp_ms
    now = int(time.time()*1000)
    latest = latest_eligible_timestamp_ms(graph, now_ms=now, before_ms=now+1)
    if latest is None:
        return True
    if graph.get("max_sample_gap_seconds"):
        # A later measurement may arrive in the same model interval.
        left, right = max(latest+1, now-graph["max_sample_gap_seconds"]*1000), now+1
        if left >= right:
            return True
    else:
        target = canonical_slot(latest)[0] + STEP_MS
        if target > due_slot(now, int(graph["early_probe_lag_seconds"])):
            return True
        left, right = target-TOLERANCE_MS+1, min(now, target+TOLERANCE_MS+1)
    points, _, _, errors = _fetch_chunk(_client(cfg), graph, left, right, 2000, 0,
                                        request_semaphore=semaphore)
    if errors:
        return False
    valid = [p for p in points if left <= int(p[0]) < right]
    if valid:
        query_hash = hashlib.sha256((ROOT / graph["query_file"]).read_bytes()).hexdigest()
        store.insert_points(valid, query_hash, max_source_lag_seconds=float(cfg.get("max_source_lag_seconds",1800)))
    return True


def collect_graph(cfg, graph, request_semaphore=None, early=False):
    store = GraphStore(graph, hot_days=int(cfg.get("hot_days", 100)), initialize=False)
    try:
        with store.single_instance_lock():
            if early:
                return _early_probe(cfg, graph, store, request_semaphore)
            _prepare_store(store)
            return _collect_graph_with_store(cfg, graph, store, request_semaphore=request_semaphore)
    except RuntimeError as exc:
        print(f"SKIP {graph['graph_id']}: {exc}")
        _graph_event(graph, "collector_busy", f"SKIP {exc}", level="warning")
        return False


def run_once(graph_ids=None, *, early_ids=()):
    cfg = load_registry()
    wanted = set(graph_ids or [])
    graphs = [graph for graph in cfg["graphs"] if not wanted or graph["graph_id"] in wanted]
    unknown = wanted - {graph["graph_id"] for graph in cfg["graphs"]}
    if unknown:
        raise ValueError("Unknown graph ids: " + ", ".join(sorted(unknown)))
    graph_workers = max(1, min(16, int(cfg.get("max_concurrent_graphs", 4)), len(graphs)))
    global_request_limit = max(1, min(64, int(cfg.get("max_concurrent_grafana_requests", 4))))
    request_semaphore = threading.BoundedSemaphore(global_request_limit)
    outcomes = []
    if not graphs:
        return True
    print(
        f"Formula V4 scheduler: {len(graphs)} graph(s), {graph_workers} graph worker(s), "
        f"{global_request_limit} global Grafana request slot(s)"
    )
    started = time.monotonic()
    outcome_by_graph = {}
    with ThreadPoolExecutor(max_workers=graph_workers, thread_name_prefix="v4-graph") as pool:
        futures = {pool.submit(collect_graph, cfg, graph, request_semaphore,
                               graph["graph_id"] in early_ids): graph for graph in graphs}
        for future in as_completed(futures):
            graph = futures[future]
            display_name = graph.get("graph_name") or graph_name_for(graph)
            try:
                result = bool(future.result())
                outcomes.append(result)
                outcome_by_graph[display_name] = result
            except Exception as exc:
                outcomes.append(False)
                outcome_by_graph[display_name] = False
                print(f"ERROR {graph['graph_id']}: scheduler worker failed: {type(exc).__name__}: {exc}")
                _graph_event(graph, "collector_error", f"scheduler worker failed: {type(exc).__name__}: {exc}",
                             level="error")
    for graph in graphs:
        display_name = graph.get("graph_name") or graph_name_for(graph)
        outcome = outcome_by_graph.get(display_name)
        _graph_event(
            graph, "collector_cycle", f"cycle outcome={outcome}",
            level="info" if outcome else "warning",
            fields={"ok": bool(outcome),
                    "cycle_duration_ms": round((time.monotonic() - started) * 1000, 2),
                    "graph_count": len(graphs), "early": graph["graph_id"] in early_ids},
        )
    return all(outcomes)


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Formula V4 isolated graph collector")
    parser.add_argument("--graph", action="append", help="Graph ID; repeat to select multiple")
    parser.add_argument("--check", action="store_true", help="Validate V4 registry and Grafana query templates without network access")
    parser.add_argument("--loop", action="store_true", help="Run repeatedly at configured cadence")
    parser.add_argument(
        "--retry-exhausted",
        action="store_true",
        help="Manually re-queue blocked chunks and failures that reached the automatic 12-request ceiling, then exit",
    )
    args = parser.parse_args()
    cfg = load_registry()
    if args.check:
        validated = validate_registry(cfg)
        for row in validated:
            print(
                f"VALID {row['graph_id']}: series={row['series_id']} "
                f"itemid={row['itemid']} query={row['query_file']}"
            )
        print(f"Formula V4 registry check: {len(validated)} graph(s) validated; no Grafana request sent.")
        return 0
    if args.retry_exhausted:
        selected = set(args.graph or [])
        graphs = [row for row in cfg["graphs"] if not selected or row["graph_id"] in selected]
        unknown = selected - {row["graph_id"] for row in cfg["graphs"]}
        if unknown:
            parser.error("Unknown graph ids: " + ", ".join(sorted(unknown)))
        total = 0
        for graph in graphs:
            store = GraphStore(graph, hot_days=int(cfg.get("hot_days", 100)), initialize=False)
            try:
                with store.single_instance_lock():
                    store.initialize()
                    retried = store.retry_exhausted_chunks()
                    total += retried
                    print(f"{graph['graph_id']}: manually re-queued {retried} blocked/exhausted chunk(s)")
            except RuntimeError as exc:
                print(f"SKIP {graph['graph_id']}: {exc}")
        print(f"Formula V4 recovery: {total} blocked/exhausted chunk(s) re-queued; normal collector loop can resume.")
        return 0
    if not args.loop:
        return 0 if run_once(args.graph) else 1
    interval = max(1, int(cfg.get("collection_interval_seconds", 120)))
    minimum_pause = max(1.0, float(cfg.get("minimum_cycle_pause_seconds", 5)))
    offsets = cfg.get("collection_offsets_seconds") if interval == 120 else None
    lag = int(cfg.get("expected_source_lag_seconds", LAG_SECONDS))
    retry = 0
    while True:
        cycle_started = time.monotonic()
        try:
            selected = args.graph
            early_ids = set()
            if offsets and retry:
                # Recheck only lagging feeds. If a read fails, keep the normal poll.
                from collector_v4.baseline_source import latest_eligible_timestamp_ms
                now = int(time.time() * 1000)
                needed = []
                for graph in cfg["graphs"]:
                    if selected and graph["graph_id"] not in selected:
                        continue
                    try:
                        latest = latest_eligible_timestamp_ms(graph, now_ms=now, before_ms=now+1)
                    except (OSError, RuntimeError):
                        latest = None
                    due = due_slot(now, int(graph.get("expected_source_lag_seconds", lag)))
                    if latest and graph.get("max_sample_gap_seconds") and graph.get("early_probe_lag_seconds") is not None:
                        needed.append(graph["graph_id"])
                        early_ids.add(graph["graph_id"])
                    elif not latest or canonical_slot(latest)[0] < due:
                        needed.append(graph["graph_id"])
                    elif (graph.get("early_probe_lag_seconds") is not None
                          and canonical_slot(latest)[0] < due_slot(now, int(graph["early_probe_lag_seconds"]))):
                        needed.append(graph["graph_id"])
                        early_ids.add(graph["graph_id"])
                selected = needed
            if not retry or selected:
                run_once(selected, early_ids=early_ids)
        except Exception as exc:
            # Keep the service loop alive after a transient cycle-level failure.
            print(f"ERROR Formula V4 collector cycle: {type(exc).__name__}: {exc}")
            try:
                log_event("collector_loop_error", level="error", source="collector_v4_loop",
                          message=f"{type(exc).__name__}: {exc}")
            except Exception:
                pass
        elapsed = time.monotonic() - cycle_started
        # The interval is measured from cycle start, but an overrun must never
        # turn into a zero-sleep, immediate restart loop.
        if offsets:
            now = int(time.time() * 1000)
            scheduled, retry = next_poll(now, lag, offsets, int(minimum_pause * 1000))
            time.sleep((scheduled - now) / 1000.0)
        else:
            time.sleep(max(minimum_pause, interval - elapsed))


if __name__ == "__main__":
    raise SystemExit(main())
