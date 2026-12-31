"""Restart-safe, causal Formula v3 live Shadow evaluator.

The evaluator is intentionally isolated from Core's active Baseline and from
Collector writes. It reads a causal history window from the read-only Collector
V4 Hot/Cold SQLite snapshot, recomputes Formula v3, and persists only a small
derived tail in its own SQLite cache. A cache miss or process restart is safe:
Collector V4 remains the source of truth and the tail is rebuilt from it.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from sqlite_support import connect_sqlite
from ai_engine.weekly import REVISION,weekly_values
from typing import Any

from collector_v4.baseline_source import load_v4_registry, read_graph_points, read_graph_revision_token

import numpy as np
import pandas as pd

from src.baseline_v3_model import build_formula_v3_walk_forward
from src.session_spike import compute_short_term_impulse_signal

_GRID_MS = 120_000
_GRID_PHASE_MS = 60_000
_DAY_MS = 86_400_000
_WEEK_MS = 7 * _DAY_MS
_HISTORY_MS = 84 * _DAY_MS
_CACHE_TAIL_ROWS = 6_000
_CACHE_MODEL_REVISION = 20
_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_LOCK = threading.RLock()
_ARTIFACT_CACHE: dict[str, tuple[int, int, str, list[dict[str, Any]]]] = {}


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def _finite(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _slot(timestamp_ms: int) -> int:
    offset = (int(timestamp_ms) - _GRID_PHASE_MS) % _GRID_MS
    signed = offset if offset <= _GRID_MS // 2 else offset - _GRID_MS
    return int(timestamp_ms) - signed


def _shadow_readiness_status(ready_points: int, matched_points: int, requested_points: int) -> str:
    """Distinguish a fully READY window from partial READY coverage."""
    if requested_points <= 0 or matched_points <= 0:
        return "shadow_no_overlap"
    if ready_points <= 0:
        return "shadow_warmup"
    if ready_points >= requested_points and matched_points >= requested_points:
        return "shadow_ready"
    return "shadow_partial_ready"


def _safe_point(row: Any) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key in (
        "timestamp_ms", "expected", "lower_50", "upper_50", "lower_80",
        "upper_80", "z", "abs_z", "base", "level", "sigma", "residual",
        "clean_residual", "expected_log1p", "value_log1p", "m50", "m80",
        "outer_band_multiplier", "reference_count", "reference_week_count", "level_sample_count",
        "calibration_sample_count", "benchmark_last_week", "spike_score",
        "spike_step_log1p", "spike_reference_step_log1p", "spike_deviation_log1p",
        "spike_scale_log1p", "spike_detected", "spike_direction", "status",
    ):
        value = row.get(key)
        if key in {"status", "spike_direction"}:
            result[key] = str(value or "")
        elif key == "spike_detected":
            result[key] = bool(value) if value is not None else False
        elif value is None or not math.isfinite(float(value)):
            result[key] = None
        elif key in {"timestamp_ms", "reference_count", "reference_week_count", "level_sample_count", "calibration_sample_count"}:
            result[key] = int(value)
        else:
            result[key] = float(value)
    return result

def _cache_connection(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = connect_sqlite(path, timeout=15.0, close_on_exit=True)
    if str(conn.execute("PRAGMA journal_mode").fetchone()[0]).lower() != "wal":
        conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS formula_v3_live_cache (
            series_id TEXT PRIMARY KEY,
            fingerprint TEXT NOT NULL,
            points_json TEXT NOT NULL,
            updated_at_utc TEXT NOT NULL,
            diagnostics_json TEXT NOT NULL DEFAULT '{}'
        )
    """)
    # Restart-safe migration for cache databases created by earlier V3 builds.
    columns = {str(row[1]) for row in conn.execute("PRAGMA table_info(formula_v3_live_cache)")}
    if "diagnostics_json" not in columns:
        conn.execute("ALTER TABLE formula_v3_live_cache ADD COLUMN diagnostics_json TEXT NOT NULL DEFAULT '{}'")
    return conn

def _historical_artifact_rows(
    project_root: Path,
    series_id: str,
    before_ms: int,
) -> tuple[list[dict[str, Any]], str, str | None]:
    """Load validated raw observations from the newest completed Formula v3 artifact.

    The artifact's value_raw column is the historical context; its Expected
    values are never shifted or reused as predictions for current timestamps.
    """
    # Baseline Studio run manifests live under data/reports/baseline_builder,
    # but the immutable per-Series CSV artifacts are written beside them under
    # data/reports/<baseline_folder>/. Keep the catalogue root and the allowed
    # artifact root separate; treating the catalogue folder as the artifact
    # root rejects every real Studio CSV produced by BaselineWorker.
    reports_root = (project_root / "data" / "reports").resolve()
    run_catalog_root = (reports_root / "baseline_builder").resolve()
    if not run_catalog_root.is_dir():
        return [], "no_saved_artifact_catalog", None
    candidates: list[Path] = []
    try:
        for day_dir in run_catalog_root.iterdir():
            if not day_dir.is_dir() or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", day_dir.name):
                continue
            for run_dir in day_dir.iterdir():
                if run_dir.is_dir() and re.fullmatch(r"[A-Za-z0-9_-]{1,64}", run_dir.name):
                    candidates.append(run_dir)
    except OSError:
        return [], "artifact_catalog_unavailable", None
    candidates.sort(key=lambda item: (item.parent.name, item.name), reverse=True)

    for run_dir in candidates:
        try:
            manifest = _read_json(run_dir / "manifest.json")
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        if str(manifest.get("status") or "").upper() not in {"COMPLETED", "COMPLETED_WITH_ERRORS", "STOPPED"}:
            continue
        for panel in manifest.get("panels") or []:
            if (
                not isinstance(panel, dict)
                or str(panel.get("status") or "").upper() != "COMPLETED"
                or str(panel.get("series_id") or "").strip() != series_id
            ):
                continue
            artifact_value = str(panel.get("baseline_file") or "").strip()
            if not artifact_value:
                continue
            # BaselineWorker persists relative paths using the host OS
            # separator (backslashes on the Windows server). Normalise them so
            # the same reports can be inspected/tested cross-platform.
            artifact = Path(artifact_value.replace("\\", "/")).expanduser()
            if not artifact.is_absolute():
                artifact = project_root / artifact
            try:
                artifact = artifact.resolve()
                # Allow Series artifacts anywhere under data/reports, while
                # continuing to reject paths outside the immutable reports tree.
                artifact.relative_to(reports_root)
                stat = artifact.stat()
                if not artifact.is_file() or stat.st_size <= 0:
                    continue
            except (OSError, ValueError):
                continue
            expected_hash = str(panel.get("baseline_artifact_sha256") or "").strip().casefold()
            cache_key = str(artifact)
            cached = _ARTIFACT_CACHE.get(cache_key)
            if cached and cached[0] == stat.st_mtime_ns and cached[1] == stat.st_size:
                artifact_hash, cached_rows = cached[2], cached[3]
            else:
                digest = hashlib.sha256()
                with artifact.open("rb") as binary:
                    for chunk in iter(lambda: binary.read(1024 * 1024), b""):
                        digest.update(chunk)
                artifact_hash = digest.hexdigest()
                if expected_hash and artifact_hash.casefold() != expected_hash:
                    continue
                rows: list[dict[str, Any]] = []
                with artifact.open("r", encoding="utf-8-sig", newline="") as handle:
                    reader = csv.DictReader(handle)
                    if not reader.fieldnames or not {"timestamp_ms", "value_raw"}.issubset(set(reader.fieldnames)):
                        continue
                    for row in reader:
                        try:
                            timestamp = int(float(row.get("timestamp_ms") or ""))
                            value = float(row.get("value_raw") or "")
                        except (TypeError, ValueError, OverflowError):
                            continue
                        if timestamp <= 0 or not math.isfinite(value) or value <= -1:
                            continue
                        # Keep the complete immutable artifact in the cache. Apply
                        # the requested-time cutoff after loading so a later live
                        # refresh can still use the full saved history and anchor.
                        rows.append({
                            "source_ts": timestamp,
                            "raw_value": value,
                            "grid_status": "unknown",
                            "artifact_status": str(row.get("status") or "").strip().upper(),
                            "level": _finite(row.get("level")),
                            "m50": _finite(row.get("m50")),
                            "m80": _finite(row.get("m80")),
                            "level_sample_count": _finite(row.get("level_sample_count")),
                            "calibration_sample_count": _finite(row.get("calibration_sample_count")),
                        })
                cached_rows = rows
                while len(_ARTIFACT_CACHE) >= 4:
                    _ARTIFACT_CACHE.pop(next(iter(_ARTIFACT_CACHE)))
                _ARTIFACT_CACHE[cache_key] = (stat.st_mtime_ns, stat.st_size, artifact_hash, cached_rows)
            if expected_hash and artifact_hash.casefold() != expected_hash:
                continue
            eligible = [row for row in cached_rows if int(row["source_ts"]) < before_ms]
            if eligible:
                return eligible, f"saved_formula_v3_artifact:{artifact_hash}", str(artifact.relative_to(project_root))
            return [], f"saved_formula_v3_artifact_empty:{artifact_hash}", str(artifact.relative_to(project_root))
    return [], "no_matching_saved_artifact", None


def _normalise_observations(rows: list[dict[str, Any]]) -> pd.DataFrame:
    # Formula v3 needs one observation per canonical 2-minute slot. Match the
    # historical preparation contract: after excluding interpolated/conflict
    # rows, retain the latest valid source observation mapped to each slot.
    # The raw Collector V4 rows remain untouched; this is a derived model input only.
    latest_by_slot: dict[int, tuple[int, int, float]] = {}
    for row in rows:
        status = str(row.get("grid_status") or "unknown").strip().casefold()
        # historical_backfill is valid source history, not a bad-quality label.
        # Exclude only explicit unusable quality states; delayed odd-minute
        # timestamps remain eligible and are mapped to their nearest 120s slot.
        if status in {"interpolated", "conflict", "stale", "future_timestamp", "invalid"}:
            continue
        try:
            timestamp = int(row["source_ts"])
        except (TypeError, ValueError, OverflowError):
            continue
        if timestamp <= 0 or timestamp > int(time.time() * 1000) + 120_000:
            continue
        value = _finite(row.get("raw_value"))
        if value is None or value <= -1:
            continue
        slot = int(row.get("baseline_slot_timestamp_ms") or _slot(timestamp))
        if slot % _GRID_MS != _GRID_PHASE_MS:
            continue
        previous = latest_by_slot.get(slot)
        # V4 source rows are ordered by source timestamp; later rows win within a canonical slot, so the
        # later iteration also wins when timestamps are identical.
        if previous is None or timestamp >= previous[0]:
            latest_by_slot[slot] = (timestamp, 0, value)

    observations = sorted(
        (slot, selected[2]) for slot, selected in latest_by_slot.items()
    )
    return pd.DataFrame(
        {
            "series_id": [""] * len(observations),
            "baseline_slot_timestamp_ms": [item[0] for item in observations],
            "value": [item[1] for item in observations],
        }
    )


def _latest_ready_artifact_anchor(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Get the latest fully calibrated V3 parameter snapshot from the saved artifact."""
    latest: dict[str, Any] | None = None
    for row in rows:
        if str(row.get("artifact_status") or "").upper() != "READY":
            continue
        try:
            timestamp = int(row.get("source_ts") or 0)
        except (TypeError, ValueError, OverflowError):
            continue
        level = _finite(row.get("level"))
        m50 = _finite(row.get("m50"))
        m80 = _finite(row.get("m80"))
        outer_band_multiplier = _finite(row.get("outer_band_multiplier"))
        if outer_band_multiplier is None:
            outer_band_multiplier = 1.0
        if timestamp <= 0 or level is None or m50 is None or m80 is None:
            continue
        if m50 < 0 or m80 < m50:
            continue
        if latest is None or timestamp > int(latest["timestamp_ms"]):
            latest = {
                "timestamp_ms": timestamp,
                "level": level,
                "m50": m50,
                "m80": m80,
                "outer_band_multiplier": outer_band_multiplier,
                "level_sample_count": _finite(row.get("level_sample_count")),
                "calibration_sample_count": _finite(row.get("calibration_sample_count")),
            }
    return latest


def _build_frozen_reference_points(
    timestamps: list[int],
    artifact_rows: list[dict[str, Any]],
    live_rows: list[dict[str, Any]],
    formula_cfg: dict[str, Any],
    anchor: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Project the saved V3 seasonal reference onto current live timestamps.

    Weekly Base/Sigma are recalculated from the saved artifact's raw observations.
    Level and the calibrated m50/m80 quantiles are frozen at the latest READY
    artifact row. This is a deliberately test-only overlay for immediate visual
    validation; it is not the rolling live V3 model and must never be treated as
    operational READY or published to Core.
    """
    anchor = anchor or _latest_ready_artifact_anchor(artifact_rows)
    if anchor is None:
        return [], {
            "mode": "frozen_historical_v3_test_only",
            "status": "unavailable",
            "reason": "No saved READY V3 anchor was loaded for this V4-only live evaluation, so the optional frozen-reference test cannot be constructed. Formula V3 Live is recomputed independently from Collector V4.",
            "not_operational_ready": True,
        }

    historical = _normalise_observations(artifact_rows)
    if historical.empty:
        return [], {
            "mode": "frozen_historical_v3_test_only",
            "status": "unavailable",
            "reason": "The saved Formula v3 artifact has no usable raw observations for weekly references.",
            "anchor_timestamp_ms": anchor["timestamp_ms"],
            "not_operational_ready": True,
        }

    history_by_slot: dict[int, float] = {}
    for raw_timestamp, raw_value in zip(
        pd.to_numeric(historical["baseline_slot_timestamp_ms"], errors="coerce"),
        pd.to_numeric(historical["value"], errors="coerce"),
    ):
        if pd.notna(raw_timestamp) and pd.notna(raw_value):
            timestamp = int(raw_timestamp)
            value = float(raw_value)
            if math.isfinite(value) and value > -1:
                history_by_slot[timestamp] = value

    live_by_timestamp: dict[int, float] = {}
    for row in live_rows:
        grid_status = str(row.get("grid_status") or "unknown").strip().casefold()
        if grid_status in {"interpolated", "conflict"}:
            continue
        try:
            timestamp = int(row.get("source_ts") or 0)
        except (TypeError, ValueError, OverflowError):
            continue
        value = _finite(row.get("raw_value"))
        if timestamp > 0 and value is not None and value > -1:
            live_by_timestamp[timestamp] = value

    sigma_floor = _finite(formula_cfg.get("sigma_floor"))
    sigma_floor = sigma_floor if sigma_floor is not None and sigma_floor > 0 else 0.07
    anchor_level = float(anchor["level"])
    m50 = float(anchor["m50"])
    m80 = float(anchor["m80"])
    outer_band_multiplier = float(anchor.get("outer_band_multiplier") or 1.0)
    points: list[dict[str, Any]] = []
    reference_counts: list[int] = []

    for timestamp in sorted(set(int(value) for value in timestamps if int(value) > 0)):
        slot = _slot(timestamp)
        references = [math.log1p(value) for value in weekly_values(history_by_slot,slot)
                      if value is not None]

        reference_count = len(references)
        reference_counts.append(reference_count)
        actual = live_by_timestamp.get(timestamp)
        base = sigma = expected_log1p = expected = None
        lower_50 = upper_50 = lower_80 = upper_80 = z = residual = None
        status = "FROZEN_REFERENCE_INSUFFICIENT"

        if len(references)>=4:
            base_value = float(np.median(np.asarray(references, dtype=np.float64)))
            mad = float(np.median(np.abs(np.asarray(references, dtype=np.float64) - base_value)))
            sigma_value = max(1.4826 * mad, sigma_floor)
            expected_log_value = base_value + anchor_level

            def _raw_scale(value: float) -> float | None:
                try:
                    converted = math.expm1(value)
                except (OverflowError, ValueError):
                    return None
                return converted if math.isfinite(converted) else None

            expected_value = _raw_scale(expected_log_value)
            lower_50_value = _raw_scale(expected_log_value - m50 * sigma_value)
            upper_50_value = _raw_scale(expected_log_value + m50 * sigma_value)
            lower_80_value = _raw_scale(expected_log_value - m80 * sigma_value)
            upper_80_value = _raw_scale(expected_log_value + m80 * sigma_value)
            if all(value is not None for value in (
                expected_value, lower_50_value, upper_50_value, lower_80_value, upper_80_value
            )):
                base = base_value
                sigma = sigma_value
                expected_log1p = expected_log_value
                expected = expected_value
                lower_50, upper_50 = lower_50_value, upper_50_value
                lower_80, upper_80 = lower_80_value, upper_80_value
                if actual is not None:
                    actual_log1p = math.log1p(actual)
                    z = (actual_log1p - expected_log_value) / sigma_value
                    residual = actual_log1p - base_value
                    status = "FROZEN_TEST"
                else:
                    # Do not advertise a reference-only curve as a live test.
                    # The exact live observation must be present in the same Bus
                    # timestamp sent by the Dashboard.
                    status = "FROZEN_LIVE_VALUE_MISSING"

        points.append({
            "timestamp_ms": timestamp,
            "baseline_slot_timestamp_ms": slot,
            "actual": actual,
            "expected": expected,
            "expected_log1p": expected_log1p,
            "lower_50": lower_50,
            "upper_50": upper_50,
            "lower_80": lower_80,
            "upper_80": upper_80,
            "z": z,
            "base": base,
            "level": anchor_level,
            "sigma": sigma,
            "residual": residual,
            "reference_count": reference_count,
            "level_sample_count": anchor.get("level_sample_count"),
            "calibration_sample_count": anchor.get("calibration_sample_count"),
            "m50": m50,
            "m80": m80,
            "outer_band_multiplier": outer_band_multiplier,
            "anchor_timestamp_ms": int(anchor["timestamp_ms"]),
            "benchmark_last_week": history_by_slot.get(slot - _WEEK_MS),
            "status": status,
        })

    valid_points = [point for point in points if point["status"] == "FROZEN_TEST"]
    reference_points = [point for point in points if point["status"] in {"FROZEN_TEST", "FROZEN_LIVE_VALUE_MISSING"}]
    meta = {
        "mode": "frozen_historical_v3_test_only",
        "status": "available" if valid_points else (
            "live_value_missing" if reference_points else "insufficient_reference"
        ),
        "reason": None if valid_points else (
            "Saved V3 references were found, but no exact matching usable live Bus observations were available."
            if reference_points else "No requested live timestamp has a usable saved weekly reference."
        ),
        "not_operational_ready": True,
        "live_matched_points": len(valid_points),
        "reference_only_points": len(reference_points) - len(valid_points),
        "anchor_timestamp_ms": int(anchor["timestamp_ms"]),
        "anchor_level_log1p": anchor_level,
        "anchor_m50": m50,
        "anchor_m80": m80,
        "anchor_outer_band_multiplier": outer_band_multiplier,
        "anchor_level_sample_count": anchor.get("level_sample_count"),
        "anchor_calibration_sample_count": anchor.get("calibration_sample_count"),
        "reference_max_samples": 6,
        "available_points": len(valid_points),
        "requested_points": len(points),
        "reference_count_min": min(reference_counts) if reference_counts else 0,
        "reference_count_max": max(reference_counts) if reference_counts else 0,
        "reference_count_median": float(np.median(reference_counts)) if reference_counts else 0.0,
    }
    return points, meta


def _read_cached(
    cache_path: Path,
    series_id: str,
    fingerprint: str,
    requested: list[int],
) -> tuple[list[dict[str, Any]], dict[str, Any]] | None:
    if not cache_path.is_file():
        return None
    # Opening through _cache_connection also migrates older cache schemas.
    with _cache_connection(cache_path) as conn:
        row = conn.execute(
            "SELECT fingerprint, points_json, diagnostics_json FROM formula_v3_live_cache WHERE series_id = ?",
            (series_id,),
        ).fetchone()
    if not row or row[0] != fingerprint:
        return None
    try:
        cached = json.loads(row[1])
        diagnostics = json.loads(row[2] or "{}")
    except (TypeError, json.JSONDecodeError):
        return None
    if not isinstance(cached, list) or not isinstance(diagnostics, dict):
        return None
    by_timestamp = {int(point["timestamp_ms"]): point for point in cached}
    slots = [_slot(timestamp) for timestamp in requested]
    if not all(slot in by_timestamp for slot in slots):
        return None
    result: list[dict[str, Any]] = []
    for timestamp, slot in zip(requested, slots):
        point = dict(by_timestamp[slot])
        point["baseline_slot_timestamp_ms"] = slot
        point["timestamp_ms"] = timestamp
        result.append(point)
    return result, diagnostics

def _write_cached(
    cache_path: Path,
    series_id: str,
    fingerprint: str,
    points: list[dict[str, Any]],
    diagnostics: dict[str, Any] | None = None,
) -> None:
    payload = json.dumps(points[-_CACHE_TAIL_ROWS:], ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    diagnostics_payload = json.dumps(diagnostics or {}, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    with _cache_connection(cache_path) as conn:
        conn.execute(
            """
            INSERT INTO formula_v3_live_cache(
                series_id, fingerprint, points_json, updated_at_utc, diagnostics_json
            ) VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(series_id) DO UPDATE SET
                fingerprint=excluded.fingerprint,
                points_json=excluded.points_json,
                updated_at_utc=excluded.updated_at_utc,
                diagnostics_json=excluded.diagnostics_json
            """
            ,
            (series_id, fingerprint, payload, now, diagnostics_payload),
        )

def build_live_formula_v3_shadow(
    requested: dict[str, list[int]],
    project_root: Path,
) -> dict[str, dict[str, Any]]:
    """Calculate live Formula v3 points for every requested Series.

    Live reads an 84-day causal context: 56 days of seasonal-reference reach,
    the 26-hour adaptive-Level lookback, and the strictly prior 14-day
    calibration window. The Baseline Studio request may separately span 90
    days; the two history horizons are reported independently. No
    interpolation, zero-fill, or future observations are introduced. The
    derived cache remains separate from Collector V4 and survives restarts.
    """
    baseline_cfg = _read_json(project_root / "config" / "baseline.json")
    registry = load_v4_registry(project_root)
    defaults = ((baseline_cfg.get("algorithm") or {}).get("formula_v3") or {})
    if not isinstance(defaults, dict) or defaults.get("enabled") is not True:
        return {
            sid: {"status": "live_disabled", "reason": "Formula v3 is disabled in baseline.json.", "points": []}
            for sid in requested
        }
    cache_path = project_root / "data" / "baseline" / "formula_v3_live_cache.sqlite"
    results: dict[str, dict[str, Any]] = {}
    with _LOCK:
        for series_id, raw_timestamps in requested.items():
            item = registry.get(series_id)
            if not item:
                results[series_id] = {"status": "series_unregistered", "reason": "Series is absent from Collector Registry.", "points": []}
                continue
            if item.get("enabled") is False:
                results[series_id] = {"status": "series_disabled", "reason": "Series is disabled in Collector V4 Registry.", "points": []}
                continue
            from collector_v4.grid import model_slot
            formula_cfg = dict(defaults)
            gap = item.get("max_sample_gap_seconds")
            if gap:
                # Require the configured fraction of the minimum expected native
                # observations. Weekly references still require distinct real weeks.
                formula_cfg["minimum_calibration_coverage_ratio"] = (
                    float(defaults.get("minimum_calibration_coverage_ratio", .95)) * _GRID_MS/(1000*gap))
            timestamps = sorted({model_slot(int(value), item) if gap else int(value)
                                 for value in raw_timestamps if int(value) > 0})
            if not timestamps:
                results[series_id] = {"status": "no_requested_timestamps", "reason": None, "points": []}
                continue
            # Include only the canonical slot containing the latest requested
            # source point, not the next slot; no future slot can leak in.
            upper_ms = max(timestamps) if gap else max(_slot(timestamp) for timestamp in timestamps) + _GRID_MS // 2
            # Six weekly recurrences + 26h Level lookback + 14d calibration
            # require about 71.1 days. Read a full 84-day causal context from
            # Collector V4 SQLite is the only supported raw-data source.
            lower_ms = min(timestamps) - _HISTORY_MS
            frozen_points: list[dict[str, Any]] = []
            frozen_meta: dict[str, Any] = {
                "mode": "frozen_historical_v3_test_only",
                "status": "unavailable",
                "reason": "Frozen reference calculation did not complete.",
                "not_operational_ready": True,
            }
            try:
                config_signature = hashlib.sha256(
                    json.dumps([formula_cfg,REVISION], sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
                ).hexdigest()
                revision_token = read_graph_revision_token(item, project_root=project_root)
                revision_fingerprint = None
                if revision_token is not None:
                    # A valid raw revision token identifies the complete Hot/Cold
                    # snapshot for this graph. Request bounds are not part of cache
                    # identity: dashboard windows slide, while the derived tail remains
                    # valid for any requested slots it actually contains. _read_cached
                    # still rejects requests outside that retained tail.
                    revision_fingerprint = (
                        f"collector_v4_revision:{revision_token}:"
                        f"model-v3-r{_CACHE_MODEL_REVISION}:{config_signature}"
                    )
                    # Most dashboard refreshes happen between Collector cycles.
                    # If neither raw store changed, serve the derived tail without
                    # scanning 84 days of SQLite rows or rebuilding its digest.
                    cached_result = _read_cached(
                        cache_path, series_id, revision_fingerprint, timestamps
                    )
                    if cached_result is not None:
                        cached, cached_diagnostics = cached_result
                        cached_diagnostics = dict(cached_diagnostics)
                        cached_diagnostics.update({
                            "cache_hit": True,
                            "cache_preflight_hit": True,
                            "cache_source": "collector_v4_raw_revision",
                            "history_context_start_ms": lower_ms,
                            "history_context_end_ms": upper_ms,
                        })
                        source_audit = cached_diagnostics.get("collector_v4_source_audit") or {}
                        ready_count = sum(
                            1 for point in cached
                            if str(point.get("status") or "").upper() == "READY"
                        )
                        requested_count = len(timestamps)
                        matched_count = len(cached)
                        readiness_status = _shadow_readiness_status(
                            ready_count, matched_count, requested_count
                        )
                        frozen_meta = {
                            "mode": "frozen_historical_v3_test_only",
                            "status": "unavailable",
                            "reason": "Frozen historical reference is not part of the live revision cache.",
                            "not_operational_ready": True,
                        }
                        results[series_id] = {
                            "status": readiness_status,
                            "reason": (
                                None if readiness_status == "shadow_ready"
                                else f"Live Formula v3 is partially READY: {ready_count:,}/{requested_count:,} requested points are READY."
                                if readiness_status == "shadow_partial_ready"
                                else "Live Formula v3 has no READY samples in the requested timestamps."
                            ),
                            "source": "collector_v4_revision_cache",
                            "historical_context_source": f"collector_v4_revision:{revision_token}",
                            "historical_context_artifact": None,
                            "historical_context_rows": int(cached_diagnostics.get("historical_context_rows") or 0),
                            "collector_v4_source_audit": source_audit,
                            "collector_v4_rows": int(cached_diagnostics.get("collector_v4_rows") or 0),
                            "frozen_reference_points": [],
                            "frozen_reference_meta": frozen_meta,
                            "formula_v3": {
                                "algorithm": "causal_weekly_mad_adaptive_level_quantile_v3",
                                "algorithm_version": 3,
                                "diagnostics": {
                                    **cached_diagnostics,
                                    "ready_points": ready_count,
                                    "matched_points": matched_count,
                                    "requested_points": requested_count,
                                    "matched_coverage_ratio": round(matched_count / requested_count, 6) if requested_count else 0.0,
                                    "ready_coverage_ratio": round(ready_count / requested_count, 6) if requested_count else 0.0,
                                    "ready_coverage_of_matched_ratio": round(ready_count / matched_count, 6) if matched_count else 0.0,
                                },
                            },
                            "matched_rows": requested_count,
                            "points": cached,
                        }
                        continue
                source_rows, source_audit = read_graph_points(
                    item, project_root=project_root, lower_ms=lower_ms, upper_ms=upper_ms
                )
                v4_rows = [
                    {
                        "row_id": index,
                        "source_ts": row["timestamp_ms"],
                        "baseline_slot_timestamp_ms": row["baseline_slot_timestamp_ms"],
                        "raw_value": row["value"],
                        "grid_status": row.get("source_quality") or "unknown",
                    }
                    for index, row in enumerate(source_rows)
                ]
                source_fingerprint = (
                    f"collector_v4:{source_audit['data_version_id']}:"
                    f"{source_audit['rows_sha256']}"
                )
                # All historical context comes from the same authoritative
                # Hot/Cold SQLite source. Frozen reference artifacts are not mixed into live predictions.
                artifact_rows: list[dict[str, Any]] = []
                artifact_fingerprint = source_fingerprint
                artifact_path = None
                frozen_anchor = None
                frozen_points, frozen_meta = _build_frozen_reference_points(
                    timestamps, artifact_rows, v4_rows, formula_cfg, frozen_anchor
                )
                frozen_meta.update({
                    "historical_context_rows": len(v4_rows),
                    "collector_v4_rows": len(v4_rows),
                    "historical_context_source": artifact_fingerprint,
                    "historical_context_artifact": artifact_path,
                })
                # Formula V3 uses only the authoritative Collector V4 Hot/Cold observations.
                rows = v4_rows
                fingerprint = f"{source_fingerprint}:source:collector_v4_sqlite"
                fingerprint = revision_fingerprint or (
                    f"{fingerprint}:model-v3-r{_CACHE_MODEL_REVISION}:{config_signature}"
                )
                cached_result = _read_cached(cache_path, series_id, fingerprint, timestamps)
                if cached_result is not None:
                    cached, cached_diagnostics = cached_result
                    calibration_days = float(formula_cfg.get("calibration_days", 14))
                    calibration_coverage = float(formula_cfg.get("minimum_calibration_coverage_ratio", 0.95))
                    expected_calibration_samples = int(round(calibration_days * 86_400_000 / _GRID_MS))
                    minimum_calibration_samples = int(math.ceil(expected_calibration_samples * calibration_coverage))
                    cached_diagnostics = dict(cached_diagnostics)
                    cached_diagnostics.update({
                        "cache_hit": True,
                        "cache_model_revision": _CACHE_MODEL_REVISION,
                        "formula_config_sha256": config_signature,
                        "history_context_days": int(round(_HISTORY_MS / _DAY_MS)),
                        "history_context_start_ms": lower_ms,
                        "history_context_end_ms": upper_ms,
                        "historical_context_rows": len(v4_rows),
                        "collector_v4_rows": len(v4_rows),
                        "history_source": "collector_v4_hot_cold_sqlite",
                        "collector_v4_source_audit": source_audit,
                    })
                    cached_diagnostics.setdefault("minimum_calibration_samples", minimum_calibration_samples)
                    cached_ready_count = sum(
                        1 for point in cached
                        if isinstance(point, dict) and str(point.get("status") or "").upper() == "READY"
                    )
                    cached_requested_count = len(timestamps)
                    cached_matched_count = len(cached)
                    cached_readiness_status = _shadow_readiness_status(
                        cached_ready_count, cached_matched_count, cached_requested_count
                    )
                    cached_diagnostics.update({
                        "ready_points": cached_ready_count,
                        "matched_points": cached_matched_count,
                        "requested_points": cached_requested_count,
                        "matched_coverage_ratio": round(cached_matched_count / cached_requested_count, 6) if cached_requested_count else 0.0,
                        "ready_coverage_ratio": round(cached_ready_count / cached_requested_count, 6) if cached_requested_count else 0.0,
                        "ready_coverage_of_matched_ratio": round(cached_ready_count / cached_matched_count, 6) if cached_matched_count else 0.0,
                    })
                    results[series_id] = {
                        "status": cached_readiness_status,
                        "reason": (
                            None if cached_readiness_status == "shadow_ready"
                            else f"Live Formula v3 is partially READY: {cached_ready_count:,}/{cached_requested_count:,} requested points are READY."
                            if cached_readiness_status == "shadow_partial_ready"
                            else "Live Formula v3 has no READY samples in the requested timestamps."
                        ),
                        "source": "collector_v4_sqlite",
                        "historical_context_source": artifact_fingerprint,
                        "historical_context_artifact": artifact_path,
                        "historical_context_rows": len(v4_rows),
                        "collector_v4_source_audit": source_audit,
                        "collector_v4_rows": len(v4_rows),
                        "frozen_reference_points": frozen_points,
                        "frozen_reference_meta": frozen_meta,
                        "formula_v3": {
                            "algorithm": "causal_weekly_mad_adaptive_level_quantile_v3",
                            "algorithm_version": 3,
                            "diagnostics": cached_diagnostics,
                        },
                        "matched_rows": len(cached),
                        "points": cached,
                    }
                    continue
                frame = _normalise_observations(rows)
                if frame.empty:
                    diagnostics = {
                        "cache_hit": False,
                        "history_context_days": int(round(_HISTORY_MS / _DAY_MS)),
                        "history_context_start_ms": lower_ms,
                        "history_context_end_ms": upper_ms,
                        "historical_context_rows": len(v4_rows),
                        "collector_v4_rows": len(v4_rows),
                        "model_input_rows": 0,
                        "history_source": "collector_v4_hot_cold_sqlite",
                        "collector_v4_source_audit": source_audit,
                    }
                    excluded = source_audit.get("rows_excluded_by_reason") or {}
                    excluded_summary = ", ".join(
                        f"{name}={int(count)}"
                        for name, count in sorted(excluded.items())
                        if int(count or 0) > 0
                    )
                    reason = (
                        "No model-eligible observations exist in Collector V4 Hot/Cold SQLite "
                        "for the requested causal window."
                    )
                    if excluded_summary:
                        reason += f" Source-quality exclusions: {excluded_summary}."
                    elif len(v4_rows):
                        reason += (
                            f" Collector V4 returned {len(v4_rows):,} source-eligible rows, "
                            "but none mapped to a usable Formula V3 slot."
                        )
                    else:
                        reason += (
                            f" Collector V4 read {int(source_audit.get('rows_in_union') or 0):,} "
                            "raw rows but returned zero source-eligible observations."
                        )
                    results[series_id] = {
                        "status": "no_usable_observations",
                        "reason": reason,
                        "source": "collector_v4_sqlite",
                        "historical_context_source": artifact_fingerprint,
                        "historical_context_rows": len(v4_rows),
                        "collector_v4_rows": len(v4_rows),
                        "collector_v4_source_audit": source_audit,
                        "formula_v3": {
                            "algorithm": "causal_weekly_mad_adaptive_level_quantile_v3",
                            "algorithm_version": 3,
                            "diagnostics": diagnostics,
                        },
                        "frozen_reference_points": frozen_points,
                        "frozen_reference_meta": frozen_meta,
                        "points": [],
                    }
                    continue
                frame["series_id"] = series_id
                frame = frame.sort_values("baseline_slot_timestamp_ms").reset_index(drop=True)
                model, metadata = build_formula_v3_walk_forward(frame, config=formula_cfg)
                diagnostics = dict(metadata.get("diagnostics") or {})
                from ai_engine.contracts import SERIES
                if series_id in SERIES:
                    # Add an independent, causal short-term impulse signal.
                    # It never changes Base, Level, Sigma, Expected, calibrated bands,
                    # READY status, or the original historical Z-Score.
                    spike_signal = compute_short_term_impulse_signal(
                        pd.to_numeric(frame["baseline_slot_timestamp_ms"], errors="coerce").to_numpy(dtype=np.int64),
                        pd.to_numeric(frame["value"], errors="coerce").to_numpy(dtype=np.float64),
                    )
                    for column, values in spike_signal.items():
                        model[column] = values
                    detected_count = int(np.count_nonzero(spike_signal["spike_detected"]))
                    diagnostics["short_term_impulse_detection"] = {
                        "enabled": True,
                        "series_id": series_id,
                        "method": "past_only_robust_median_of_2m_log_changes",
                        "lookback_steps": 7,
                        "lookback_minutes": 14,
                        "minimum_history_steps": 5,
                        "scale_floor_log1p": 0.015,
                        "minimum_deviation_log1p": 0.05,
                        "threshold": 3.0,
                        "detected_points": detected_count,
                        "upward_points": int(np.count_nonzero(spike_signal["spike_direction"] == "UP")),
                        "downward_points": int(np.count_nonzero(spike_signal["spike_direction"] == "DOWN")),
                        "future_samples_used": 0,
                    }
                diagnostics.update({
                    "series_id": metadata.get("series_id") or series_id,
                    "algorithm_revision": metadata.get("algorithm_revision"),
                    # These values are emitted inside metadata["diagnostics"] by
                    # the model. Do not overwrite them from nonexistent top-level
                    # keys (which previously hid the active per-series profile).
                    "series_override_applied": diagnostics.get("series_override_applied") is True,
                    "effective_level_parameters": diagnostics.get("effective_level_parameters") or {},
                })
                diagnostics.update({
                    "cache_hit": False,
                    "cache_model_revision": _CACHE_MODEL_REVISION,
                    "formula_config_sha256": config_signature,
                    "history_context_days": int(round(_HISTORY_MS / _DAY_MS)),
                    "history_context_start_ms": lower_ms,
                    "history_context_end_ms": upper_ms,
                    "historical_context_rows": len(v4_rows),
                    "collector_v4_rows": len(v4_rows),
                    "model_input_rows": len(frame),
                    "history_source": "collector_v4_hot_cold_sqlite",
                    "collector_v4_source_audit": source_audit,
                    "cache_source": "collector_v4_raw_revision" if revision_token is not None else "collector_v4_content_digest",
                    "collector_v4_revision_token": revision_token,
                })
                # Same-slot previous-week value is a causal seasonal-naive
                # benchmark. It is included only when that exact past slot exists.
                raw_value_by_slot = {
                    int(timestamp): float(value)
                    for timestamp, value in zip(
                        pd.to_numeric(frame["baseline_slot_timestamp_ms"], errors="coerce"),
                        pd.to_numeric(frame["value"], errors="coerce"),
                    )
                    if pd.notna(timestamp) and pd.notna(value)
                    and math.isfinite(float(timestamp)) and math.isfinite(float(value))
                }
                by_timestamp: dict[int, dict[str, Any]] = {}
                for _, row in model.iterrows():
                    slot_timestamp = int(row["timestamp_ms"])
                    point = _safe_point(row)
                    point["benchmark_last_week"] = raw_value_by_slot.get(slot_timestamp - _WEEK_MS)
                    by_timestamp[slot_timestamp] = point
                # The UI's timestamps are the source timestamps. Match them to
                # their canonical two-minute slot, preserving exact source time
                # in the response so the live line can be joined without drift.
                points: list[dict[str, Any]] = []
                for timestamp in timestamps:
                    slot = _slot(timestamp)
                    point = by_timestamp.get(slot)
                    if point is None:
                        continue
                    point = dict(point)
                    point["timestamp_ms"] = timestamp
                    point["baseline_slot_timestamp_ms"] = slot
                    points.append(point)
                ready_count = sum(
                    1 for point in points
                    if str(point.get("status") or "").upper() == "READY"
                )
                requested_count = len(timestamps)
                matched_count = len(points)
                diagnostics.update({
                    "ready_points": ready_count,
                    "matched_points": matched_count,
                    "requested_points": requested_count,
                    "matched_coverage_ratio": round(matched_count / requested_count, 6) if requested_count else 0.0,
                    "ready_coverage_ratio": round(ready_count / requested_count, 6) if requested_count else 0.0,
                    "ready_coverage_of_matched_ratio": round(ready_count / matched_count, 6) if matched_count else 0.0,
                })
                if points:
                    # Persist the most recent derived tail, not the full raw
                    # history. Collector V4 Hot/Cold SQLite remains authoritative.
                    tail = list(by_timestamp.values())[-_CACHE_TAIL_ROWS:]
                    _write_cached(cache_path, series_id, fingerprint, tail, diagnostics)
                readiness_status = _shadow_readiness_status(
                    ready_count, matched_count, requested_count
                )
                results[series_id] = {
                    "status": readiness_status,
                    "reason": (
                        None if readiness_status == "shadow_ready"
                        else f"Live Formula v3 is partially READY: {ready_count:,}/{requested_count:,} requested points are READY."
                        if readiness_status == "shadow_partial_ready"
                        else "Matched live timestamps exist, but Formula v3 has no READY samples yet."
                        if matched_count else "No requested live timestamps have a valid canonical slot."
                    ),
                    "source": "collector_v4_sqlite_recomputed",
                    "historical_context_source": artifact_fingerprint,
                    "historical_context_artifact": artifact_path,
                    "historical_context_rows": len(v4_rows),
                    "collector_v4_rows": len(v4_rows),
                    "collector_v4_source_audit": source_audit,
                    "frozen_reference_points": frozen_points,
                    "frozen_reference_meta": frozen_meta,
                    "matched_rows": len(points),
                    "formula_v3": {
                        "diagnostics": diagnostics,
                        "algorithm": metadata.get("algorithm"),
                        "algorithm_version": metadata.get("algorithm_version"),
                    },
                    "points": points,
                }
            except Exception as exc:
                results[series_id] = {
                    "status": "live_shadow_error",
                    "reason": f"{type(exc).__name__}: {exc}",
                    "frozen_reference_points": frozen_points,
                    "frozen_reference_meta": frozen_meta,
                    "points": [],
                }
    return results
