"""Causal formula-based anomaly reference engine (v3).

Offline walk-forward artifact builder. It does not publish an active Baseline
or evaluate live points.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
from typing import Any, Callable

import numpy as np
import pandas as pd
from ai_engine.weekly import grouping

GRID_INTERVAL_MS = 120_000
DAY_MS = 86_400_000
WEEK_MS = 7 * DAY_MS


def _median(values: list[float] | np.ndarray) -> float:
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    return float(np.median(array)) if array.size else float("nan")


def build_formula_v3_walk_forward(
    frame: pd.DataFrame,
    *,
    config: dict[str, Any],
    check_stop: Callable[[], None] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build causal Base/Residual/Level/Expected/Z and calibrated bands."""
    if frame is None or frame.empty:
        raise RuntimeError("Formula v3 requires non-empty prepared historical data.")
    required = {"baseline_slot_timestamp_ms", "value"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Formula v3 input is missing columns: {missing}")

    cfg = dict(config) if isinstance(config, dict) else {}
    # Per-series overrides are limited to Level timing and a widening-only
    # outer-band multiplier. Seasonal Base, Sigma, reference qualification,
    # Level winsorization and calibration admission remain common.
    series_id = None
    if "series_id" in frame.columns:
        series_ids = {
            str(value).strip()
            for value in frame["series_id"].dropna().unique()
            if str(value).strip()
        }
        if len(series_ids) > 1:
            raise ValueError("Formula v3 requires exactly one series_id per input frame.")
        if series_ids:
            series_id = next(iter(series_ids))
    series_overrides = cfg.get("series_overrides", {})
    if not isinstance(series_overrides, dict):
        raise ValueError("Formula v3 series_overrides must be an object.")
    selected_override = series_overrides.get(series_id, {}) if series_id else {}
    if selected_override is None:
        selected_override = {}
    if not isinstance(selected_override, dict):
        raise ValueError(f"Formula v3 override for {series_id!r} must be an object.")
    allowed_series_overrides = {
        "level_window_hours",
        "level_exclusion_hours",
        "minimum_level_samples",
        "outer_band_multiplier",
    }
    unknown_overrides = sorted(set(selected_override) - allowed_series_overrides)
    if unknown_overrides:
        raise ValueError(
            "Formula v3 per-series overrides may change only Level and outer-band parameters; "
            f"unsupported keys: {unknown_overrides}"
        )
    cfg.update(selected_override)
    series_override_applied = bool(selected_override)
    weeks = int(cfg.get("history_weeks", 6))
    radius = 0  # exact slot only, including upgrades with the old +/-3 configuration
    sigma_floor = float(cfg.get("sigma_floor", 0.07))
    level_window_hours = float(cfg.get("level_window_hours", 24))
    level_exclusion_hours = float(cfg.get("level_exclusion_hours", 2))
    calibration_days = float(cfg.get("calibration_days", 14))
    calibration_coverage = float(cfg.get("minimum_calibration_coverage_ratio", 0.95))
    minimum_reference_samples = int(cfg.get("minimum_reference_samples", 4))
    if minimum_reference_samples>weeks:
        minimum_reference_samples = int(cfg.get("minimum_reference_weeks",4))
    minimum_reference_weeks = int(cfg.get("minimum_reference_weeks", 4))
    minimum_level_samples = int(cfg.get("minimum_level_samples", 180))
    raw_outer_band_multiplier = cfg.get("outer_band_multiplier", 1.0)
    if isinstance(raw_outer_band_multiplier, bool):
        raise ValueError("Formula v3 outer_band_multiplier must be a number between 1.0 and 3.0.")
    try:
        outer_band_multiplier = float(raw_outer_band_multiplier)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Formula v3 outer_band_multiplier must be a number between 1.0 and 3.0.") from exc
    if not np.isfinite(outer_band_multiplier) or not 1.0 <= outer_band_multiplier <= 3.0:
        raise ValueError("Formula v3 outer_band_multiplier must be between 1.0 and 3.0.")
    if weeks != 6:
        raise ValueError("Formula v3 requires six history weeks with exact matching slots.")
    if not np.isfinite(sigma_floor) or sigma_floor <= 0:
        raise ValueError("Formula v3 sigma_floor must be finite and positive.")
    if not np.isfinite(level_window_hours) or level_window_hours <= 0:
        raise ValueError("Formula v3 level_window_hours must be finite and positive.")
    if not np.isfinite(level_exclusion_hours) or level_exclusion_hours < 0:
        raise ValueError("Formula v3 level_exclusion_hours must be finite and non-negative.")
    if not np.isfinite(calibration_days) or calibration_days <= 0:
        raise ValueError("Formula v3 calibration_days must be finite and positive.")
    if not 0 < calibration_coverage <= 1:
        raise ValueError("Formula v3 calibration coverage ratio must be in (0, 1].")
    if not 1 <= minimum_reference_samples <= weeks * (2 * radius + 1):
        raise ValueError("Formula v3 minimum_reference_samples must be between 1 and 6.")
    if not 1 <= minimum_reference_weeks <= weeks:
        raise ValueError("Formula v3 minimum_reference_weeks must be between 1 and 6.")
    if minimum_level_samples < 1:
        raise ValueError("Formula v3 minimum_level_samples must be positive.")

    ordered = frame.sort_values("baseline_slot_timestamp_ms").reset_index(drop=True)
    ts_raw = pd.to_numeric(ordered["baseline_slot_timestamp_ms"], errors="coerce").to_numpy(dtype=np.float64)
    y_raw = pd.to_numeric(ordered["value"], errors="coerce").to_numpy(dtype=np.float64)
    valid = np.isfinite(ts_raw) & np.isfinite(y_raw)
    ts_raw, y_raw = ts_raw[valid], y_raw[valid]
    if not y_raw.size:
        raise RuntimeError("Formula v3 has no finite observations.")
    if np.any(ts_raw != np.floor(ts_raw)):
        raise ValueError("Formula v3 requires integral millisecond timestamps.")
    timestamps = ts_raw.astype(np.int64)
    if np.any(np.diff(timestamps) <= 0):
        raise ValueError("Formula v3 requires unique, strictly increasing timestamps.")
    if np.any((timestamps % GRID_INTERVAL_MS) != 60_000):
        raise ValueError("Formula v3 requires the project's two-minute odd-minute :00 timestamp grid.")
    if np.any(y_raw <= -1):
        raise ValueError("Formula v3 ln(1+y) requires every value to be greater than -1.")

    x = np.log1p(y_raw)
    n = len(timestamps)
    base = np.full(n, np.nan, dtype=np.float64)
    sigma = np.full(n, np.nan, dtype=np.float64)
    reference_count = np.zeros(n, dtype=np.int16)
    reference_week_count = np.zeros(n, dtype=np.int8)

    # Build each weekly recurrence as a vectorized block. Six independent
    # recurrence blocks are computed concurrently; each uses binary search
    # against the immutable sorted timestamp array instead of Python dict
    # lookups for every timestamp × six reference candidates. Chunking bounds
    # peak memory and gives Stop requests a bounded checkpoint.
    reference_started = perf_counter()
    identities = grouping(timestamps)
    reference_chunk_rows = int(cfg.get("reference_chunk_rows", 50_000))
    if not 1_000 <= reference_chunk_rows <= 250_000:
        raise ValueError("Formula v3 reference_chunk_rows must be between 1000 and 250000.")

    def build_week_block(week: int, start: int, end: int) -> np.ndarray:
        if check_stop:
            check_stop()
        target_timestamps = timestamps[start:end]
        offsets = np.arange(-radius, radius + 1, dtype=np.int64) * GRID_INTERVAL_MS
        candidates = target_timestamps[:, None] - week * WEEK_MS + offsets[None, :]
        positions = np.searchsorted(timestamps, candidates)
        in_range = positions < n
        safe_positions = np.minimum(positions, n - 1)
        exact = in_range & (timestamps[safe_positions] == candidates)
        identity=identities[start:end,None]
        exact &= (identity>=0) & (identity==identities[safe_positions])
        block = np.full(candidates.shape, np.nan, dtype=np.float64)
        block[exact] = x[safe_positions[exact]]
        return block

    requested_workers = cfg.get("reference_workers", 5)
    if isinstance(requested_workers, bool):
        raise ValueError("Formula v3 reference_workers must be an integer from 1 to 6.")
    try:
        reference_workers = int(requested_workers)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Formula v3 reference_workers must be an integer from 1 to 6.") from exc
    if str(reference_workers) != str(requested_workers).strip() or not 1 <= reference_workers <= 6:
        raise ValueError("Formula v3 reference_workers must be an integer from 1 to 6.")

    def assign_reference_chunk(start: int, end: int, executor=None) -> None:
        if check_stop:
            check_stop()
        if executor is None:
            weekly_blocks = [
                build_week_block(week, start, end)
                for week in range(1, weeks + 1)
            ]
        else:
            weekly_blocks = list(executor.map(
                lambda week: build_week_block(week, start, end),
                range(1, weeks + 1),
            ))
        reference_matrix = np.concatenate(weekly_blocks, axis=1)
        week_counts = np.column_stack([
            np.isfinite(block).any(axis=1) for block in weekly_blocks
        ]).sum(axis=1).astype(np.int8)
        reference_week_count[start:end] = week_counts
        chunk_has_reference = np.isfinite(reference_matrix).any(axis=1)
        if not np.any(chunk_has_reference):
            return
        available = reference_matrix[chunk_has_reference]
        centers = np.nanmedian(available, axis=1)
        deviations = np.abs(available - centers[:, None])
        mads = np.nanmedian(deviations, axis=1)
        base_chunk = base[start:end]
        sigma_chunk = sigma[start:end]
        count_chunk = reference_count[start:end]
        base_chunk[chunk_has_reference] = centers
        sigma_chunk[chunk_has_reference] = np.maximum(1.4826 * mads, sigma_floor)
        count_chunk[chunk_has_reference] = np.isfinite(available).sum(axis=1).astype(np.int16)

    if reference_workers == 1:
        for chunk_start in range(0, n, reference_chunk_rows):
            chunk_end = min(n, chunk_start + reference_chunk_rows)
            assign_reference_chunk(chunk_start, chunk_end)
    else:
        with ThreadPoolExecutor(
            max_workers=min(reference_workers, weeks),
            thread_name_prefix="formula-v3-reference",
        ) as executor:
            for chunk_start in range(0, n, reference_chunk_rows):
                chunk_end = min(n, chunk_start + reference_chunk_rows)
                assign_reference_chunk(chunk_start, chunk_end, executor)
    reference_compute_seconds = perf_counter() - reference_started

    residual = x - base
    valid_residual = np.isfinite(residual) & np.isfinite(sigma) & (sigma > 0)
    clean_residual = np.full(n, np.nan, dtype=np.float64)
    # Only observations with a statistically sufficient independent reference
    # may train the adaptive Level; early sparse-history residuals cannot teach
    # the model that an abnormal level is normal.
    qualified_reference = (
        (reference_count >= minimum_reference_samples)
        & (reference_week_count >= minimum_reference_weeks)
    )

    utc_index = pd.to_datetime(timestamps, unit="ms", utc=True)
    # Estimate the Level that was knowable at each historical observation using
    # an unmasked, robust trailing median.  The +exclusion shift means a point at
    # time i can only use residuals in [i-window-exclusion, i-exclusion].
    # This prevents a persistent level shift from being permanently rejected
    # by a mask centered on the old weekly Base (the former abs(residual/sigma)
    # rule).  The median is robust to isolated spikes and remains strictly causal.
    shifted_index = utc_index + pd.Timedelta(hours=level_exclusion_hours)
    query_index = shifted_index.union(utc_index).sort_values()
    # Build a causal Level prior from every qualified reference residual.
    # A hard Base-centered 3σ gate can permanently reject a sustained level
    # shift, while a hard prior-centered gate can freeze the Level after that.
    # Winsorize both stages instead: isolated spikes remain bounded and the
    # rolling median can still follow a persistent change. The +exclusion
    # shift preserves the original strictly-causal interval
    # [t-window-exclusion, t-exclusion].
    prior_level_seed = np.where(
        valid_residual & qualified_reference,
        residual,
        np.nan,
    )
    prior_level_seed_winsorized = (
        valid_residual & qualified_reference
        & (np.abs(residual) > 3.0 * sigma)
    )
    raw_residual_source = pd.Series(
        prior_level_seed,
        index=shifted_index,
    ).reindex(query_index)

    def calculate_prior_level() -> np.ndarray:
        return raw_residual_source.rolling(
            f"{level_window_hours:g}h", min_periods=1, closed="both"
        ).median().reindex(utc_index).to_numpy(dtype=np.float64)

    prior_level = calculate_prior_level()
    centered_residual = residual - prior_level
    clean_mask = (
        valid_residual & qualified_reference & np.isfinite(prior_level)
    )
    bounded_level_residual = prior_level + np.clip(
        centered_residual, -3.0 * sigma, 3.0 * sigma
    )
    clean_residual[clean_mask] = bounded_level_residual[clean_mask]
    level_sample_winsorized = (
        clean_mask & (np.abs(centered_residual) > 3.0 * sigma)
    )
    level_winsorized = prior_level_seed_winsorized | level_sample_winsorized

    # The production Level keeps the configured per-series trailing window
    # and exclusion. Current series profiles remain unchanged in this patch.
    level_source = pd.Series(clean_residual, index=shifted_index).reindex(query_index)
    level_count_source = pd.Series(
        np.isfinite(clean_residual).astype(np.int32), index=shifted_index
    ).reindex(query_index)
    level_started = perf_counter()

    def calculate_level() -> np.ndarray:
        return level_source.rolling(
            f"{level_window_hours:g}h", min_periods=1, closed="both"
        ).median().reindex(utc_index).to_numpy(dtype=np.float64)

    def calculate_level_count() -> np.ndarray:
        return level_count_source.rolling(
            f"{level_window_hours:g}h", min_periods=1, closed="both"
        ).sum().reindex(utc_index).fillna(0).to_numpy(dtype=np.int32)

    with ThreadPoolExecutor(max_workers=min(reference_workers, 2)) as executor:
        level_future = executor.submit(calculate_level)
        level_count_future = executor.submit(calculate_level_count)
        level = level_future.result()
        level_count = level_count_future.result()
    # Hold the last qualified Level when new observations are rejected as
    # out-of-band. Otherwise a sustained anomaly would empty the rolling window,
    # turn Expected/Z into NaN, and disappear from the live chart.
    level = pd.Series(level, index=utc_index).ffill().to_numpy(dtype=np.float64)
    qualified_level_count = np.where(level_count >= minimum_level_samples, level_count, np.nan)
    level_count = (
        pd.Series(qualified_level_count, index=utc_index)
        .ffill()
        .fillna(0)
        .to_numpy(dtype=np.int32)
    )
    level_compute_seconds = perf_counter() - level_started

    # The source metrics are non-negative; clamp the expected log level at
    # log1p(0)=0 so the central line cannot become physically impossible.
    expected = np.maximum(0.0, base + level)
    z = np.full(n, np.nan, dtype=np.float64)
    z_mask = (
        np.isfinite(x) & np.isfinite(expected) & np.isfinite(sigma) & (sigma > 0)
        & qualified_reference & (level_count >= minimum_level_samples)
    )
    z[z_mask] = (x[z_mask] - expected[z_mask]) / sigma[z_mask]
    abs_z = np.abs(z)

    # Closed-left makes the 14-day calibration strictly past-only. Only
    # in-band observations train its quantiles; anomalous points remain visible
    # in Z but cannot widen the bands until they swallow the anomaly.
    calibration_inlier = np.isfinite(abs_z) & (abs_z < 3.0)
    abs_z_series = pd.Series(
        np.where(calibration_inlier, abs_z, np.nan), index=utc_index
    )
    calibration_window = f"{calibration_days:g}D"
    calibration_count_series = pd.Series(
        calibration_inlier.astype(np.int32), index=utc_index
    )
    calibration_started = perf_counter()

    def calculate_m50() -> np.ndarray:
        return abs_z_series.rolling(
            calibration_window, min_periods=1, closed="left"
        ).quantile(0.50).to_numpy(dtype=np.float64)

    def calculate_m80() -> np.ndarray:
        return abs_z_series.rolling(
            calibration_window, min_periods=1, closed="left"
        ).quantile(0.80).to_numpy(dtype=np.float64)

    def calculate_calibration_count() -> np.ndarray:
        return calibration_count_series.rolling(
            calibration_window, min_periods=1, closed="left"
        ).sum().fillna(0).to_numpy(dtype=np.int32)

    with ThreadPoolExecutor(max_workers=min(reference_workers, 3)) as executor:
        m50_future = executor.submit(calculate_m50)
        m80_future = executor.submit(calculate_m80)
        calibration_count_future = executor.submit(calculate_calibration_count)
        m50 = m50_future.result()
        m80 = m80_future.result()
        calibration_count = calibration_count_future.result()
    expected_calibration_samples = int(round(calibration_days * DAY_MS / GRID_INTERVAL_MS))
    minimum_calibration_samples = int(np.ceil(expected_calibration_samples * calibration_coverage))
    # Once a qualified calibration exists, hold its quantiles/readiness when
    # out-of-band samples reduce inlier coverage below the required threshold.
    # This mirrors the Level hold and prevents persistent anomalies from
    # widening bands or making the live result disappear into warm-up.
    qualified_calibration = calibration_count >= minimum_calibration_samples
    m50 = pd.Series(
        np.where(qualified_calibration, m50, np.nan), index=utc_index
    ).ffill().to_numpy(dtype=np.float64)
    m80 = pd.Series(
        np.where(qualified_calibration, m80, np.nan), index=utc_index
    ).ffill().to_numpy(dtype=np.float64)
    # Keep the past-only q80 estimate causal; widen only the outer interval.
    # Expected, Sigma, raw Z, m50 and all readiness gates remain unchanged.
    m80 = m80 * outer_band_multiplier
    calibration_count = (
        pd.Series(
            np.where(qualified_calibration, calibration_count, np.nan),
            index=utc_index,
        )
        .ffill()
        .fillna(0)
        .to_numpy(dtype=np.int32)
    )
    calibration_compute_seconds = perf_counter() - calibration_started
    with np.errstate(over="ignore", invalid="ignore"):
        expected_raw = np.expm1(expected)
        lower50 = np.maximum(0.0, np.expm1(expected - m50 * sigma))
        upper50 = np.expm1(expected + m50 * sigma)
        lower80 = np.maximum(0.0, np.expm1(expected - m80 * sigma))
        upper80 = np.expm1(expected + m80 * sigma)
    finite_bands = (
        np.isfinite(lower50) & np.isfinite(upper50)
        & np.isfinite(lower80) & np.isfinite(upper80)
    )

    status = np.full(n, "INSUFFICIENT_REFERENCE", dtype=object)
    has_reference = (
        np.isfinite(base) & np.isfinite(sigma)
        & (reference_count >= minimum_reference_samples)
        & (reference_week_count >= minimum_reference_weeks)
    )
    status[has_reference] = "INSUFFICIENT_LEVEL"
    has_level = (
        has_reference & np.isfinite(level)
        & (level_count >= minimum_level_samples)
    )
    status[has_level] = "CALIBRATION_WARMUP"
    calibrated = has_level & np.isfinite(m50) & np.isfinite(m80) & (calibration_count>0)
    status[calibrated & ~finite_bands] = "INVALID_BAND_RANGE"
    status[calibrated & finite_bands] = "READY"

    result = pd.DataFrame({
        "series_id": str(ordered["series_id"].iloc[0]) if "series_id" in ordered.columns else "",
        "timestamp_ms": timestamps,
        "value_raw": y_raw,
        "value_log1p": x,
        "base": base,
        "reference_count": reference_count,
        "reference_week_count": reference_week_count,
        "sigma": sigma,
        "residual": residual,
        "clean_residual": clean_residual,
        "level": level,
        "level_sample_count": level_count,
        "expected": expected_raw,
        "expected_log1p": expected,
        "z": z,
        "abs_z": abs_z,
        "m50": m50,
        "m80": m80,
        "outer_band_multiplier": np.full(n, outer_band_multiplier, dtype=np.float64),
        "calibration_sample_count": calibration_count,
        "lower_50": lower50,
        "upper_50": upper50,
        "lower_80": lower80,
        "upper_80": upper80,
        "status": status,
    })
    diagnostics = {
        "rows_input": int(n),
        "rows_with_reference": int(has_reference.sum()),
        "rows_with_level": int(has_level.sum()),
        "rows_ready": int((status == "READY").sum()),
        "rows_calibration_warmup": int((status == "CALIBRATION_WARMUP").sum()),
        "rows_invalid_band_range": int((status == "INVALID_BAND_RANGE").sum()),
        "rows_insufficient_reference": int((status == "INSUFFICIENT_REFERENCE").sum()),
        "rows_insufficient_level": int((status == "INSUFFICIENT_LEVEL").sum()),
        "level_mask_candidates": int((valid_residual & qualified_reference).sum()),
        "level_mask_accepted": int(clean_mask.sum()),
        "level_mask_rejected": int((valid_residual & qualified_reference & ~clean_mask).sum()),
        "level_prior_winsorized": int(prior_level_seed_winsorized.sum()),
        "level_sample_winsorized": int(level_sample_winsorized.sum()),
        "level_winsorized": int(level_winsorized.sum()),
        "prior_level_available": int(np.isfinite(prior_level).sum()),
        "reference_count_min": int(reference_count[reference_count > 0].min()) if np.any(reference_count > 0) else 0,
        "reference_count_median": float(np.median(reference_count[reference_count > 0])) if np.any(reference_count > 0) else 0.0,
        "reference_count_max": int(reference_count.max()) if n else 0,
        "reference_week_count_min": int(reference_week_count.min()) if n else 0,
        "reference_week_count_median": float(np.median(reference_week_count)) if n else 0.0,
        "minimum_reference_samples": minimum_reference_samples,
        "minimum_reference_weeks": minimum_reference_weeks,
        "minimum_level_samples": minimum_level_samples,
        "series_id": series_id,
        "series_override_applied": series_override_applied,
        "effective_level_parameters": {
            "window_hours": level_window_hours,
            "exclusion_hours": level_exclusion_hours,
            "minimum_samples": minimum_level_samples,
        },
        "level_sample_count_median": float(np.median(level_count[level_count > 0])) if np.any(level_count > 0) else 0.0,
        "calibration_sample_count_median": float(np.median(calibration_count[calibration_count > 0])) if np.any(calibration_count > 0) else 0.0,
        "minimum_calibration_samples": minimum_calibration_samples,
        "outer_band_multiplier": outer_band_multiplier,
        "outer_band_base_quantile": 0.80,
        "latest_input_timestamp_ms": int(timestamps[-1]),
        "future_samples_used": 0,
        "reference_max_samples": weeks * (2 * radius + 1),
        "reference_workers": reference_workers,
        "reference_chunk_rows": reference_chunk_rows,
        "reference_compute_seconds": round(reference_compute_seconds, 6),
        "level_compute_seconds": round(level_compute_seconds, 6),
        "calibration_compute_seconds": round(calibration_compute_seconds, 6),
    }
    metadata = {
        "algorithm": "causal_weekly_mad_adaptive_level_quantile_v3",
        "algorithm_version": 3,
        "algorithm_revision": "3.5.0",
        "level_mask_version": 3,
        "artifact_schema_version": 2,
        "expected_output_scale": "raw",
        "transform": "log1p",
        "history_weeks": weeks,
        "window_radius_slots": radius,
        "reference_max_samples": weeks * (2 * radius + 1),
        "minimum_reference_samples": minimum_reference_samples,
        "minimum_reference_weeks": minimum_reference_weeks,
        "minimum_level_samples": minimum_level_samples,
        "readiness_policy_version": 2,
        "sigma_formula": "max(1.4826 * MAD(R_t), 0.07)",
        "level_window": f"[t-{level_window_hours + level_exclusion_hours:g}h, t-{level_exclusion_hours:g}h]",
        "level_mask": "prior Level is the unclipped causal median of qualified residuals (no absolute cap on level shifts); residuals centered on the causal prior Level are winsorized at +/-3*sigma before Level median; no Base-only 3-sigma admission gate; prior Level uses [i-window-exclusion, i-exclusion]",
        "level_hold_policy": "hold_last_qualified_level_when_reference_or_causal_prior_is_unavailable",
        "calibration_window": f"[t-{calibration_days:g}d, t)",
        "calibration_quantiles": {"m50": 0.50, "m80": 0.80},
        "outer_band_multiplier": outer_band_multiplier,
        "outer_band_policy": "per-series widening-only multiplier on the strictly past-only q80 scale; Expected, Sigma, raw Z and m50 are unchanged",
        "calibration_sample_policy": "only finite abs(Z) < 3 trains quantiles; hold last qualified quantiles and readiness when inlier coverage falls below minimum",
        "minimum_calibration_coverage_ratio": calibration_coverage,
        "reference_workers": reference_workers,
        "reference_chunk_rows": reference_chunk_rows,
        "parallel_execution": "vectorized weekly reference + concurrent Level and Calibration rolling calculations",
        "diagnostics": diagnostics,
        "activation": "offline_preview_only",
    }
    return result, metadata
