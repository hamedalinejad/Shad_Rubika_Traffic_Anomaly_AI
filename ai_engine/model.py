from __future__ import annotations

import json
import math
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

STEP_MS = 120_000
from ai_engine.contracts import FEATURE_VERSION, LEGACY_MODEL_VERSION as MODEL_VERSION
QUANTILES = (0.10, 0.25, 0.50, 0.75, 0.90)
MIN_TRAIN_ROWS = 2_500
WEEK_SLOTS = 7 * 24 * 30
from ai_engine.weekly import slot, weekly_values, WEEKS as WEEKLY_LOOKBACK, REVISION, WEIGHTS as WEEK_WEIGHTS
from ai_engine.normal_context import build_context

from ai_engine.feature_schema import FEATURE_NAMES, FEATURE_INDEX as FEATURE_INDEX, FEATURE_GROUPS, NATIVE_NAMES, feature_groups


def feature_formula_config(names=FEATURE_NAMES, *, irregular=False) -> dict[str, object]:
    return {
        "feature_version": FEATURE_VERSION, "feature_count": len(names),
        "step_ms": STEP_MS, "step_minutes": STEP_MS // 60_000,
        "timezone": "Asia/Tehran", "target_alignment": (
            "next_observed_closed_bin" if irregular else "next_slot_after_forecast_origin"),
        "target_transform": "log1p(max(value,0))",
        "recent_lags_slots": [1, 2, 3, 5, 10, 15, 30, 60],
        "recent_lags_minutes": [2, 4, 6, 10, 20, 30, 60, 120],
        "rolling_windows_slots": [5, 15, 30, 60],
        "rolling_windows_minutes": [10, 30, 60, 120],
        "rolling_statistics": ["mean", "population_std"],
        "delta_features": {"median_mad_last_slots": 7, "mean_last_slots": [5, 15],
                            "max_min_last_slots": 15},
        "exact_historical_lags_slots": [WEEK_SLOTS*i for i in range(1,WEEKLY_LOOKBACK+1)],
        "weekly_slots": WEEK_SLOTS, "weekly_lookback": WEEKLY_LOOKBACK,
        "weekly_recency_weights": list(WEEK_WEIGHTS), "slot_revision": REVISION,
        "weekly_matching": ("nearest historical observation within weekly tolerance" if irregular else
                            "exact Tehran lags; scale from 10 past slots, shape alignment up to 10 minutes"),
        "weekly_summaries": [n for n in names if n in FEATURE_NAMES[slice(*FEATURE_GROUPS["weekly_robust_summaries"])]],
        "dual_target": "log1p(value) minus guarded_anchor",
        "series_policy": "own_signal_only",
        "feature_groups": {name: {"indices": [i for i, n in enumerate(names) if n in NATIVE_NAMES[slice(*bounds)]]}
                           for name, bounds in feature_groups(names).items()},
        "feature_names": list(names),
        "contiguous_source_requirement_slots": None if irregular else 61,
    }


def _local_calendar(ts_ms: int) -> tuple[int, int]:
    weekday, minute = slot(ts_ms)
    return minute, weekday


def _robust_scale(values: np.ndarray) -> float:
    med = float(np.median(values))
    return max(1.4826 * float(np.median(np.abs(values - med))), 0.015)


def _feature_vector(
    ts: np.ndarray,
    logv: np.ndarray,
    index: int,
    peer_by_ts: dict[int, float] | None = None,
    own_by_ts: dict[int, float] | None = None,
    context=None, *, legacy=False,
) -> list[float]:
    # Features describe the NEXT, not the current, two-minute target slot.
    target_ms = int(ts[index]) + STEP_MS
    minute, dow = _local_calendar(target_ms)
    history = logv[index - 60:index + 1]
    delta = np.diff(history)
    med_delta = float(np.median(delta[-7:]))
    mad_delta = float(np.median(np.abs(delta[-7:] - med_delta)))
    features: list[float] = [
        math.sin(2 * math.pi * minute / 1440), math.cos(2 * math.pi * minute / 1440),
        math.sin(2 * math.pi * dow / 7), math.cos(2 * math.pi * dow / 7),
    ]
    for lag_from_target in (1, 2, 3, 5, 10, 15, 30, 60):
        features.append(float(logv[index + 1 - lag_from_target]))
    for window in (5, 15, 30, 60):
        values = logv[index - window + 1:index + 1]
        features.extend((float(np.mean(values)), float(np.std(values))))
    features.extend((med_delta, mad_delta, float(np.mean(delta[-5:])), float(np.mean(delta[-15:])),
                     float(np.max(delta[-15:])), float(np.min(delta[-15:]))))
    # Match the target's calendar time even if intervening rows are missing.
    if own_by_ts is None:
        own_by_ts = {int(t): float(v) for t, v in zip(ts, logv)}
    samples = list(weekly_values(own_by_ts,target_ms))
    features.extend(float(v) if v is not None else math.nan for v in samples)
    weights = (.50,.20,.12,.08,.06,.04) if legacy else WEEK_WEIGHTS
    valid = [(v,w) for v,w in zip(samples,weights) if v is not None and math.isfinite(v)]
    if valid:
        from statistics import median
        center = median(v for v,_ in valid)
        weight = sum(w for _,w in valid)
        mean = sum(v*w for v,w in valid)/weight
        features.extend((mean,sum(abs(v-mean)*w for v,w in valid)/weight,center,
                         median(abs(v-center) for v,_ in valid),float(len(valid)),float(logv[index]-mean)))
    else:
        features.extend((math.nan,math.nan,math.nan,math.nan,0.,math.nan))
    # Only preceding slots of the same weekly recurrence contribute to motion.
    steps, slopes = [], []
    for week, v in enumerate(samples,1):
        if v is None:
            continue
        past = target_ms - week*WEEK_SLOTS*STEP_MS
        for lag, destination in ((1,steps),(5,slopes)):
            prior = own_by_ts.get(past-lag*STEP_MS)
            if prior is not None:
                destination.append(float(v-prior))
    from statistics import median
    step = median(steps) if steps else math.nan
    spread = median(abs(q-step) for q in steps) if steps else math.nan
    # Exclude the latest movement from its own noise estimate. A sudden jump
    # should not automatically move the next prediction to the new extreme.
    prior_steps = delta[-17:-1]
    drift = float(np.median(prior_steps))
    scale = max(.002,1.4826*float(np.median(abs(prior_steps-drift))))
    innovation = float(delta[-1]-drift)
    anchor = float(history[-1])
    features.extend((step,spread,median(slopes) if slopes else math.nan, innovation,scale))
    if legacy:
        returning = abs(history[-1]-history[-3]-2*drift) < .35*abs(innovation)
        if not returning and abs(innovation) > max(.075,5*scale):
            anchor -= .85*innovation
    else:
        from ai_engine.weekly import pattern
        from ai_engine.normal_context import NORMAL
        origin = target_ms-STEP_MS
        p = context.weekly(origin) if context else pattern(own_by_ts, origin, target_ms)
        d = context.decision(min(origin, next(reversed(context.raw)))) if context else NORMAL
        short = float(history[-1]-history[-6])/5
        long = float(history[-1]-history[-16])/15
        acceleration = short-float(history[-6]-history[-11])/5
        deviation = own_by_ts.get(origin, float(history[-1]))-float(history[-1])
        features.extend((p.expected, *p.growth, p.agreement, p.similarity, p.confidence,
                         short, long, acceleration, p.scale, d.age, float(d.state == "RECOVERY"), deviation))
        # The adaptive guard already isolates spikes. Do not remove a second
        # innovation from an accepted rise or the first return observation.
        if p.source == "scaled_shape" and p.confidence >= .4 and not d.protected:
            shift = max(-.035, min(.035, p.expected-anchor))
            anchor += .5*p.confidence*shift
    features.append(max(0., anchor))
    # Legacy peer parameters are ignored even when supplied by an older client.
    return features


IRREGULAR_WEEKLY_TOLERANCE_MS = 10 * 60_000


def _nearest_log(keys: np.ndarray, values: np.ndarray, stamp: int, tolerance_ms: int) -> float:
    """Nearest observed log value around a past wall-clock timestamp."""
    if keys.size == 0:
        return math.nan
    position = int(np.searchsorted(keys, int(stamp), side="left"))
    best, distance = -1, tolerance_ms + 1
    if position < keys.size:
        gap = abs(int(keys[position]) - int(stamp))
        if gap <= tolerance_ms:
            best, distance = position, gap
    if position > 0:
        gap = abs(int(stamp) - int(keys[position - 1]))
        if gap < distance:
            best = position - 1
    return float(values[best]) if best >= 0 else math.nan


def _irregular_weekly_pattern(samples, history, last, observed_origin, keys, values, tolerance_ms):
    """Scale each previous week to today's level; tolerate a shifted sample phase."""
    from statistics import median
    estimates, weights, growth = [], [], [[] for _ in range(4)]
    for week, (sample, weight) in enumerate(zip(samples, WEEK_WEIGHTS), 1):
        if not math.isfinite(sample):
            continue
        shift = week * 7 * 86_400_000
        past_target = _nearest_log(keys, values, observed_origin - shift, tolerance_ms)
        if math.isfinite(past_target) and math.isfinite(last):
            estimates.append(last + (sample - past_target))
            weights.append(weight)
        for dest, horizon in zip(growth, (5, 10, 15, 30)):
            start = _nearest_log(keys, values, observed_origin - shift, tolerance_ms)
            stop = _nearest_log(keys, values, observed_origin - shift + horizon * STEP_MS, tolerance_ms)
            if math.isfinite(start) and math.isfinite(stop):
                dest.append(stop - start)
    if not estimates:
        return None
    center = median(estimates)
    radius = max(.012, 2.5 * median(abs(x - center) for x in estimates))
    total = sum(weights)
    expected = sum(w * max(center - radius, min(center + radius, x))
                   for x, w in zip(estimates, weights)) / total
    spread = median(abs(x - expected) for x in estimates)
    changes = tuple(sum(g) / len(g) if g else math.nan for g in growth)
    direction = changes[1]
    if not math.isfinite(direction):
        moves = [x - last for x in estimates] if math.isfinite(last) else []
        direction = median(moves) if moves else 0.0
    def sign(x):
        return 0 if abs(x) < .008 else (1 if x > 0 else -1)
    votes = [x for x in growth[1]] or [x - last for x in estimates]
    agreement = sum(sign(x) == sign(direction) for x in votes) / max(1, len(votes))
    similarity = math.exp(-spread / .055)
    consistency = math.exp(-spread / .055)
    confidence = min(1., .35 * similarity + .25 * agreement + .20 * consistency + .20 * (len(estimates) / len(WEEK_WEIGHTS)))
    matches = sum(abs(x - expected) <= max(.035, min(.085, 2 * spread)) for x in estimates)
    confidence = min(confidence, .35 if matches < 2 else .72 if matches == 2 else 1.)
    return expected, changes, agreement, similarity, confidence


def _irregular_feature_vector(
    ts: np.ndarray, logv: np.ndarray, target_ms: int,
    own_by_ts: dict[int, float] | None, context=None,
    max_gap_seconds: int = 0, *, weekly_source=None,
) -> list[float]:
    """Time-aware feature vector for irregular WAN observations.

    Every lag is an as-of lookup at the requested wall-clock time: missing
    samples repeat the last known value instead of inventing a fake 2-minute
    row. No forward-filled observation is ever used as a target.
    """
    target_ms = int(target_ms)
    minute, dow = _local_calendar(target_ms)
    tolerance_ms = max(IRREGULAR_WEEKLY_TOLERANCE_MS,
                       min(30 * 60_000, int(max_gap_seconds or 0) * 2000))
    grid = target_ms - np.arange(61, 0, -1, dtype=np.int64) * STEP_MS
    indices = np.searchsorted(ts, grid, side="right") - 1
    valid = indices >= 0
    from bisect import bisect_right
    source_times = context.source_times if context is not None else {}
    breaks = context.interruptions if context is not None else ()
    origin = int(grid[-1])
    boundary = bisect_right(breaks, origin)
    segment = breaks[boundary-1] if boundary else 0
    selected = ts[indices.clip(min=0)]
    valid &= selected >= segment
    if max_gap_seconds:
        # Expire held inputs by the actual acquisition time, not the rounded
        # closing time. Recursive inputs are never counted as observations.
        held = np.flatnonzero(valid & (selected != grid))
        for k in held:
            if grid[k] - source_times.get(int(selected[k]), selected[k]) > max_gap_seconds * 1000:
                valid[k] = False
    history = np.full(61, math.nan, dtype=np.float64)
    history[valid] = logv[indices[valid]]
    last_index = int(indices[-1]) if valid[-1] else -1
    if last_index < 0:
        observed_origin = target_ms - STEP_MS
        last = math.nan
    else:
        observed_origin = int(ts[last_index])
        last = float(history[-1])
    delta = np.diff(history)
    def finite_tail(values, count):
        tail = values[-count:]
        return tail[np.isfinite(tail)]
    recent7 = finite_tail(delta, 7)
    med_delta = float(np.median(recent7)) if recent7.size else math.nan
    mad_delta = float(np.median(np.abs(recent7 - med_delta))) if recent7.size else math.nan
    features: list[float] = [
        math.sin(2 * math.pi * minute / 1440), math.cos(2 * math.pi * minute / 1440),
        math.sin(2 * math.pi * dow / 7), math.cos(2 * math.pi * dow / 7),
    ]
    for lag in (1, 2, 3, 5, 10, 15, 30, 60):
        features.append(float(history[-lag]))
    for window in (5, 15, 30, 60):
        values = finite_tail(history, window)
        if values.size:
            features.extend((float(np.mean(values)), float(np.std(values))))
        else:
            features.extend((math.nan, math.nan))
    mean5 = finite_tail(delta, 5); mean15 = finite_tail(delta, 15)
    features.extend((med_delta, mad_delta,
                     float(np.mean(mean5)) if mean5.size else math.nan,
                     float(np.mean(mean15)) if mean15.size else math.nan,
                     float(np.max(mean15)) if mean15.size else math.nan,
                     float(np.min(mean15)) if mean15.size else math.nan))
    own_map = own_by_ts if own_by_ts is not None else {
        int(t): float(v) for t, v in zip(ts.tolist(), logv.tolist())
    }
    if weekly_source is None and context is not None and own_map is context.raw:
        weekly_source = context.weekly_arrays
    if weekly_source is not None:
        weekly_keys, weekly_vals = weekly_source
    else:
        ordered = sorted(own_map.items())
        weekly_keys = np.asarray([item[0] for item in ordered], dtype=np.int64)
        weekly_vals = np.asarray([item[1] for item in ordered], dtype=np.float64)
    samples = [
        _nearest_log(weekly_keys, weekly_vals, target_ms - week * 7 * 86_400_000, tolerance_ms)
        for week in range(1, WEEKLY_LOOKBACK + 1)
    ]
    features.extend(float(v) if math.isfinite(v) else math.nan for v in samples)
    valid_pairs = [(v, w) for v, w in zip(samples, WEEK_WEIGHTS) if math.isfinite(v)]
    if valid_pairs:
        from statistics import median
        center = median(v for v, _ in valid_pairs)
        weight = sum(w for _, w in valid_pairs)
        mean = sum(v * w for v, w in valid_pairs) / weight
        features.extend((mean, sum(abs(v - mean) * w for v, w in valid_pairs) / weight,
                         center, median(abs(v - center) for v, _ in valid_pairs),
                         float(len(valid_pairs)), float(last - mean) if math.isfinite(last) else math.nan))
    else:
        features.extend((math.nan, math.nan, math.nan, math.nan, 0., math.nan))
    steps, slopes = [], []
    for week, sample in enumerate(samples, 1):
        if not math.isfinite(sample):
            continue
        past = target_ms - week * 7 * 86_400_000
        prior1 = _nearest_log(weekly_keys, weekly_vals, past - STEP_MS, tolerance_ms)
        prior5 = _nearest_log(weekly_keys, weekly_vals, past - 5 * STEP_MS, tolerance_ms)
        if math.isfinite(prior1):
            steps.append(float(sample - prior1))
        if math.isfinite(prior5):
            slopes.append(float(sample - prior5))
    from statistics import median
    step = median(steps) if steps else math.nan
    spread = median(abs(value - step) for value in steps) if steps else math.nan
    prior_steps = finite_tail(delta[:-1], 16)
    if prior_steps.size:
        drift = float(np.median(prior_steps))
        scale = max(.002, 1.4826 * float(np.median(np.abs(prior_steps - drift))))
    else:
        drift, scale = 0., .002
    innovation = float(delta[-1] - drift) if math.isfinite(float(delta[-1])) else math.nan
    anchor = last
    features.extend((step, spread, median(slopes) if slopes else math.nan, innovation, scale))
    from ai_engine.weekly import pattern
    from ai_engine.normal_context import NORMAL
    p = context.weekly(observed_origin, target_ms) if context is not None else pattern(own_map, observed_origin, target_ms)
    if not math.isfinite(p.expected) or p.confidence < .2:
        fallback = _irregular_weekly_pattern(samples, history, last, observed_origin,
                                             weekly_keys, weekly_vals, tolerance_ms)
        if fallback is not None:
            expected, growth, agreement, similarity, confidence = fallback
            p = type(p)(expected, growth, agreement, similarity, confidence,
                        p.scale, p.matches, p.spread, p.moves, p.scaled_last, p.valid_weeks, "tolerant_weekly")
    d = context.decision(min(observed_origin, next(reversed(context.raw)))) if context is not None and context.raw else NORMAL
    short = (float(history[-1] - history[-6]) / 5
             if math.isfinite(float(history[-1])) and math.isfinite(float(history[-6])) else math.nan)
    long = (float(history[-1] - history[-16]) / 15
            if math.isfinite(float(history[-1])) and math.isfinite(float(history[-16])) else math.nan)
    acceleration = (short - float(history[-6] - history[-11]) / 5
                    if math.isfinite(short) and math.isfinite(float(history[-6])) and math.isfinite(float(history[-11])) else math.nan)
    deviation = (float(own_by_ts.get(observed_origin, last)) - last
                 if own_by_ts is not None and math.isfinite(last) else 0.)
    features.extend((p.expected, *p.growth, p.agreement, p.similarity, p.confidence,
                     short, long, acceleration, p.scale, d.age, float(d.state == "RECOVERY"), deviation))
    if p.source in {"scaled_shape", "tolerant_weekly"} and p.confidence >= .4 and not d.protected and math.isfinite(last) and math.isfinite(p.expected):
        shift = max(-.035, min(.035, p.expected - anchor))
        anchor += .5 * p.confidence * shift
    features.append(max(0., float(anchor)) if math.isfinite(anchor) else 0.)
    # Restrict timing features to observations available at the forecast cutoff,
    # even when training with the full history or recursively predicting.
    end = int(np.searchsorted(weekly_keys, origin, side="right"))
    start = int(np.searchsorted(weekly_keys, max(segment, origin - 15 * STEP_MS + 1)))
    age = interval = rate = math.nan
    if end > start:
        stamp = int(weekly_keys[end-1])
        acquired = source_times.get(stamp, stamp)
        age = (origin - acquired) / 1000
        if end >= 2 and weekly_keys[end-2] >= segment:
            prior = int(weekly_keys[end-2])
            interval = (acquired - source_times.get(prior, prior)) / 1000
            pos = int(np.searchsorted(ts, stamp))
            if interval > 0 and 0 < pos < len(ts) and ts[pos] == stamp and ts[pos-1] == prior:
                rate = float(logv[pos] - logv[pos-1]) * 60 / interval
    features.extend((age, interval, float(max(0, end-start)), rate))
    if len(features) != len(NATIVE_NAMES):
        raise ValueError(f"Irregular feature vector has {len(features)} values; expected {len(NATIVE_NAMES)}")
    return features


def build_feature_rows(
    timestamps_ms: list[int] | np.ndarray,
    values: list[float] | np.ndarray,
    peer_timestamps_ms: list[int] | np.ndarray | None = None,
    peer_values: list[float] | np.ndarray | None = None,
    progress_callback=None,
    *, context=None, legacy=False, max_gap_seconds=0, breaks=(), irregular: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ts = np.asarray(timestamps_ms, dtype=np.int64)
    val = np.asarray(values, dtype=np.float64)
    if ts.ndim != 1 or val.ndim != 1 or ts.size != val.size:
        raise ValueError("timestamps and values must be one-dimensional arrays of equal length")
    if ts.size < 62 and not max_gap_seconds and not irregular:
        return np.empty((0, 0), np.float32), np.empty(0, np.float32), np.empty(0, np.int64), np.empty(0, np.float64)
    order = np.argsort(ts, kind="stable")
    ts, val = ts[order], val[order]
    if np.any(np.diff(ts) <= 0):
        raise ValueError("timestamps must be strictly increasing after canonical-slot deduplication")
    if not np.isfinite(val).all() or np.any(val < 0):
        raise ValueError("values must be finite and non-negative")
    if legacy:
        from ai_engine.legacy_context import normal_context
        normal = context.clean if context is not None else normal_context(ts, val)[0]
        logv = np.log1p(normal)
        own_map = dict(zip(ts.tolist(), logv.tolist()))
    else:
        context = context or build_context(ts, val, breaks=breaks if irregular else None)
        logv = np.log1p(context.clean)
        own_map = context.raw
    if irregular and not legacy:
        if ts.size < 2:
            return np.empty((0, 0), np.float32), np.empty(0, np.float32), np.empty(0, np.int64), np.empty(0, np.float64)
        weekly_source = context.weekly_arrays
        break_set = set(int(item) for item in breaks)
        max_rows = int(ts.size) - 1
        X = np.empty((max_rows, len(NATIVE_NAMES)), dtype=np.float32)
        y = np.empty(max_rows, dtype=np.float32)
        target_ts = np.empty(max_rows, dtype=np.int64)
        target_actual = np.empty(max_rows, dtype=np.float64)
        count = 0
        total_steps = max(1, max_rows)
        for i in range(0, ts.size - 1):
            target = int(ts[i + 1])
            origin = int(ts[i])
            if (target in break_set or target - origin < STEP_MS or
                    (max_gap_seconds and target - STEP_MS - context.source_times.get(origin, origin)
                     > max_gap_seconds * 1000)):
                # Never train across a long-native-outage boundary.
                continue
            X[count] = _irregular_feature_vector(
                ts, logv, target, own_map, context, max_gap_seconds, weekly_source=weekly_source,
            )
            y[count] = math.log1p(float(val[i + 1]))
            target_ts[count] = target
            target_actual[count] = float(val[i + 1])
            count += 1
            if progress_callback and (i % 2500 == 0):
                progress_callback(i, total_steps)
        if progress_callback:
            progress_callback(total_steps, total_steps)
        return X[:count].copy(), y[:count].copy(), target_ts[:count].copy(), target_actual[:count].copy()
    observed = None
    if max_gap_seconds:
        from collector_v4.grid import feature_grid
        slots, indices = feature_grid(ts, max_gap_seconds, breaks)
        indices = np.asarray(indices, dtype=np.int64)
        observed = np.asarray(slots, dtype=np.int64) == ts[indices]
        ts = np.asarray(slots, dtype=np.int64)
        logv, val = logv[indices], val[indices]
    peer_map = None

    # Preallocate numeric arrays instead of accumulating hundreds of thousands
    # of Python float/list objects. This materially reduces peak RAM on long windows.
    max_rows = max(0, int(ts.size) - 61)
    feature_count = 44 if legacy else len(FEATURE_NAMES)
    X = np.empty((max_rows, feature_count), dtype=np.float32)
    y = np.empty(max_rows, dtype=np.float32)
    target_ts = np.empty(max_rows, dtype=np.int64)
    target_actual = np.empty(max_rows, dtype=np.float64)
    contiguous = np.diff(ts) == STEP_MS
    if breaks:
        contiguous &= ~np.isin(ts[1:], list(breaks))
    count = 0
    total_steps = max(1, int(ts.size) - 61)
    for i in range(60, ts.size - 1):
        if observed is not None and not observed[i+1]:
            # The training/scoring target must be a real observation. The origin
            # slot may be forward-filled inside max_sample_gap_seconds (WAN).
            continue
        # 61 consecutive 2-minute intervals are required for the 60-lag window
        # and the next-step target. No interpolation across source gaps.
        if not bool(np.all(contiguous[i - 60:i + 1])):
            if progress_callback and ((i - 59) % 2500 == 0):
                progress_callback(i - 59, total_steps)
            continue
        X[count] = _feature_vector(ts, logv, i, peer_map, own_map, context, legacy=legacy)
        y[count] = math.log1p(float(val[i + 1]))
        target_ts[count] = int(ts[i + 1])
        target_actual[count] = float(val[i + 1])
        count += 1
        if progress_callback and ((i - 59) % 2500 == 0):
            progress_callback(i - 59, total_steps)
    if progress_callback:
        progress_callback(total_steps, total_steps)
    return X[:count].copy(), y[:count].copy(), target_ts[:count].copy(), target_actual[:count].copy()


def _ordered_quantiles(models: dict[str, Any], X: np.ndarray) -> dict[float, np.ndarray]:
    raw = {q: np.asarray(models[str(q)].predict(X), dtype=np.float64) for q in QUANTILES}
    matrix = np.column_stack([raw[q] for q in QUANTILES])
    matrix.sort(axis=1)
    return {q: matrix[:, i] for i, q in enumerate(QUANTILES)}


def _finite_sample_quantile(scores: np.ndarray, coverage: float) -> float:
    scores = scores[np.isfinite(scores)]
    if not len(scores):
        return 0.0
    rank = min(len(scores), max(1, int(math.ceil((len(scores) + 1) * coverage))))
    return float(np.partition(scores, rank - 1)[rank - 1])


def _mean_pinball_loss(actual: np.ndarray, predictions: dict[float, np.ndarray]) -> float:
    losses = []
    for quantile in QUANTILES:
        error = actual - predictions[quantile]
        losses.append(np.maximum(quantile * error, (quantile - 1.0) * error))
    return float(np.mean(np.column_stack(losses))) if losses else float("inf")


def train_series(
    timestamps_ms: list[int], values: list[float], output_dir: Path, series_id: str,
    peer_timestamps_ms: list[int] | None = None, peer_values: list[float] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    try:
        from sklearn.ensemble import HistGradientBoostingRegressor
        import joblib
    except ImportError as exc:
        raise RuntimeError("AI dependencies missing. Install ai_engine/requirements.txt") from exc

    X, y, target_ts, target_actual = build_feature_rows(timestamps_ms, values, peer_timestamps_ms, peer_values)
    if len(y) < MIN_TRAIN_ROWS:
        raise ValueError(f"{series_id}: need at least {MIN_TRAIN_ROWS} contiguous training rows; got {len(y)}")
    # Three chronological segments prevent calibration leakage into the final test:
    # fit -> conformal calibration -> untouched evaluation holdout.
    holdout = min(max(5_040, int(len(y) * 0.10)), max(500, len(y) // 4))
    calibration = min(max(1_440, int(len(y) * 0.05)), max(300, len(y) // 8))
    test_start = len(y) - holdout
    calibration_start = test_start - calibration
    if calibration_start < 1_500 or test_start <= calibration_start:
        raise ValueError(f"{series_id}: insufficient chronological train/calibration/holdout segments")

    candidate_models: dict[str, Any] = {}
    for q in QUANTILES:
        model = HistGradientBoostingRegressor(
            loss="quantile", quantile=q, max_iter=120, max_leaf_nodes=15,
            max_depth=5, learning_rate=0.055, l2_regularization=2.5,
            min_samples_leaf=35, early_stopping=False, random_state=42,
        )
        model.fit(X[:calibration_start], y[:calibration_start])
        candidate_models[str(q)] = model

    actual = y[test_start:]
    candidate_q = _ordered_quantiles(candidate_models, X[test_start:])
    candidate_pinball = _mean_pinball_loss(actual, candidate_q)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / f"{series_id.lower()}_v3.joblib"
    selected_models = candidate_models
    incumbent_pinball = None
    incumbent_compatible = False
    incumbent_payload: dict[str, Any] | None = None
    try:
        loaded_incumbent = joblib.load(model_path)
        incumbent_payload = loaded_incumbent if isinstance(loaded_incumbent, dict) else None
        incumbent_compatible = (
            incumbent_payload is not None
            and int(incumbent_payload.get("feature_version", -1)) == FEATURE_VERSION
            and isinstance(incumbent_payload.get("models"), dict)
            and all(str(q) in incumbent_payload["models"] for q in QUANTILES)
            and int(incumbent_payload.get("training_cutoff_timestamp_ms") or 0) < int(target_ts[calibration_start])
        )
        if incumbent_compatible:
            incumbent_q = _ordered_quantiles(incumbent_payload["models"], X[test_start:])
            incumbent_pinball = _mean_pinball_loss(actual, incumbent_q)
            # Keep the incumbent unless the candidate is at least 1% better.
            # This avoids replacing a working model because of tiny holdout noise.
            if incumbent_pinball < candidate_pinball * 0.99:
                selected_models = incumbent_payload["models"]
    except (OSError, ValueError, KeyError, TypeError, EOFError):
        incumbent_compatible = False

    promoted_candidate = selected_models is candidate_models
    calibration_q = _ordered_quantiles(selected_models, X[calibration_start:test_start])
    calibration_actual = y[calibration_start:test_start]
    calibration_score50 = np.maximum.reduce((
        calibration_q[0.25] - calibration_actual,
        calibration_actual - calibration_q[0.75],
        np.zeros_like(calibration_actual),
    ))
    calibration_score80 = np.maximum.reduce((
        calibration_q[0.10] - calibration_actual,
        calibration_actual - calibration_q[0.90],
        np.zeros_like(calibration_actual),
    ))
    pad50 = _finite_sample_quantile(calibration_score50, 0.50)
    pad80 = _finite_sample_quantile(calibration_score80, 0.80)
    holdout_q = _ordered_quantiles(selected_models, X[test_start:])
    med = holdout_q[0.5]
    lower50, upper50 = holdout_q[0.25] - pad50, holdout_q[0.75] + pad50
    lower80, upper80 = holdout_q[0.10] - pad80, holdout_q[0.90] + pad80
    scale = np.maximum((holdout_q[0.90] - holdout_q[0.10]) / 2.563, 0.015)
    z = (actual - med) / scale
    naive = np.asarray([math.log1p(max(values[max(0, np.searchsorted(timestamps_ms, t) - 1)], 0.0)) for t in target_ts[test_start:]], dtype=np.float64)
    mae = float(np.mean(np.abs(actual - med)))
    naive_mae = float(np.mean(np.abs(actual - naive))) if len(naive) else None
    metrics = {
        "mae_log1p": mae,
        "rmse_log1p": float(np.sqrt(np.mean((actual - med) ** 2))),
        "naive_last_value_mae_log1p": naive_mae,
        "coverage_50": float(np.mean((actual >= lower50) & (actual <= upper50))),
        "coverage_80": float(np.mean((actual >= lower80) & (actual <= upper80))),
        "mean_width_50_log1p": float(np.mean(upper50 - lower50)),
        "mean_width_80_log1p": float(np.mean(upper80 - lower80)),
        "mean_abs_z": float(np.mean(np.abs(z))),
        "mean_pinball_loss": _mean_pinball_loss(actual, holdout_q),
        "candidate_mean_pinball_loss": candidate_pinball,
        "incumbent_mean_pinball_loss": incumbent_pinball,
        "incumbent_compatible": incumbent_compatible,
        "candidate_promoted": promoted_candidate,
        "holdout_start_timestamp_ms": int(target_ts[test_start]),
        "holdout_end_timestamp_ms": int(target_ts[-1]),
    }

    now_utc = datetime.now(timezone.utc).isoformat()
    selected_trained_at = (
        str(incumbent_payload.get("trained_at_utc") or now_utc)
        if incumbent_compatible and not promoted_candidate and incumbent_payload is not None
        else now_utc
    )
    selected_cutoff = (
        int(incumbent_payload.get("training_cutoff_timestamp_ms") or target_ts[calibration_start - 1])
        if incumbent_compatible and not promoted_candidate and incumbent_payload is not None
        else int(target_ts[calibration_start - 1])
    )
    payload = {
        "models": selected_models, "pad50_log": pad50, "pad80_log": pad80,
        "feature_version": FEATURE_VERSION, "model_version": MODEL_VERSION,
        "series_id": series_id, "trained_at_utc": selected_trained_at,
        "last_evaluated_at_utc": now_utc,
        "training_cutoff_timestamp_ms": selected_cutoff,
    }
    fd, temp_name = tempfile.mkstemp(prefix=f".{model_path.name}.", suffix=".tmp", dir=str(output_dir))
    os.close(fd)
    try:
        joblib.dump(payload, temp_name, compress=3)
        os.replace(temp_name, model_path)
    finally:
        try: os.unlink(temp_name)
        except OSError: pass

    holdout_predictions: list[dict[str, Any]] = []
    for j, t in enumerate(target_ts[test_start:]):
        holdout_predictions.append({
            "target_timestamp_ms": int(t),
            "expected_log": float(med[j]),
            "lower_50_log": float(lower50[j]), "upper_50_log": float(upper50[j]),
            "lower_80_log": float(lower80[j]), "upper_80_log": float(upper80[j]),
            "actual": float(target_actual[test_start + j]),
            "model_z": float(z[j]), "model_version": MODEL_VERSION,
            "forecast_origin_ms": int(t - STEP_MS),
        })
    meta = {
        "series_id": series_id, "status": "shadow_ready", "model_version": MODEL_VERSION,
        "feature_version": FEATURE_VERSION, "rows": len(timestamps_ms),
        "feature_rows": len(y), "training_rows": calibration_start,
        "calibration_rows": test_start - calibration_start, "holdout_rows": len(y) - test_start,
        "quantiles": list(QUANTILES), "pad50_log": pad50, "pad80_log": pad80,
        "model": model_path.name, "metrics": metrics,
        "candidate_promoted": promoted_candidate,
        "trained_at_utc": selected_trained_at,
        "last_evaluated_at_utc": now_utc,
    }
    meta_path = output_dir / f"{series_id.lower()}_v3.json"
    tmp_meta = meta_path.with_suffix(".json.tmp")
    tmp_meta.write_text(json.dumps(meta, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp_meta, meta_path)
    return meta, holdout_predictions


def predict_next(model_file: Path, timestamps_ms: list[int], values: list[float],
                 peer_timestamps_ms: list[int] | None = None, peer_values: list[float] | None = None,
                 online_pad50: float | None = None, online_pad80: float | None = None) -> dict[str, float] | None:
    import joblib
    ts = np.asarray(timestamps_ms, dtype=np.int64)
    val = np.asarray(values, dtype=np.float64)
    if len(ts) < 61 or len(ts) != len(val) or np.any(np.diff(ts[-61:]) != STEP_MS):
        return None
    context = build_context(ts, val)
    logv = np.log1p(context.clean)
    x = np.asarray([_feature_vector(ts, logv, len(ts)-1, None, context.raw, context)], dtype=np.float32)
    payload = joblib.load(model_file)
    if payload.get("feature_version") != FEATURE_VERSION:
        raise ValueError("Weekly model must be rebuilt")
    q = _ordered_quantiles(payload["models"], x)
    p50 = float(q[0.5][0])
    p25 = float(q[0.25][0])
    p75 = float(q[0.75][0])
    p10 = float(q[0.10][0])
    p90 = float(q[0.90][0])
    pad50 = float(payload.get("pad50_log", 0.0) if online_pad50 is None else online_pad50)
    pad80 = float(payload.get("pad80_log", 0.0) if online_pad80 is None else online_pad80)
    return {
        "expected": max(0.0, math.expm1(p50)),
        "lower_50": max(0.0, math.expm1(p25 - pad50)),
        "upper_50": max(0.0, math.expm1(p75 + pad50)),
        "lower_80": max(0.0, math.expm1(p10 - pad80)),
        "upper_80": max(0.0, math.expm1(p90 + pad80)),
        "model_z": float("nan"),
        "forecast_z": float("nan"),
    }
