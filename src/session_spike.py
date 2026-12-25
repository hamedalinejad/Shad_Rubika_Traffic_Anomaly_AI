"""Short-term impulse detection for Shad/Rubika Traffic and Sessions.

This is deliberately independent of Formula V3's historical Base, Sigma,
Expected, calibrated bands and baseline Z-Score. It measures an abrupt change
between adjacent two-minute observations against the recent, strictly-past
distribution of one-step log changes.
"""
from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np

GRID_INTERVAL_MS = 120_000

DEFAULT_LOOKBACK_STEPS = 7
DEFAULT_MIN_HISTORY_STEPS = 5
DEFAULT_SCALE_FLOOR_LOG1P = 0.015
DEFAULT_MIN_DEVIATION_LOG1P = 0.05
DEFAULT_THRESHOLD = 3.0


def compute_short_term_impulse_signal(
    timestamps_ms: Any,
    values: Any,
    *,
    lookback_steps: int = DEFAULT_LOOKBACK_STEPS,
    minimum_history_steps: int = DEFAULT_MIN_HISTORY_STEPS,
    scale_floor_log1p: float = DEFAULT_SCALE_FLOOR_LOG1P,
    minimum_deviation_log1p: float = DEFAULT_MIN_DEVIATION_LOG1P,
    threshold: float = DEFAULT_THRESHOLD,
) -> dict[str, np.ndarray]:
    """Return causal local-impulse diagnostics aligned to input observations.

    A point is marked only when:
      * the current observation is exactly one 2-minute grid step after the
        previous observation;
      * at least ``minimum_history_steps`` prior consecutive step changes are
        available;
      * the current change is in the direction being classified (up/down);
      * its deviation from the prior rolling median step is at least the
        configured log-change floor; and
      * the robust local score reaches +/- ``threshold``.

    No current or future observation is used to estimate the local reference.
    Gaps reset the short-term history instead of comparing across missing data.
    """
    ts = np.asarray(timestamps_ms, dtype=np.int64)
    raw = np.asarray(values, dtype=np.float64)
    if ts.ndim != 1 or raw.ndim != 1 or ts.size != raw.size:
        raise ValueError("timestamps_ms and values must be one-dimensional arrays of equal length")
    if lookback_steps < 1:
        raise ValueError("lookback_steps must be positive")
    if not 1 <= minimum_history_steps <= lookback_steps:
        raise ValueError("minimum_history_steps must be between 1 and lookback_steps")
    if not np.isfinite(scale_floor_log1p) or scale_floor_log1p <= 0:
        raise ValueError("scale_floor_log1p must be finite and positive")
    if not np.isfinite(minimum_deviation_log1p) or minimum_deviation_log1p < 0:
        raise ValueError("minimum_deviation_log1p must be finite and non-negative")
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("threshold must be finite and positive")
    if ts.size and (np.any(np.diff(ts) <= 0) or np.any(raw <= -1) or not np.isfinite(raw).all()):
        raise ValueError("timestamps must increase strictly and values must be finite and greater than -1")

    n = int(ts.size)
    score = np.full(n, np.nan, dtype=np.float64)
    detected = np.zeros(n, dtype=bool)
    direction = np.full(n, "", dtype=object)
    step_log = np.full(n, np.nan, dtype=np.float64)
    reference_step = np.full(n, np.nan, dtype=np.float64)
    deviation = np.full(n, np.nan, dtype=np.float64)
    local_scale = np.full(n, np.nan, dtype=np.float64)

    if n < 2:
        return {
            "spike_score": score,
            "spike_detected": detected,
            "spike_direction": direction,
            "spike_step_log1p": step_log,
            "spike_reference_step_log1p": reference_step,
            "spike_deviation_log1p": deviation,
            "spike_scale_log1p": local_scale,
        }

    log_values = np.log1p(raw)
    prior_steps: deque[float] = deque(maxlen=lookback_steps)

    for index in range(1, n):
        if int(ts[index]) - int(ts[index - 1]) != GRID_INTERVAL_MS:
            prior_steps.clear()
            continue

        current_step = float(log_values[index] - log_values[index - 1])
        step_log[index] = current_step

        if len(prior_steps) >= minimum_history_steps:
            history = np.fromiter(prior_steps, dtype=np.float64, count=len(prior_steps))
            median_step = float(np.median(history))
            mad = float(np.median(np.abs(history - median_step)))
            scale = max(1.4826 * mad, scale_floor_log1p)
            delta = current_step - median_step
            impulse_score = delta / scale

            reference_step[index] = median_step
            deviation[index] = delta
            local_scale[index] = scale
            score[index] = impulse_score

            is_up = current_step > 0 and delta >= minimum_deviation_log1p and impulse_score >= threshold
            is_down = current_step < 0 and delta <= -minimum_deviation_log1p and impulse_score <= -threshold
            if is_up or is_down:
                detected[index] = True
                direction[index] = "UP" if is_up else "DOWN"

        # Add the current change only after scoring it, preserving strict
        # past-only behavior for every observation.
        prior_steps.append(current_step)

    return {
        "spike_score": score,
        "spike_detected": detected,
        "spike_direction": direction,
        "spike_step_log1p": step_log,
        "spike_reference_step_log1p": reference_step,
        "spike_deviation_log1p": deviation,
        "spike_scale_log1p": local_scale,
    }


# Backward-compatible public name used by existing Sessions integrations.
compute_session_spike_signal = compute_short_term_impulse_signal
