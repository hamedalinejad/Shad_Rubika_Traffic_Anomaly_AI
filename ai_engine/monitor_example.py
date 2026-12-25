"""Repeatable fictional traffic for offline model checks and the isolated demo."""
from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
from collector_v4.grid import STEP_MS, DAY_MS

EXAMPLE_END = int(datetime(2026, 12, 21, 11, 59, tzinfo=ZoneInfo("Asia/Tehran")).timestamp() * 1000)


def generate(series_id: str, *, end=EXAMPLE_END, days=84, shocks=True):
    traffic = series_id.endswith("TRAFFIC")
    rng = np.random.default_rng(2407 if traffic else 725)
    slots = np.arange(end - days * DAY_MS + STEP_MS, end + 1, STEP_MS)
    local = slots + 210 * 60_000
    weekday = (local // DAY_MS + 3) % 7
    hour = local % DAY_MS / 3_600_000
    # Night trough at 06:00, high load in the evening, different Fridays,
    # recurring Monday 06:00–10:00 online course, and long-term growth.
    shape = .36 + .58 * np.where(hour < 6, .5 + .5 * np.cos(hour * np.pi / 6),
                                  .5 - .5 * np.cos((hour - 6) * np.pi / 18))
    shape *= np.where(weekday == 4, .78, 1.)
    course = (weekday == 0) & (hour >= 6) & (hour < 10)
    shape *= np.where(course, 1.68 if traffic else 1.55, 1.)
    shape *= np.linspace(.90, 1., len(slots))
    eps = rng.normal(0., .011 if traffic else .007, len(slots))
    eps[1:] += .42 * eps[:-1]
    shape *= np.exp(eps)
    values = shape * (96e9 if traffic else 5.2e6)
    # Timeline specified relative to observation time, not arrival time.
    age = (end - slots) // STEP_MS
    missing = np.zeros(len(slots), dtype=bool)
    if shocks:
        values[(age >= 170) & (age < 230)] *= 1.42        # two hours
        values[(age >= 82) & (age < 86)] *= 1.72 if traffic else 1.39
        values[(age >= 34) & (age < 37)] *= .67 if traffic else .58
        if not traffic:
            missing = (age >= 58) & (age <= 59)
            values[age <= 2] *= 1.40
    jitter = rng.integers(10, 61, len(slots)) * 1000
    return [dict(timestamp_ms=int(t + j), value=round(float(v)))
            for t, j, v, gap in zip(slots, jitter, values, missing) if not gap]
