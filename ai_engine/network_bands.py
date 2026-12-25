"""Causal two-minute network monitor, independent of the optional batch worker.

Predict a slot before processing its measured value. Work on a dense *time*
index, leaving all missing measurements absent. Historical reconstruction uses
the currently available snapshot (including any subsequent backfills).
"""
from __future__ import annotations

import bisect
from collections import deque
from dataclasses import dataclass
import json
import math
from pathlib import Path
from statistics import median, NormalDist
import warnings

import numpy as np
import pandas as pd

from collector_v4.grid import STEP_MS, DAY_MS, PHASE_MS, canonical_rows_by_time

DAY = DAY_MS // STEP_MS
WEEK = 7 * DAY


@dataclass(frozen=True)
class Settings:
    history_weeks: int = 8
    minimum_weeks: int = 3
    target_coverage: float = 0.99
    calibration_days: int = 7
    minimum_half_width_pct: float = 1.5
    sustained_slots: int = 10
    forecast_slots: int = 10

    def __post_init__(self):
        counts = (self.minimum_weeks, self.history_weeks, self.calibration_days,
                  self.sustained_slots, self.forecast_slots)
        if (not all(type(v) is int for v in counts)
                or not 3 <= self.minimum_weeks <= self.history_weeks <= 12
                or not 1 <= self.calibration_days <= 14 or not 5 <= self.sustained_slots <= 60
                or not 1 <= self.forecast_slots <= 30 or not .90 <= self.target_coverage <= .999
                or not .05 <= self.minimum_half_width_pct <= 25):
            raise ValueError("Invalid monitor settings in config/monitor.json")

    @classmethod
    def load(cls, root: Path):
        return cls(**json.loads((root / "config/monitor.json").read_text(encoding="utf-8-sig")))


def history_start(end_ms: int, cfg: Settings) -> int:
    # Align the warm-up boundary to a day, independent of the displayed zoom.
    days = 7 * cfg.history_weeks + cfg.calibration_days + 16
    return end_ms // DAY_MS * DAY_MS + PHASE_MS - days * DAY_MS


def _weekly_profile(y: np.ndarray, cfg: Settings, start: int):
    """One observation per weekly recurrence. Never let one unusual week dominate.

    Every centered operation is shifted by at least a week before use. For the
    modern Tehran (+03:30) feed, a 5040-slot lag preserves local day and minute.
    """
    s = pd.Series(y)
    # Center is required. A missing value cannot be replaced by a neighbor.
    from ai_engine.weekly import grouping
    stamps = start + np.arange(len(y),dtype=np.int64)*STEP_MS
    ids=grouping(stamps)
    # Residual scatter of second differences within the same historical hour.
    noise = s.diff().diff().abs().rolling(31, center=True, min_periods=10).median() / 1.652
    weeks = range(1, cfg.history_weeks + 1)
    matching=np.stack([(ids>=0) & (ids==np.roll(ids,w*WEEK)) for w in weeks])
    samples = np.where(matching,np.stack([s.shift(w * WEEK).to_numpy() for w in weeks]),np.nan)
    count = np.isfinite(samples).sum(axis=0)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "All-NaN slice encountered", RuntimeWarning)
        center = np.nanmedian(samples, axis=0)
        recent = np.nanmedian(samples[:3], axis=0)
        historical_noise = np.nanmedian(np.where(np.isfinite(samples),np.stack([noise.shift(w*WEEK).to_numpy() for w in weeks]),np.nan),axis=0)
    # Two successive, similar Mondays can establish a new class schedule.
    # Retain the robust longer profile when only one Monday changes.
    a, b = samples[:2]
    pair = (a + b) / 2
    agrees = (np.abs(a - b) < .07) & (np.abs(pair - center) > .12)
    profile = np.where(agrees, pair, .75 * center + .25 * np.where(np.isfinite(recent), recent, center))
    profile[count < cfg.minimum_weeks] = np.nan
    historical_noise[count < cfg.minimum_weeks] = np.nan
    return profile, count, historical_noise


class _Scores:
    """Time-expiring signed forecast errors. Only past observations enter."""
    def __init__(self, cfg: Settings):
        self.days = cfg.calibration_days * DAY
        self.tail = (1 - cfg.target_coverage) / 2
        self.default = NormalDist().inv_cdf(1 - self.tail)
        self.sorted: list[float] = []
        self.times: deque[tuple[int, float]] = deque()

    def limits(self, i: int) -> tuple[float, float]:
        while self.times and self.times[0][0] < i - self.days:
            _, old = self.times.popleft()
            self.sorted.pop(bisect.bisect_left(self.sorted, old))
        n = len(self.sorted)
        if n < 200:
            return self.default, self.default
        k = max(0, int((n + 1) * self.tail) - 1)
        weight = min(1., n * self.tail / 8)
        def side(z):
            return max(1.3, min(4.5, (1 - weight) * self.default + weight * z))
        return side(-self.sorted[k]), side(self.sorted[-1-k])

    def add(self, i: int, score: float):
        # Ordinary band misses are evidence for recalibration. Gross shocks
        # must not immediately blow up the next prediction interval.
        if abs(score) <= 5:
            self.times.append((i, score))
            bisect.insort(self.sorted, score)


def _number(log_value):
    return math.expm1(max(0., min(700., float(log_value))))


def _point(t, center, low, high, weeks, *, state, mode, raw=None, value=None, step=0):
    return dict(t=int(t), raw=raw, value=value, mid=_number(center) if center is not None else None,
                lo=_number(center - low) if center is not None else None,
                hi=_number(center + high) if center is not None else None,
                weeks=int(weeks), state=state, mode=mode, step=step)


def _future(points, end, y, base, weeks, predicted, velocity, scales, clean, cfg):
    """Project from a fixed origin, with separate empirical error per horizon.

    For h>1 the historical backtest starts at each stored one-step prediction.
    The only later information used by that projection is the *prior weeks'*
    seasonal change. Missing or impulsive targets do not calibrate its width.
    """
    first = end + 1
    if not np.isfinite(predicted[first]):
        return
    origins = np.arange(max(1, first - cfg.calibration_days * DAY), first)
    half_lo, half_hi = scales[first]
    for h in range(1, cfg.forecast_slots + 1):
        j = end + h
        damping = sum(.78 ** k for k in range(1, h))
        def project(a, b):
            delta = np.where(np.isfinite(base[a]) & np.isfinite(base[b]), base[b] - base[a], 0.)
            return predicted[a] + delta + damping * velocity[a]
        center = float(project(first, j))
        if h > 1:
            a = origins[origins + h - 1 <= end]
            b = a + h - 1
            valid = np.isfinite(predicted[a]) & clean[b] & clean[a-1]
            errors = y[b[valid]] - project(a[valid], b[valid])
            if len(errors) >= 200:
                tail = (1 - cfg.target_coverage) / 2
                lower, upper = np.quantile(errors, [tail, 1 - tail])
                half_lo = max(half_lo, min(-float(lower), scales[first, 0] * math.sqrt(h)))
                half_hi = max(half_hi, min(float(upper), scales[first, 1] * math.sqrt(h)))
            else:
                half_lo, half_hi = scales[first] * math.sqrt(h)
        points.append(_point(points[-1]["t"] + STEP_MS,
                             center, half_lo, half_hi, weeks[j], state="forecast", mode="projection", step=h))


def analyse(rows: list[dict], end_ms: int, cfg: Settings, *, days: int = 7, forecast: bool = True) -> list[dict]:
    """Return historical points and a conditional ten-step forecast, in slot time."""
    if end_ms % STEP_MS != PHASE_MS or not 1 <= days <= 7:
        raise ValueError("Expected an odd-minute anchor and 1..7 output days")
    start = history_start(end_ms, cfg)
    end = (end_ms - start) // STEP_MS
    output_from = end - days * DAY + 1
    y = np.full(end + cfg.forecast_slots + 1, np.nan)
    native = {}
    for r in canonical_rows_by_time(rows, model_time=True):
        slot = int(r["timestamp_ms"])
        value = float(r["value"])
        if slot % STEP_MS != PHASE_MS or not start <= slot <= end_ms or not math.isfinite(value) or value < 0:
            continue
        i = (slot - start) // STEP_MS
        y[i] = math.log1p(value)
        native[i] = (int(r["source_timestamp_ms"]), value)
    if not native:
        return []
    base, weeks, historic_sigma = _weekly_profile(y, cfg, start)
    # Local volatility at t uses samples through t-1 only. Second differences
    # largely cancel predictable ramps in the morning and at midnight.
    recent_sigma = pd.Series(y).diff().diff().abs().shift(1).rolling(61, min_periods=12).median().to_numpy() / 1.652
    floor = math.log1p(cfg.minimum_half_width_pct / 100)
    scores = _Scores(cfg)
    predicted = np.full_like(y, np.nan)
    velocity = np.zeros_like(y)
    scales = np.zeros((len(y), 2))
    clean = np.zeros(len(y), dtype=bool)
    fast = slow = trend = uplift = 0.
    old_base = math.nan
    fast_error = slow_error = .02
    streak = []
    n = missing = 0
    event_until = -1
    result = []
    # Fixed start within each UTC day so polling a later slot does not move
    # the filter initialization through a different part of an event.
    begin = max(min(native), (end // DAY - cfg.calibration_days - 14) * DAY)
    for i in range(min(begin, output_from), end + 2):
        t = start + i * STEP_MS
        value = float(y[i])
        ref = float(base[i])
        weekly = math.isfinite(ref)
        if n and weekly and math.isfinite(old_base):
            fast += ref - old_base
            slow += ref - old_base
        old_base = ref
        ready = n >= 15 or weekly
        if not n and weekly:
            fast = slow = ref
        if not weekly and missing > 3:
            ready = False
        # A blend of fast and slow estimates of the current deviation from
        # the weekly curve. Weight follows each estimator's past absolute loss.
        weight = min(.94, max(.22, slow_error ** 2 / (fast_error ** 2 + slow_error ** 2 + 1e-12)))
        if not weekly:
            weight = max(.97, weight)
        center = max(0., weight * (fast + trend) + (1 - weight) * slow)
        rs, hs = float(recent_sigma[i]), float(historic_sigma[i])
        if not math.isfinite(rs):
            rs = hs if math.isfinite(hs) else .025
        sigma = .68 * rs + .32 * hs if math.isfinite(hs) else rs
        if not weekly:
            # The local level has less context during cold starts and gaps.
            sigma = max(.012, sigma * 1.35)
        sigma = max(floor / scores.default, sigma, .0001)
        qlo, qhi = scores.limits(i)
        widen = 1 + min(missing, 12) * .07
        low = max(floor, qlo * sigma) * widen
        high = max(floor, qhi * sigma) * widen
        if ready:
            predicted[i] = center
            velocity[i] = weight * trend
            scales[i] = low, high
        if i > end:
            break
        if i >= event_until:
            uplift = 0.
        state = "warmup"
        mode = "event" if uplift else ("weekly" if weekly else "local")
        if not math.isfinite(value):
            state = "missing"
            streak.clear()
            missing += 1
            trend = 0.
            if missing >= 15:
                n = 0
                uplift = 0.
        else:
            error = value - center
            if ready:
                state = "above" if error > high else "below" if error < -low else "inside"
            if uplift and state == "below" and abs(error + uplift) <= max(.075, 1.5 * low):
                # This slot was outside the event-level band. Keep that fact,
                # then immediately restore the original level for the next slot.
                fast -= uplift
                slow -= uplift
                uplift = trend = 0.
                mode = "restored"
                streak.clear()
            elif state in ("above", "below"):
                if streak and error * streak[-1] < 0:
                    streak.clear()
                streak.append(error)
                streak = streak[-cfg.sustained_slots:]
                trend *= .65
                # Allow small persistent errors to follow a normal ramp, even
                # with fewer than three weeks of references. Never chase a jump.
                if (len(streak) >= 2 or not weekly) and value > 0 and abs(error) < max(.065, min(.10, 4 * sigma)):
                    correction = min(abs(error), max(floor, 2 * sigma))
                    fast += math.copysign(.80 * correction, error)
                    slow += math.copysign(.25 * correction, error)
                    trend = max(-.025, min(.025, trend + math.copysign(.12 * correction, error)))
                elif len(streak) == cfg.sustained_slots:
                    shift = median(streak)
                    scatter = median(abs(x - shift) for x in streak)
                    # An extended zero or major outage must remain visible.
                    # A sustained smaller reduction can establish a new level.
                    stable = scatter <= max(.035, sigma * 2) and abs(error - shift) < max(.10, 3 * sigma)
                    if stable and shift > math.log(.30) and value > 0:
                        fast = slow = center + shift
                        if shift > 0:
                            uplift += shift
                            event_until = i + 180
                            mode = "adapting"
                        else:
                            uplift = 0.
                            mode = "adjusted"
                        trend = 0.
                        streak.clear()
            else:
                streak.clear()
                if not n or not ready and missing:
                    fast = slow = value
                    trend = 0.
                else:
                    fast_error = .965 * fast_error + .035 * abs(value - fast - trend)
                    slow_error = .965 * slow_error + .035 * abs(value - slow)
                    innovation = value - fast
                    trend = max(-.025, min(.025, .74 * trend + .10 * innovation if weekly
                                          else .82 * trend + .17 * innovation))
                    fast += (.62 if weekly else .79) * innovation
                    slow += .09 * (value - slow)
                clean[i] = ready
            if ready and mode not in ("restored", "adapting", "adjusted"):
                scores.add(i, error / sigma)
            if state in ("inside", "warmup") or mode in ("adapting", "adjusted"):
                n += 1
            missing = 0
        if i >= output_from:
            raw, actual = native.get(i, (None, None))
            result.append(_point(t, center if ready else None, low, high, weeks[i],
                                 state=state, mode=mode, raw=raw, value=actual))
    if forecast and end in native:
        _future(result, end, y, base, weeks, predicted, velocity, scales, clean, cfg)
    return result


def episodes(points: list[dict]) -> list[dict]:
    """Each contiguous excursion has one end reason. A gap is never recovery."""
    events = []
    active = None
    for p in points:
        side = p["state"]
        if side == "forecast":
            break
        if active and (side != active["side"] or p["t"] != active["last"] + STEP_MS):
            contiguous = p["t"] == active["last"] + STEP_MS
            if side == "inside" and contiguous:
                active.update(end="returned", returned=p["t"])
            elif side in ("above", "below") and contiguous:
                active.update(end="switched")
            else:
                active.update(end="gap")
            active = None
        if side not in ("above", "below"):
            continue
        if active is None:
            active = dict(start=p["t"], side=side, count=0, end="open", returned=None,
                          peak=0., peak_t=p["t"], kind="excursion")
            events.append(active)
        active["last"] = p["t"]
        active["count"] += 1
        bound = p["hi"] if side == "above" else p["lo"]
        excess = abs(p["value"] - bound)
        if excess >= active["peak"]:
            active.update(peak=excess, peak_t=p["t"])
        if p["mode"] == "adapting":
            active["kind"] = "sustained"
        elif p["mode"] == "restored":
            active["kind"] = "restored"
    return events


def metrics(points: list[dict]) -> dict:
    """All paired samples count, including shocks. Compare like-for-like origins."""
    scored = [p for p in points if p["state"] in ("above", "below", "inside")]
    outside = sum(p["state"] != "inside" for p in scored)
    n = len(scored)
    pairs = [(a, b) for a, b in zip(points, points[1:])
             if a["value"] is not None and b["value"] is not None and b["mid"] is not None
             and b["t"] - a["t"] == STEP_MS]
    total = sum(b["value"] for a, b in pairs)
    error = sum(abs(b["value"] - b["mid"]) for a, b in pairs)
    naive = sum(abs(b["value"] - a["value"]) for a, b in pairs)
    mass = sum(p["value"] for p in scored)
    return dict(scored=n, outside=outside, coverage=100 * (n - outside) / n if n else None,
                missing=sum(p["state"] == "missing" for p in points),
                paired=len(pairs), wape=100 * error / total if total else None,
                naive_wape=100 * naive / total if total else None,
                width_pct=100 * sum(p["hi"] - p["lo"] for p in scored) / mass if mass else None)
