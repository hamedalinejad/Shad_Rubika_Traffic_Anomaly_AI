"""Exact Tehran slots for lags; bounded phase alignment for weekly trajectories."""
from datetime import datetime
from functools import lru_cache
from zoneinfo import ZoneInfo
from dataclasses import dataclass
from math import exp, nan, isfinite
from statistics import median
from collector_v4.grid import DAY_MS, STEP_MS as STEP
from ai_engine.feature_schema import WEEKLY_LOOKBACK as WEEKS

TEHRAN = ZoneInfo("Asia/Tehran")
WEEK = 7 * DAY_MS
REVISION = "weekly-scaled-shape-v5"
WEIGHTS = (.30, .24, .18, .13, .09, .06)


@lru_cache(maxsize=180000)
def slot(ts):
    local = datetime.fromtimestamp(ts / 1000, TEHRAN)
    return local.weekday(), local.hour * 60 + local.minute


def weekly_values(values, t):
    key = slot(t)
    for i in range(1, WEEKS + 1):
        previous = t - i * WEEK
        yield values.get(previous) if slot(previous) == key else None


@dataclass(frozen=True, slots=True)
class Pattern:
    expected: float = nan  # log1p, for the requested target
    growth: tuple = (nan, nan, nan, nan)
    agreement: float = 0.
    similarity: float = 0.
    confidence: float = 0.
    scale: float = nan
    matches: int = 0
    spread: float = 0.
    moves: tuple[float, ...] = ()
    scaled_last: float = nan
    valid_weeks: int = 0
    source: str = "unavailable"
    # Per-week rejection reasons when historical prefix matching fails (bug 5 diagnostics).
    rejected_weeks: tuple = ()


def _robust_mean(pairs):
    if not pairs:
        return nan
    center = median(x for x, _ in pairs)
    radius = max(.012, 2.5 * median(abs(x-center) for x, _ in pairs))
    return sum(w*max(center-radius, min(center+radius, x)) for x, w in pairs) / sum(w for _, w in pairs)


def _alignment(raw, recent, anchor, shift):
    offsets = [(t, x-raw[t-shift]) for t, x in recent if t-shift in raw]
    level = [x for t, x in offsets if t > anchor-10*STEP]
    if len(level) < 6:
        return None
    scale = median(level)
    if abs(scale) > 2.3:
        return None
    mismatch = sum(min(.25, abs(x-scale)) for _, x in offsets)/len(offsets)
    return scale, exp(-mismatch/.055), len(offsets)/16


def historical_pattern(raw, origin, target, cutoff, *, match_prefix=False):
    """Unscaled evidence independent of the current level and the entire shock.

    Never infer a scale from the suspect samples themselves. Require a quorum
    even for a fallback, and do not claim a shape match without a recent prefix.
    rejected_weeks records why each candidate week was skipped (bug 5).
    """
    cutoff = min(origin, cutoff)
    estimates = []
    growth = [[] for _ in range(4)]
    rejected = []
    for week, weight in enumerate(WEIGHTS, 1):
        start = origin-week*WEEK
        past = target-week*WEEK
        if past > cutoff:
            rejected.append((week, "past_after_cutoff"))
            continue
        if past not in raw:
            rejected.append((week, "missing_target_slot"))
            continue
        if slot(past) != slot(target):
            rejected.append((week, "slot_mismatch"))
            continue
        if match_prefix:
            shift = week*WEEK
            prefix = range(cutoff-6*STEP, cutoff+STEP, STEP)
            agrees = [t in raw and t-shift in raw and raw[t] > 0 and raw[t-shift] > 0
                      and abs(raw[t]-raw[t-shift]) <= .10 for t in prefix]
            agree_n = sum(agrees)
            if agree_n < 5:
                rejected.append((week, f"prefix_agrees_{agree_n}_lt_5"))
                continue
            if not all(agrees[-2:]):
                rejected.append((week, "prefix_last_two_disagree"))
                continue
        estimates.append((raw[past], weight))
        if start in raw:
            for dest, h in zip(growth, (5, 10, 15, 30)):
                stop = start+h*STEP
                if stop <= cutoff and stop in raw:
                    dest.append((raw[stop]-raw[start], weight))
    n = len(estimates)
    rejected_t = tuple(rejected)
    if n < 3:
        return Pattern(valid_weeks=n, rejected_weeks=rejected_t)
    center = median(v for v, _ in estimates)
    spread = median(abs(v-center) for v, _ in estimates)
    matches = sum(abs(v-center) <= .12 for v, _ in estimates)
    confidence = min(.55, (.5+.5*matches/n)*exp(-spread/.24)) if matches >= 3 and spread <= .12 else .25
    return Pattern(expected=center, growth=tuple(_robust_mean(g) for g in growth),
                   confidence=confidence, matches=matches, spread=spread,
                   valid_weeks=n, source="historical_median", rejected_weeks=rejected_t)


def recurring_level(raw, end, cutoff):
    """Check a moving, unscaled half hour against distinct pre-event weeks.

    Two weeks may follow today's level even if a dispersed six-week median
    has little meaning. Neither a flat line nor a rescaled outage qualifies.
    """
    times = range(end-15*STEP, end+STEP, STEP)
    if any(t not in raw for t in times):
        return False
    recent = [raw[t] for t in times]
    movement = median(recent[-3:])-median(recent[:3])
    if min(recent) <= 0 or abs(movement) < .015:
        return False
    votes = 0
    for week in range(1, WEEKS+1):
        shift = week*WEEK
        if end-shift > cutoff or slot(end-shift) != slot(end):
            continue
        past = [raw.get(t-shift) for t in times]
        if any(v is None for v in past):
            continue
        old_move = median(past[-3:])-median(past[:3])
        if movement*old_move <= 0 or abs(movement-old_move) > .04:
            continue
        errors = [abs(x-y) for x,y in zip(recent,past)]
        if (sum(e <= .065 for e in errors) >= 13 and median(errors) <= .04
                and errors[-1] <= .05 and max(errors[-3:]) <= .08):
            votes += 1
            if votes >= 2:
                return True
    return False


def pattern(raw, origin, target, *, anchor=None, excluded=()):
    """Compare past curves only. Freeze today's 20-minute level before a shock.

    raw contains log1p observations, possibly the complete training series.
    Every historical lookup is bounded by the forecast origin.
    """
    anchor = origin if anchor is None else min(origin, anchor)
    if not origin < target <= origin + 30*STEP or anchor not in raw:
        return Pattern()
    recent = []
    for i in range(16):
        t = anchor-i*STEP
        if t not in raw:
            break
        if t not in excluded:
            recent.append((t, raw[t]))
    estimates, scales, shapes, qualities, moves = [], [], [], [], []
    growth = [[] for _ in range(4)]
    last = nan
    for week, base_weight in enumerate(WEIGHTS, 1):
        shift = week*WEEK
        past = target-shift
        if past > anchor or slot(past) != slot(target):
            continue
        exact = _alignment(raw, recent, anchor, shift)
        if week == 1 and exact and past in raw:
            last = max(0., raw[past]+exact[0])
        best = exact if past in raw else None
        best_shift = shift
        if best is None or best[1] < .80:
            for offset in (-5, -2, 2, 5):
                candidate = shift-offset*STEP
                if target-candidate > anchor or target-candidate not in raw:
                    continue
                aligned = _alignment(raw, recent, anchor, candidate)
                if not aligned:
                    continue
                scale, similarity, quality = aligned
                similarity *= exp(-.035*abs(offset))
                if best is None or similarity*quality > best[1]*best[2]:
                    best, best_shift = (scale, similarity, quality), candidate
        if best is None:
            continue
        shift = best_shift
        scale, similarity, quality = best
        weight = base_weight * similarity * quality
        expected = max(0., raw[target-shift]+scale)
        estimates.append((expected, weight))
        moves.append(expected-raw[anchor])
        scales.append((scale, weight))
        shapes.append(similarity)
        qualities.append(quality)
        start = origin-shift
        if start in raw:
            for dest, h in zip(growth, (5, 10, 15, 30)):
                stop = start+h*STEP
                if stop <= anchor and stop in raw:
                    dest.append((raw[stop]-raw[start], weight))
    n = len(estimates)
    if not n:
        return Pattern()
    expected = _robust_mean(estimates)
    spread = median(abs(v-expected) for v, _ in estimates)
    changes = tuple(_robust_mean(g) for g in growth)
    directions = [x for x, _ in growth[1]]
    direction = changes[1]
    if not isfinite(direction):
        directions, direction = moves, median(moves)
    def sign(x):
        return 0 if abs(x) < .008 else (1 if x > 0 else -1)
    agreement = sum(sign(x) == sign(direction) for x in directions)/n
    shape = sum(shapes)/n
    consistency = exp(-spread/.055)
    confidence = .35*shape + .25*agreement + .20*consistency + .20*sum(qualities)/n
    matches = sum(s >= .45 and abs(x-expected) <= max(.035, min(.085, 2*spread))
                  for s, (x, _) in zip(shapes, estimates))
    confidence = min(confidence, .35 if matches < 2 else .72 if matches == 2 else 1.)
    return Pattern(expected, changes, agreement, shape, confidence, exp(_robust_mean(scales)),
                   matches, spread, tuple(moves), last, n, "scaled_shape")


def grouping(timestamps):
    """IDs preserve local weekday and wall-clock minute, even across clock changes."""
    import numpy as np
    def code(t):
        weekday, minute = slot(int(t))
        return weekday * 1440 + minute
    return np.fromiter((code(t) for t in timestamps), dtype=np.int32, count=len(timestamps))
