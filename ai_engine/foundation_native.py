"""Sparse, clock-aligned Foundation inputs. No interpolation or repeated labels."""
from bisect import bisect_left

import torch

from ai_engine.foundation import CONTEXT, H
from collector_v4.grid import DAY_MS, STEP_MS as STEP


def sampling_revision(gap):
    return f"masked-bins-v1:{gap}" if gap else None


def _select(origins, latest, gap):
    """Disjoint target intervals, with recent and same-time weekly coverage."""
    if not origins:
        return [], 0
    weekly = set()
    for week in range(1, 7):
        anchor = latest - week * 7 * DAY_MS
        pos = bisect_left(origins, anchor)
        nearest = min(origins[max(0, pos-1):pos+1], key=lambda t: abs(t-anchor))
        if abs(nearest-anchor) <= gap * 1000:
            weekly.add(nearest)
    pool = []
    for t in reversed(origins):
        if pool and pool[-1]-t < H*STEP:
            continue
        if t not in weekly and any(abs(t-w) < H*STEP for w in weekly):
            continue
        pool.append(t)
    if len(pool) < 16:
        return [], 0
    count = min(160, len(pool), max(16, 3*int(len(pool)**.5)))
    reserve = min(36, max(8, count//4))
    chosen = weekly.union(pool[:reserve + min(count//5, count-reserve-len(weekly))])
    other = [t for t in pool if t not in chosen]
    n = count-len(chosen)
    if n:
        chosen.update(other[i] for i in torch.linspace(0, len(other)-1, n).round().long().tolist())
    return sorted(chosen), reserve


def prepare_native(t, y, clean, guard, gap):
    """Use real closed origins; each blank two-minute bin stays masked.

    Search only the selected windows, so a large outage cannot allocate a
    dense tensor proportional to the distance between two observations.
    """
    stamps = t.tolist()
    latest = stamps[-1]
    segments = torch.zeros_like(t)
    if guard.interruptions:
        segments = torch.searchsorted(torch.tensor(guard.interruptions), t, right=True)
    valid = torch.isfinite(y) & (y >= 0) & torch.isfinite(clean)
    if not valid[-1]:
        raise ValueError("Invalid latest native observation")

    def gather(origins, offsets, values):
        slots = origins[:, None] + offsets * STEP
        pos = torch.searchsorted(t, slots).clamp_max(len(t)-1)
        segment = segments[torch.searchsorted(t, origins)]
        measured = (t[pos] == slots) & valid[pos] & (segments[pos] == segment[:, None])
        return values[pos].masked_fill(~measured, torch.nan)

    past = torch.arange(1-CONTEXT, 1)
    live = gather(t[-1:], past, clean)
    # A short warm-up after a real outage, independent of nominal slot density.
    minimum = 8
    if live.isfinite().sum() < minimum:
        raise ValueError(f"Waiting for {minimum} observed bins since the last outage")
    # Only consider completed ten-step windows. Adjacent observed bins are
    # optional: e.g. a window with targets at +4 and +8 minutes is usable.
    eligible = valid.clone()
    eligible[:minimum-1] = False
    eligible[minimum-1:] &= (segments[minimum-1:] == segments[:len(t)-minimum+1])
    eligible[minimum-1:] &= (t[minimum-1:]-t[:len(t)-minimum+1] < CONTEXT*STEP)
    eligible &= t + H*STEP <= latest
    eligible[:-1] &= (segments[:-1] == segments[1:]) & (t[1:]-t[:-1] <= H*STEP)
    selected, reserve = _select(t[eligible].tolist(), latest, gap)
    if not selected:
        return latest, live, None
    origins = torch.tensor(selected, dtype=t.dtype)
    inputs = gather(origins, past, clean)
    targets = gather(origins, torch.arange(1, H+1), y)
    train_n = len(selected)-reserve
    stop_n = min(16, max(2, train_n//6))
    fit_end = train_n-stop_n
    weights = torch.zeros_like(targets)
    # No label confirmed in a later partition can influence an earlier one.
    for start, end in ((0, fit_end), (fit_end, train_n), (train_n, len(selected))):
        cutoff = selected[end-1] + H*STEP
        for i in range(start, end):
            for j in range(H):
                stamp = selected[i]+(j+1)*STEP
                label = guard.label(stamp, cutoff)
                if label not in ("NORMAL", "EXPECTED_TREND", "RECOVERY", "SUSTAINED_CHANGE"):
                    continue
                if stamp in guard.blocked and label != "EXPECTED_TREND":
                    continue
                weights[i, j] = guard.weight(stamp, cutoff)
    targets.masked_fill_(weights == 0, torch.nan)
    usable = targets.isfinite().any(1)
    if (usable[:fit_end].sum() < 4 or usable[fit_end:train_n].sum() < 2
            or usable[train_n:].sum() < 8):
        return latest, live, None
    # Preserve the original fit/early-stop boundary even when some windows
    # have no usable labels. The trainer skips those rows inside each split.
    samples = torch.cat((inputs, targets), dim=1)
    return latest, live, (samples, origins+STEP, reserve, weights)
