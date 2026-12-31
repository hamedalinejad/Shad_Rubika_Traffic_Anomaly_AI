"""Timing contract for both Shad/Rubika feeds. Milliseconds throughout."""
from __future__ import annotations

STEP_MS = 120_000
PHASE_MS = 60_000
TOLERANCE_MS = STEP_MS // 2
LAG_SECONDS = 300
DAY_MS = 86_400_000


def canonical_slot(timestamp_ms: int) -> tuple[int, int]:
    """Nearest odd minute. An exact +60 seconds belongs to the older slot."""
    ts = int(timestamp_ms)
    delta = (ts - PHASE_MS) % STEP_MS
    if delta > TOLERANCE_MS:
        delta -= STEP_MS
    return ts - delta, abs(delta)


def due_slot(now_ms: int, lag_seconds: int = LAG_SECONDS) -> int:
    """Last slot nominally available. Do not round into the next slot."""
    t = int(now_ms) - int(lag_seconds) * 1000
    return t - (t - PHASE_MS) % STEP_MS


def next_poll(now_ms: int, lag_seconds: int, offsets: list[int], min_wait_ms: int) -> tuple[int, int]:
    """(scheduled time, retry index), locked to the source clock after overruns."""
    first = int(now_ms) + min_wait_ms
    start = due_slot(first, lag_seconds) + lag_seconds * 1000
    for i, seconds in enumerate(offsets):
        when = start + seconds * 1000
        if when >= first:
            return when, i
    return start + STEP_MS + offsets[0] * 1000, 0


def interval_end(timestamp_ms):
    ts = int(timestamp_ms)
    return ts + (PHASE_MS - ts) % STEP_MS


def model_slot(timestamp_ms, graph):
    """Irregular observations belong to the interval ending at or after their source time."""
    if graph.get("max_sample_gap_seconds"):
        return interval_end(timestamp_ms)
    return canonical_slot(timestamp_ms)[0]


def canonical_rows_by_time(rows: list[dict], *, model_time: bool = False) -> list[dict]:
    """Pick the latest native measurement, even if input is out of order."""
    selected = {}
    first = {}
    for row in rows:
        ts = int(row["timestamp_ms"])
        slot = int(row.get("baseline_slot_timestamp_ms") or canonical_slot(ts)[0])
        if model_time and row.get("max_sample_gap_seconds"):
            first[slot] = min(first.get(slot, ts), ts)
        if slot not in selected or ts >= int(selected[slot]["timestamp_ms"]):
            selected[slot] = row
    if model_time:
        return [{**r, "source_timestamp_ms": r["timestamp_ms"], "timestamp_ms": slot,
                 **({"first_source_timestamp_ms": first[slot]} if slot in first else {})}
                for slot, r in sorted(selected.items())]
    return [r for _, r in sorted(selected.items())]


def timing(graph: dict) -> tuple[int, int]:
    # Existing freshness already allows one normal sampling interval.
    extra = max(0, int(graph.get("max_sample_gap_seconds", 0)) - STEP_MS//1000)
    return (int(graph.get("expected_source_lag_seconds", LAG_SECONDS)) + extra,
            int(graph.get("arrival_grace_seconds", 60)))


def freshness(slot_ms: int | None, now_ms: int, lag_seconds=LAG_SECONDS, grace_seconds=60) -> str:
    """Lag is a delivery deadline, never a lower bound on observation age."""
    if slot_ms is None:
        return "missing"
    if slot_ms > now_ms:
        return "future_invalid"
    due = due_slot(now_ms, lag_seconds)
    if slot_ms > due:
        return "early_valid"
    if slot_ms == due:
        return "fresh"
    pending = now_ms <= due + (lag_seconds + grace_seconds) * 1000
    return "waiting" if pending and slot_ms == due - STEP_MS else "stale"


def is_current(slot_ms: int | None, now_ms: int, lag_seconds=LAG_SECONDS, grace_seconds=60) -> bool:
    return freshness(slot_ms, now_ms, lag_seconds, grace_seconds) in ("early_valid", "fresh", "waiting")


def live_rows(rows, now_ms):
    """Reject future native timestamps before choosing the winner for each slot."""
    observed = [r for r in rows if int(r["timestamp_ms"]) <= now_ms]
    return [r for r in canonical_rows_by_time(observed, model_time=True)
            if r["timestamp_ms"] <= now_ms]


SHORT_EVENT_SLOTS = 15


def source_breaks(rows, max_gap_seconds):
    """Identify discontinuities before resampling, including across multi-sample bins."""
    if not max_gap_seconds:
        return set()
    breaks = set()
    previous = None
    for row in rows:
        stamp = int(row["timestamp_ms"])
        last = int(row.get("source_timestamp_ms", stamp))
        first = int(row.get("first_source_timestamp_ms", last))
        if previous is not None and first - previous > max_gap_seconds*1000:
            breaks.add(stamp)
        previous = last
    return breaks


def feature_grid(times, max_gap_seconds, breaks=()):
    """Return grid timestamps and indices into observed values, for inputs only.

    Hold the preceding input for at most the graph's tolerance. A longer
    outage breaks the window. Never extend the latest observation into the
    future or use the next observation to estimate a missing value.
    """
    slots, indices = [], []
    bound = int(max_gap_seconds) * 1000
    for i, stamp in enumerate(times):
        stamp = int(stamp)
        if slots:
            previous = slots[-1]
            if stamp <= previous or (stamp-previous) % STEP_MS:
                raise ValueError("Expected strictly ordered two-minute model slots")
            stop = previous if stamp in breaks else min(stamp, previous+bound+1)
            for slot in range(previous+STEP_MS, stop, STEP_MS):
                slots.append(slot)
                indices.append(i-1)
        slots.append(stamp)
        indices.append(i)
    return slots, indices


def feature_window_ready(times, max_gap_seconds=0, breaks=()):
    tail = times[-61:]
    if max_gap_seconds:
        tail = feature_grid(tail, max_gap_seconds, breaks)[0][-61:]
    return (len(tail) == 61 and tail[-1]-tail[0] == 60*STEP_MS
            and not any(t in breaks for t in tail[1:]))
