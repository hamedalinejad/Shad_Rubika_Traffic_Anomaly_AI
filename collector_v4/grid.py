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


def canonical_rows_by_time(rows: list[dict], *, model_time: bool = False) -> list[dict]:
    """Pick the latest native measurement, even if input is out of order."""
    selected = {}
    for row in rows:
        ts = int(row["timestamp_ms"])
        slot = int(row.get("baseline_slot_timestamp_ms") or canonical_slot(ts)[0])
        if slot not in selected or ts >= int(selected[slot]["timestamp_ms"]):
            selected[slot] = row
    if model_time:
        return [{**r, "source_timestamp_ms": r["timestamp_ms"], "timestamp_ms": slot}
                for slot, r in sorted(selected.items())]
    return [r for _, r in sorted(selected.items())]


def timing(graph: dict) -> tuple[int, int]:
    return (int(graph.get("expected_source_lag_seconds", LAG_SECONDS)),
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
