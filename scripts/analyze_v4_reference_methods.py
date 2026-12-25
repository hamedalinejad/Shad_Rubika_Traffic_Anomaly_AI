#!/usr/bin/env python3
"""Read-only comparison of Formula V3 weekly reference-window methods.

Uses only the Python standard library. Reads Collector V4 Hot/Cold SQLite files
in read-only mode; it never creates, updates, or deletes database records.
"""
from __future__ import annotations

import argparse
import math
import os
import sqlite3
import time
import statistics
import sys
from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
GRID_MS = 120_000
PHASE_MS = 60_000
WEEK_MS = 7 * 24 * 60 * 60 * 1000
EXCLUDED = {"stale", "future_timestamp", "conflict", "interpolated", "invalid"}
TEHRAN = ZoneInfo("Asia/Tehran")


def canonical_slot(ts: int) -> int:
    remainder = (int(ts) - PHASE_MS) % GRID_MS
    signed_offset = remainder if remainder <= GRID_MS // 2 else remainder - GRID_MS
    return int(ts) - signed_offset


@contextmanager
def snapshot_lock(lock_path: Path, timeout: float = 60.0):
    """Use the Collector V4 per-graph snapshot lock while reading Hot + Cold."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    handle = open(lock_path, "a+b")
    locked = False
    deadline = time.monotonic() + timeout
    try:
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            while not locked:
                handle.seek(0)
                try:
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                    locked = True
                except OSError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"Collector snapshot lock busy: {lock_path}")
                    time.sleep(0.1)
        else:
            import fcntl
            while not locked:
                try:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    locked = True
                except OSError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"Collector snapshot lock busy: {lock_path}")
                    time.sleep(0.1)
        yield
    finally:
        if locked:
            if os.name == "nt":
                import msvcrt
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()


def read_store(path: Path) -> list[tuple[int, float, str]]:
    if not path.is_file():
        return []
    uri = path.resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=30)
    conn.execute("PRAGMA query_only=ON")
    try:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(raw_points)")}
        required = {"timestamp_ms", "value", "grid_status"}
        if not required.issubset(cols):
            raise RuntimeError(f"{path}: raw_points schema lacks {sorted(required - cols)}")
        rows = conn.execute(
            "SELECT timestamp_ms,value,grid_status FROM raw_points ORDER BY timestamp_ms"
        ).fetchall()
        out = []
        for ts, value, quality in rows:
            quality = str(quality or "unknown").strip().casefold()
            try:
                value = float(value)
                ts = int(ts)
            except (TypeError, ValueError, OverflowError):
                continue
            if ts > 0 and math.isfinite(value) and value >= 0 and quality not in EXCLUDED:
                out.append((ts, value, quality))
        return out
    finally:
        conn.close()


def load_series(root: Path, graph_id: str) -> tuple[dict[int, float], dict]:
    base = root / "data" / "graphs" / graph_id
    hot = base / "hot" / f"{graph_id}_hot.sqlite"
    cold = base / "cold" / f"{graph_id}_cold.sqlite"
    merged: dict[int, tuple[float, str]] = {}
    conflicts = set()
    counts = {"hot": 0, "cold": 0, "excluded_conflicts": 0}
    with snapshot_lock(base / ".snapshot.lock"):
        for label, path in (("hot", hot), ("cold", cold)):
            rows = read_store(path)
            counts[label] = len(rows)
            for ts, value, quality in rows:
                old = merged.get(ts)
                if old is None:
                    merged[ts] = (value, quality)
                elif not math.isclose(old[0], value, rel_tol=1e-12, abs_tol=0.0):
                    conflicts.add(ts)
            if path.is_file():
                conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=30)
                try:
                    has_conflicts = conn.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='conflicts'"
                    ).fetchone()
                    if has_conflicts:
                        conflicts.update(int(row[0]) for row in conn.execute(
                            "SELECT DISTINCT timestamp_ms FROM conflicts"
                        ))
                finally:
                    conn.close()
    if conflicts:
        counts["excluded_conflicts"] = len(conflicts)
        for ts in conflicts:
            merged.pop(ts, None)

    # Map source timestamps to the project's canonical 2-minute phase.
    # Multiple observations mapping to one slot are combined by median.
    buckets: dict[int, list[float]] = defaultdict(list)
    for ts, (value, _) in merged.items():
        buckets[canonical_slot(ts)].append(value)
    slots = {s: statistics.median(v) for s, v in buckets.items() if v}
    counts["unique_slots"] = len(slots)
    counts["first_slot"] = min(slots) if slots else None
    counts["last_slot"] = max(slots) if slots else None
    return slots, counts


def med(values):
    return statistics.median(values) if values else math.nan


def mad(values, center=None):
    if not values:
        return math.nan
    center = med(values) if center is None else center
    return med([abs(v - center) for v in values])


def weighted_median(items):
    items = sorted((v, w) for v, w in items if math.isfinite(v) and w > 0)
    if not items:
        return math.nan
    total = sum(w for _, w in items)
    acc = 0.0
    for value, weight in items:
        acc += weight
        if acc >= total / 2:
            return value
    return items[-1][0]


def trim_mean(values, proportion=0.10):
    vals = sorted(values)
    if not vals:
        return math.nan
    k = int(len(vals) * proportion)
    core = vals[k:len(vals)-k] if len(vals) - 2*k > 0 else vals
    return statistics.fmean(core)


def references(slots, target):
    weeks = []
    for week in range(1, 7):
        vals = []
        for offset in range(-3, 4):
            value = slots.get(target - week * WEEK_MS + offset * GRID_MS)
            if value is not None:
                vals.append((offset, math.log1p(value)))
        weeks.append(vals)
    pooled = [v for group in weeks for _, v in group]
    exact = [
        math.log1p(slots[target - week * WEEK_MS])
        for week in range(1, 7)
        if target - week * WEEK_MS in slots
    ]
    return weeks, pooled, exact


def make_methods(weeks, pooled, exact, floor):
    # All calculations are in log1p space, matching Formula V3.
    centers = {}
    centers["POOL3"] = med(pooled)
    centers["EXACT"] = med(exact)
    centers["WEEK_MED"] = med([med([v for _, v in w]) for w in weeks if w])
    # Exact slot weight 1, +/-1 weight 1/2, +/-2 weight 1/4, +/-3 weight 1/8.
    weighted = [(v, 1.0 / (2 ** abs(offset))) for w in weeks for offset, v in w]
    centers["WEIGHTED"] = weighted_median(weighted)
    centers["LOCAL1"] = med([v for w in weeks for offset, v in w if abs(offset) <= 1])
    centers["LOCAL2"] = med([v for w in weeks for offset, v in w if abs(offset) <= 2])
    centers["TRIM10"] = trim_mean(pooled)

    scales = {}
    for name, center in centers.items():
        if math.isfinite(center):
            source = exact if name == "EXACT" else pooled
            scales[name] = max(1.4826 * mad(source, center), floor) if source else math.nan
        else:
            scales[name] = math.nan
    # Crossed center/scale tests isolate whether the problem is the center or spread.
    # Crossed scale is recomputed around the paired center, not its own center.
    pool_scale_at_exact = max(1.4826 * mad(pooled, centers["EXACT"]), floor) if pooled and math.isfinite(centers["EXACT"]) else math.nan
    exact_scale_at_exact = max(1.4826 * mad(exact, centers["EXACT"]), floor) if exact else math.nan
    scales["POOL_MAD"] = pool_scale_at_exact
    scales["EXACT_MAD"] = exact_scale_at_exact
    scales["WEEK_MAD"] = max(
        1.4826 * mad([med([v for _, v in w]) for w in weeks if w]), floor
    ) if any(weeks) else math.nan
    return centers, scales


def choose_samples(slots, recent_n=24, spread_n=18, volatile_n=10):
    ordered = sorted(slots)
    if not ordered:
        return {}
    latest = ordered[-1]
    recent = ordered[-recent_n:]
    lower30 = latest - 30 * 86_400_000
    last30 = [s for s in ordered if s >= lower30]
    if len(last30) > spread_n:
        spread = [last30[round(i * (len(last30)-1) / (spread_n-1))] for i in range(spread_n)]
    else:
        spread = last30
    lower60 = latest - 60 * 86_400_000
    last60 = [s for s in ordered if s >= lower60]
    if len(last60) > spread_n:
        spread60 = [last60[round(i * (len(last60)-1) / (spread_n-1))] for i in range(spread_n)]
    else:
        spread60 = last60
    changes = []
    for a, b in zip(ordered, ordered[1:]):
        if b - a == GRID_MS and a >= lower30:
            changes.append((abs(math.log1p(slots[b]) - math.log1p(slots[a])), b))
    volatile = [s for _, s in sorted(changes, reverse=True)[:volatile_n]]
    return {
        "RECENT": sorted(set(recent)),
        "SPREAD30D": sorted(set(spread)),
        "SPREAD60D": sorted(set(spread60)),
        "VOLATILE30D": sorted(set(volatile)),
    }


def pct(values, q):
    if not values:
        return math.nan
    return statistics.quantiles(values, n=100, method="inclusive")[q-1] if len(values) > 1 else values[0]


def fmt(x, digits=3):
    return "NA" if not math.isfinite(x) else f"{x:.{digits}f}"


def run_series(series_name, graph_id, root, floor, min_refs):
    slots, dbinfo = load_series(root, graph_id)
    if not slots:
        print(f"\n[{series_name}] NO DATA | expected: {root / 'data' / 'graphs' / graph_id}")
        return
    groups = choose_samples(slots)
    print(f"\n[{series_name}] slots={len(slots):,} | range={datetime.fromtimestamp(min(slots)/1000, TEHRAN):%Y-%m-%d}..{datetime.fromtimestamp(max(slots)/1000, TEHRAN):%Y-%m-%d} | hot/cold rows={dbinfo['hot']:,}/{dbinfo['cold']:,} | conflicts={dbinfo['excluded_conflicts']}")
    print("  METHOD             N   |Z|50   |Z|90   OUT3%  MED_Z  SIGFLOOR%")
    all_methods = ["POOL3", "EXACT", "WEEK_MED", "WEIGHTED", "LOCAL1", "LOCAL2", "TRIM10",
                   "POOL3+EXACT_MAD", "EXACT+POOL_MAD", "WEEK_MED+WEEK_MAD"]
    for group_name, targets in groups.items():
        records = {m: [] for m in all_methods}
        for target in targets:
            actual = slots.get(target)
            if actual is None:
                continue
            weeks, pooled, exact = references(slots, target)
            ref_count = len(pooled)
            week_count = sum(bool(w) for w in weeks)
            if ref_count < min_refs or week_count < 4:
                continue
            centers, scales = make_methods(weeks, pooled, exact, floor)
            combos = {
                "POOL3": (centers["POOL3"], scales["POOL3"]),
                "EXACT": (centers["EXACT"], scales["EXACT"]),
                "WEEK_MED": (centers["WEEK_MED"], scales["WEEK_MED"]),
                "WEIGHTED": (centers["WEIGHTED"], scales["WEIGHTED"]),
                "LOCAL1": (centers["LOCAL1"], scales["LOCAL1"]),
                "LOCAL2": (centers["LOCAL2"], scales["LOCAL2"]),
                "TRIM10": (centers["TRIM10"], scales["TRIM10"]),
                "POOL3+EXACT_MAD": (centers["POOL3"], scales["EXACT_MAD"]),
                "EXACT+POOL_MAD": (centers["EXACT"], scales["POOL_MAD"]),
                "WEEK_MED+WEEK_MAD": (centers["WEEK_MED"], scales["WEEK_MAD"]),
            }
            x = math.log1p(actual)
            for name, (center, sigma) in combos.items():
                if not math.isfinite(center) or not math.isfinite(sigma) or sigma <= 0:
                    continue
                z = (x - center) / sigma
                records[name].append((abs(z), z, math.expm1(center), sigma, sigma <= floor + 1e-12))
        print(f"  -- {group_name} targets={len(targets)} usable={len(records['POOL3'])} --")
        for name in all_methods:
            rows = records[name]
            if not rows:
                print(f"  {name:<16} 0")
                continue
            absz = [r[0] for r in rows]
            # Signed median Z shows whether the method systematically under/over-centers.
            signed = [r[1] for r in rows]
            out3 = sum(v > 3 for v in absz) * 100 / len(rows)
            floor_pct = sum(r[4] for r in rows) * 100 / len(rows)
            print(f"  {name:<16} {len(rows):>3} {fmt(med(absz),2):>7} {fmt(pct(absz,90),2):>7} {out3:>7.1f} {fmt(med(signed),2):>6} {floor_pct:>9.1f}")
    # Show a compact set of timestamps where pooled and exact-slot centers disagree most.
    disagreements = []
    for target in groups["SPREAD30D"] + groups["SPREAD60D"] + groups["VOLATILE30D"]:
        weeks, pooled, exact = references(slots, target)
        if len(pooled) < min_refs or sum(bool(w) for w in weeks) < 4 or len(exact) < 3:
            continue
        centers, _ = make_methods(weeks, pooled, exact, floor)
        delta = abs(centers["POOL3"] - centers["EXACT"])
        disagreements.append((delta, target, centers["POOL3"], centers["EXACT"], len(exact)))
    print("  TOP CENTER DISAGREEMENTS (POOL3 vs EXACT), log1p units:")
    for delta, ts, pool, exact, n_exact in sorted(disagreements, reverse=True)[:4]:
        local = datetime.fromtimestamp(ts / 1000, TEHRAN).strftime("%m-%d %H:%M")
        print(f"    {local}  delta={delta:.4f}  pool={pool:.4f} exact={exact:.4f} exact_n={n_exact}")


def main():
    parser = argparse.ArgumentParser(description="Read-only V4 reference-method comparison")
    parser.add_argument("--root", type=Path, default=ROOT, help="Project root")
    parser.add_argument("--sigma-floor", type=float, default=0.07)
    parser.add_argument("--min-references", type=int, default=18)
    args = parser.parse_args()
    root = args.root.resolve()
    print("FORMULA V3 REFERENCE WINDOW LAB | READ ONLY")
    print(f"root={root} | sigma_floor={args.sigma_floor} | min_refs={args.min_references}")
    print("Z uses each method's own robust scale; MED_Z is signed; OUT3 is diagnostic, not an alert decision.")
    run_series("TRAFFIC", "shad_rubika_traffic", root, args.sigma_floor, args.min_references)
    run_series("SESSIONS", "shad_rubika_sessions", root, args.sigma_floor, args.min_references)
    print("\nDONE. No SQLite writes performed.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
