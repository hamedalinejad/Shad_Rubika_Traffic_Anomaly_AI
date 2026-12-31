"""Read-only, revision-aware API for the synchronized network charts."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict
import json
from pathlib import Path
from threading import Lock
import time

from collector_v4.baseline_source import (
    ROOT, load_v4_registry, read_graph_points, read_graph_revision_token,
)
from collector_v4.grid import (STEP_MS, DAY_MS, LAG_SECONDS, PHASE_MS, TOLERANCE_MS,
                                canonical_slot, due_slot)
from ai_engine.network_bands import Settings, analyse, episodes, metrics, history_start
from dashboard_api.shad_rubika import SERIES
from ai_engine.episodes import analyze
from ai_engine.band_evidence import revision
from collector_v4.grid import canonical_rows_by_time, is_current, timing
from ai_engine.durable import read_head
from ai_engine.graph_config import config as graph_config
from graph_identity import graph_name_for

_CACHE: OrderedDict = OrderedDict()
_LOCKS = {sid: Lock() for sid in SERIES}
_CACHE_LOCK = Lock()


def _review_band(band):
    item = {key:band[key] for key in ("mid","normal","lower","upper","side","classification","n","pending",
                                      "anomaly_reason","returned","published") if key in band}
    info = band.get("origin_context")
    if info:
        item["origin_context"] = {key:info.get(key) for key in
                                  ("guard_state","guard_age_slots","weekly_confidence","weekly_source","reference_source")}
    return item


def _live_status(root, sid, now, latest, lag, grace):
    """Keep process health separate from the cached as-issued observations."""
    try:
        worker = json.loads((root / "data/ai_engine/dual_worker_status.json").read_bytes())
    except (OSError, ValueError):
        worker = {}
    signal = (worker.get("series") or {}).get(sid) or {}
    errors = dict(signal.get("model_errors") or {})
    heartbeat = worker.get("heartbeat_timestamp_ms") or worker.get("timestamp_ms") or 0
    aligned = latest is not None and signal.get("latest_timestamp_ms") == latest
    for key in graph_config.profile(sid).tree_models:
        if worker.get("source_watch_status") == "stopped" or now - heartbeat >= 60_000:
            errors.setdefault(key, "وضعیت تازه از Worker دریافت نشده است")
        elif signal.get("status") not in ("ready", "partial"):
            errors.setdefault(key, signal.get("reason") or signal.get("status") or worker.get("status") or "waiting")
        elif not aligned:
            errors.setdefault(key, "در انتظار پردازش آخرین مشاهده")
    for key in graph_config.profile(sid).foundation_models:
        head = read_head(root / "data/foundation" / sid / key)
        if head.get("status") != "ready":
            errors[key] = str(head.get("error") or head.get("status") or "وضعیت مدل در دسترس نیست")[:180]
        elif not is_current(head.get("origin"), now, lag, grace):
            errors[key] = "پیش‌بینی تازه در دسترس نیست"
    return dict(errors=errors, river=(signal.get("impulse_diagnostics") or {}).get("river_eligibility")
                if aligned else None)


def _calculate(sid, graph, root, end, cfg, now, pending, historical):
    # Prevent duplicate work when multiple tabs refresh on the same revision.
    with _LOCKS[sid]:
        rev = read_graph_revision_token(graph, project_root=root, live_now_ms=None if historical else now)
        rev=(rev,revision(root,sid)) if rev else None
        key = (str(root), sid, rev, end, cfg, pending, historical)
        with _CACHE_LOCK:
            if rev:
                if key in _CACHE:
                    _CACHE.move_to_end(key)
                    return _CACHE[key]
                if not historical:
                    # Crossing the arrival grace boundary does not change
                    # a complete stream. While waiting, the previous origin's
                    # projection is also still the valid one.
                    other = (str(root), sid, rev, end, cfg, not pending, False)
                    if other in _CACHE and _CACHE[other][2] == end:
                        return _CACHE[other]
                    if pending:
                        for flag in (False, True):
                            prior = (str(root), sid, rev, end-STEP_MS, cfg, flag, False)
                            if prior in _CACHE and _CACHE[prior][2] == end-STEP_MS:
                                return _CACHE[prior]
        upper = end if historical else now
        rows, audit = read_graph_points(graph, project_root=root,
                                       lower_ms=history_start(end, cfg) - TOLERANCE_MS,
                                       upper_ms=min(upper + TOLERANCE_MS, now), now_ms=now)
        if not historical:
            rows = [r for r in rows if canonical_slot(int(r["timestamp_ms"]))[0] <= now]
        latest = canonical_slot(int(rows[-1]["timestamp_ms"]))[0] if rows else None
        waiting = pending and latest == end - STEP_MS
        origin = latest if waiting or (not historical and latest and latest > end) else end
        p = analyse(rows, origin, cfg, forecast=not historical and latest == origin)
        # Keep the independent monitor interval and attach the operational
        # model decision at the identical observed slot.
        try:
            reviews=analyze(canonical_rows_by_time(rows,model_time=True),origin-7*DAY_MS,
                            origin,root=root,sid=sid)
            lookup={r["t"]:r for r in reviews["points"]}
            for point in p:
                item=lookup.get(point["t"])
                if not historical and latest == origin and point["t"] == origin + STEP_MS and point.get("step") == 1:
                    point["review"] = dict(lastWeek=None, weekPct=None, change=None, models={},
                        unavailable=reviews["unavailable"],
                        bands={name:_review_band(band) for name,band in reviews["pending"].items()})
                if item and point.get("value") is not None:
                    point["review"] = dict(lastWeek=item["lastWeek"], weekPct=item["weekPct"],change=item["change"],
                        unavailable=reviews["unavailable"],
                        bands={name:_review_band(band) for name,band in item["bands"].items()},
                        models={name: band["side"] for name,band in item["bands"].items() if "side" in band})
            if reviews["unavailable"]:
                rev=None
        except Exception as exc:
            rev=None
            print("Model review unavailable",sid,type(exc).__name__,flush=True)
        data = (p, episodes(p), latest, audit.get("rows_excluded_by_reason", {}))
        if rev:
            with _CACHE_LOCK:
                _CACHE[key] = data
                while len(_CACHE) > 6:
                    _CACHE.popitem(last=False)
        return data


def present(sid, p, events, latest, start, end, pending, excluded=None):
    visible = [v for v in p if v["t"] >= start]
    state = ("empty" if latest is None else "current" if latest >= end else
             "waiting" if pending and latest == end - STEP_MS else "late")
    # Include excursions already in progress at the left boundary.
    selected = [e for e in events if (e["returned"] or e["last"]) >= start]
    return dict(id=sid, status=state, latest=latest, points=visible, events=selected,
                metrics=metrics(visible), excluded=excluded or {})


def monitor(hours=12, end_ms=None, *, root: Path = ROOT, now_ms=None, example=False):
    if hours not in (1, 3, 6, 12, 24, 48, 168):
        raise ValueError("Unsupported monitor window")
    raw = json.loads((root / "collector_v4/registry.json").read_text(encoding="utf-8-sig"))
    lag = int(raw.get("expected_source_lag_seconds", LAG_SECONDS))
    grace = int(raw.get("arrival_grace_seconds", 60))
    cfg = Settings.load(root)
    registry = load_v4_registry(root)
    now = int(now_ms if now_ms is not None else time.time() * 1000)
    if example:
        from ai_engine.monitor_example import EXAMPLE_END, generate
        now = EXAMPLE_END + (lag + grace) * 1000
    due = due_slot(now, lag)
    end = int(end_ms) if end_ms is not None else due
    if end % STEP_MS != PHASE_MS or not due - 365 * DAY_MS <= end <= due:
        raise ValueError("Select a past odd minute within the last 365 days")
    start = end - hours * 3_600_000 + STEP_MS
    historical = end_ms is not None
    pending = not historical and now <= due + (lag + grace) * 1000
    items = []
    for sid in SERIES:
        graph = registry.get(sid) or {}
        identity = {"graph_name": graph_name_for(graph) if graph else sid,
                    "semantic": graph.get("semantic"), "unit": graph.get("unit")}
        try:
            graph_end = end
            if example:
                points = analyse(generate(sid), end, cfg, forecast=not historical)
                data = points, episodes(points), end, {}
            else:
                graph_lag, graph_grace = timing(graph)
                graph_end = end if historical else due_slot(now, graph_lag)
                pending = not historical and now <= graph_end + (graph_lag + graph_grace)*1000
                data = _calculate(sid, graph, root, graph_end, cfg, now, pending, historical)
            points, events, latest, excluded = data
            first = max(graph_end, latest or graph_end) - hours * 3_600_000 + STEP_MS
            item = present(sid, points, events, latest, first, graph_end, pending, excluded)
            item.update(identity)
            if not historical and not example:
                try:
                    item["live"] = _live_status(root, sid, now, latest, graph_lag, graph_grace)
                except (TypeError, AttributeError, ValueError):
                    item["live"] = {"unavailable": True}
            items.append(item)
        except Exception as exc:
            # Isolate unexpected DB/driver failures per signal.
            items.append(dict(present(sid, [], [], None, start, end, False),
                              error=f"{type(exc).__name__}: {exc}", **identity))
    return dict(now=now, due=due, start=start, end=end, lag=lag, grace=grace,
                step=STEP_MS, historical=historical, config=asdict(cfg), items=items,
                example=example)
