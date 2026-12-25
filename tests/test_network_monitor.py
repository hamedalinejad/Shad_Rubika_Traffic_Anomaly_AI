"""Business scenarios for the live monitor. No Grafana connection is used."""
import json
import math
from pathlib import Path
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from ai_engine.generation_lock import generation_lock
from ai_engine.model import _feature_vector
from ai_engine.monitor_example import EXAMPLE_END as END, generate
from ai_engine.network_bands import Settings, analyse, episodes, metrics
from collector_v4.baseline_source import latest_eligible_timestamp_ms, load_v4_registry
from collector_v4.collector import _expected_grid_coverage
from collector_v4.grid import (STEP_MS as STEP, canonical_rows_by_time, canonical_slot,
                               due_slot, next_poll)
from collector_v4.history_sync import parse_csv, window_for_days
from collector_v4.storage import GraphStore

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "web-dashboard"))
from dashboard_api.network_monitor import monitor, SERIES


def flat(count=120):
    return [dict(timestamp_ms=END - i * STEP + 54_000, value=1000.) for i in reversed(range(count))]


def test_exact_lag_and_boundary_midnight():
    zero = 1_800_000_000_000
    minute = 60_000
    assert due_slot(zero + 10 * minute) == zero + 5 * minute
    assert due_slot(zero + 10 * minute - 1) == zero + 3 * minute
    assert due_slot(zero + 11 * minute + 59_999) == zero + 5 * minute
    assert due_slot(zero + 12 * minute) == zero + 7 * minute
    assert due_slot(zero) == zero - 5 * minute
    assert window_for_days(zero + 10 * minute, 1)[1] - STEP == zero + 5 * minute
    assert canonical_slot(zero) == (zero - minute, minute)
    assert canonical_slot(zero + 1) == (zero + minute, minute - 1)


@pytest.mark.parametrize("offset", [0, 10_000, 30_001, 45_000, 59_999, 60_000])
def test_jitter_is_accepted_by_audit_csv_and_analysis(offset):
    ts = END + offset
    assert canonical_slot(ts) == (END, offset)
    audit = _expected_grid_coverage(END, END + STEP, [(ts, 2)], now_ms=END + 300_000)
    assert audit["observed_grid_points"] == audit["expected_points"] == 1
    assert audit["missing_points"] == 0
    assert not _expected_grid_coverage(END, END + STEP, [], now_ms=END+359_999, grace_seconds=60)["audit_mature"]
    parsed = parse_csv(f"timestamp_ms,value\n{ts},123\n".encode(), END, END + STEP)
    assert parsed["points"][END] == (ts, "123")
    rows = flat()[:-1] + [dict(timestamp_ms=ts, value=123)]
    p = analyse(rows, END, Settings(), days=1, forecast=False)[-1]
    assert p["t"] == END and p["raw"] == ts and p["value"] == 123


def test_clock_scheduler_overrun_and_restart():
    publish = END + 300_000
    offsets = [12, 37, 65]
    assert next_poll(publish, 300, offsets, 5000) == (publish + 12000, 0)
    assert next_poll(publish + 12600, 300, offsets, 5000) == (publish + 37000, 1)
    assert next_poll(publish + 35900, 300, offsets, 5000) == (publish + 65000, 2)
    assert next_poll(publish + 300500, 300, offsets, 5000) == (publish + 372000, 0)


def test_unsorted_native_duplicates_preserve_latest():
    rows = [dict(timestamp_ms=END + v, value=v) for v in (56000, 2000, 30000)]
    picked = canonical_rows_by_time(rows, model_time=True)
    assert picked == [{"timestamp_ms": END, "source_timestamp_ms": END+56000, "value": 56000}]
    assert rows[0]["timestamp_ms"] == END + 56000


def test_lags_use_target_calendar_even_across_old_missing_row():
    ts = np.delete(np.arange(END - 5100*STEP, END, STEP, dtype=np.int64), 4901)
    v = np.arange(len(ts), dtype=float)
    row = _feature_vector(ts, v, len(ts)-1)
    for column, lag in [(26, 720), (27, 5040)]:
        assert row[column] == v[ts == END - lag * STEP][0]


@pytest.fixture(scope="module", params=["TRAFFIC", "SESSIONS"])
def sample(request):
    return request.param, analyse(generate(request.param), END, Settings())


def test_weekly_class_two_hour_event_and_shocks(sample):
    sid, points = sample
    by_age = {(END-p["t"]) // STEP: p for p in points}
    # 06:01 and 10:01 on Monday. The steep scheduled step is learned.
    assert by_age[179]["weeks"] == 8 and by_age[179]["state"] == "inside"
    assert by_age[180]["mid"] * 1.4 < by_age[179]["mid"]
    assert by_age[60]["mid"] > 1.4 * by_age[59]["mid"]
    assert by_age[59]["state"] == ("missing" if sid == "SESSIONS" else "inside")
    events = {(END-e["start"]) // STEP: e for e in episodes(points)}
    assert events[229]["kind"] == "sustained" and events[229]["count"] == 10
    assert by_age[210]["mode"] == "event" and by_age[210]["state"] == "inside"
    assert events[169]["kind"] == "restored"
    assert events[85]["count"] == 4 and events[85]["side"] == "above"
    assert events[85]["returned"] == END-81*STEP
    assert events[36]["count"] == 3 and events[36]["side"] == "below"
    assert events[36]["returned"] == END-33*STEP
    if sid == "SESSIONS":
        assert events[2]["end"] == "open" and events[2]["returned"] is None
    assert metrics(points)["scored"] == (5038 if sid == "SESSIONS" else 5040)


def test_finite_ordered_bands_and_horizon(sample):
    _, points = sample
    assert [p["t"] for p in points if p["step"]] == [END + h * STEP for h in range(1, 11)]
    for p in points:
        assert 0 <= p["lo"] <= p["mid"] <= p["hi"] < math.inf
        if p["step"]:
            assert p["raw"] is None and p["value"] is None and p["state"] == "forecast"
    json.dumps(points, allow_nan=False)


def test_walk_forward_origin_matches_after_next_actual_and_future_is_irrelevant():
    rows = generate("TRAFFIC", days=35, shocks=False)
    before = analyse(rows[:-1], END-STEP, Settings(), days=1)
    rows[-1]["value"] *= 12
    later = analyse(rows + [dict(timestamp_ms=END + STEP, value=1e19)], END, Settings(), days=1)
    one = next(p for p in before if p["step"] == 1)
    target = next(p for p in later if p["t"] == END)
    assert target["state"] == "above"
    for k in ("mid", "lo", "hi"):
        assert target[k] == pytest.approx(one[k], rel=1e-10)
    assert before[1:-10] == later[:-11]


def test_zero_outage_and_missing_sample_do_not_create_recovery():
    data = flat()
    for row in data[-45:-2]:
        row["value"] = 0
    del data[-2]
    points = analyse(data, END, Settings(), days=1)
    outage = episodes(points)[-1]
    assert outage["side"] == "below" and outage["count"] == 43
    assert outage["end"] == "gap" and outage["returned"] is None
    assert points[-12]["state"] == "missing" and points[-12]["value"] is None
    assert points[-11]["state"] == "inside"


def test_side_switch_does_not_invent_a_return():
    data = flat()
    data[-3]["value"], data[-2]["value"] = 5000, 20
    up, down = episodes(analyse(data, END, Settings(), days=1))
    assert up["end"] == "switched" and up["returned"] is None
    assert down["end"] == "returned" and down["returned"] == END


def test_cold_start_tracks_a_declining_night_no_weekly_claims():
    points = analyse(generate("TRAFFIC", days=1, shocks=False), END, Settings(), days=1)
    assert points[14]["state"] == "warmup"
    assert points[15]["weeks"] == 0 and points[15]["mode"] == "local"
    assert metrics(points)["coverage"] > 90
    assert max(e["count"] for e in episodes(points)) <= 12


def test_sqlite_monitor_late_arrival_cache_revision_and_independent_feeds(tmp_path):
    for rel in ("config/monitor.json", "collector_v4/registry.json"):
        (tmp_path/rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT/rel, tmp_path/rel)
    graphs = load_v4_registry(tmp_path)
    store = GraphStore(graphs[SERIES[0]], root=tmp_path/"data/graphs")
    store.insert_points([(r["timestamp_ms"], r["value"]) for r in flat()[:-1]], "a", historical_backfill=True)
    def read(seconds):
        response = monitor(1, root=tmp_path, now_ms=END + seconds*1000)
        json.dumps(response, allow_nan=False)
        assert response["items"][1]["status"] == "empty"
        return response["items"][0]
    assert read(310)["status"] == "waiting"
    delayed = read(365)
    assert delayed["status"] == "late" and delayed["points"][-1]["state"] == "missing"
    assert not any(p["step"] for p in delayed["points"])
    store.insert_points([(END + 60_000, 2000)], "a", historical_backfill=True)
    live = read(366)
    assert live["status"] == "current" and live["points"][-11]["state"] == "above"
    assert read(367) == live
    store.insert_points([(END + 60_000, 5000)], "b", historical_backfill=True)
    assert read(368)["status"] == "late"
    # A conflict in Hot also blocks the identical native time in Cold.
    store.move_expired(now_ms=END + 120 * 86400000)
    assert latest_eligible_timestamp_ms(graphs[SERIES[0]], project_root=tmp_path, now_ms=END+370000) == END - STEP + 54_000


def test_generation_lock_reentrant_and_exclusive(tmp_path):
    def other():
        with generation_lock(tmp_path):
            return "acquired"
    with generation_lock(tmp_path), generation_lock(tmp_path), ThreadPoolExecutor(1) as pool:
        with pytest.raises(RuntimeError, match="Another"):
            pool.submit(other).result()
    assert other() == "acquired"


def test_bad_monitor_configuration_fails_clearly():
    with pytest.raises(ValueError):
        Settings(sustained_slots=0)
    with pytest.raises(ValueError):
        monitor(999)


def test_source_age_alone_is_not_freshness():
    from collector_v4.grid import is_current
    now = END + 300_000
    assert is_current(END, now + 119_999)
    assert is_current(END - STEP, now + 60_000)
    assert not is_current(END - STEP, now + 60_001)
    assert not is_current(END + STEP, now)
    assert not is_current(None, now)


def test_cross_store_disagreement_does_not_anchor_dashboard_or_history(tmp_path):
    from collector_v4.history_sync import _existing_slots
    graph = load_v4_registry(ROOT)[SERIES[0]]
    store = GraphStore(graph, root=tmp_path/"data/graphs")
    store.insert_points([(END, "18446744073709551614"), (END - STEP, "2")], "origin", historical_backfill=True)
    with store._connect(store.cold_path) as cold:
        cold.execute("""INSERT INTO raw_points(timestamp_ms,value,value_raw,collected_at_utc,
          source_lag_seconds,grid_status,query_hash) VALUES(?,?,?,'',0,'accepted','x')""",
                     (END, float(18446744073709551615), "18446744073709551615"))
    assert latest_eligible_timestamp_ms(graph, project_root=tmp_path, now_ms=END+300000) == END-STEP
    assert _existing_slots(store, END - STEP, END + STEP) == ({END-STEP}, {END})
