"""Gap-only ingestion, restart recovery, Hot/Cold retention and CSV safeguards."""
from __future__ import annotations

import csv
import io
import json
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import pytest

from collector_v4 import collector, history_sync
from collector_v4.history_sync import canonical_slot, expected_slots, parse_csv, sync_history, window_for_days
from collector_v4.storage import GraphStore

GRAPH = {"graph_id": "test_history", "display_name": "Test History", "series_id": "TEST_HISTORY",
         "query_file": "config/queries/test.json", "itemid": "1", "value_alias": "Raw Value"}
DAY_MS = 86_400_000
STEP_MS = 120_000


@pytest.fixture
def configured(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(collector, "load_registry", lambda: {"graphs": [GRAPH], "hot_days": 2,
                          "expected_source_lag_seconds": 600, "max_source_lag_seconds": 1800})
    monkeypatch.setattr(history_sync.collector, "load_registry", lambda: {"graphs": [GRAPH], "hot_days": 2,
                          "expected_source_lag_seconds": 600, "max_source_lag_seconds": 1800})
    query = tmp_path / GRAPH["query_file"]
    query.parent.mkdir(parents=True, exist_ok=True)
    query.write_text("test-query-version", encoding="utf-8")
    return tmp_path


def _timestamp(days: int = 0):
    # Odd-minute phase, mature tail 10 minutes before 'now'.
    return 1794700860000 + days * DAY_MS


def _csv(*rows):
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["timestamp_ms", "value"])
    writer.writerows(rows)
    return output.getvalue().encode("utf-8")


def test_restart_gap_classification_1h_5h_1day_3days_1week():
    now = _timestamp(20) + 35 * 60_000
    for hours in (1, 5, 24, 72, 168):
        start = now - hours * 3_600_000
        classified = collector._classify_lagged_ranges([(start, now)], now_ms=now, max_source_lag_seconds=1800)
        assert classified
        assert classified[0][2] is True
        assert classified[-1][2] is False
        assert all(a < b for a, b, _ in classified)
        assert sum(b - a for a, b, _ in classified) == now - start


def test_csv_gap_only_respects_existing_hot_cold_and_is_idempotent(configured: Path):
    now = _timestamp(20) + 21 * 60_000
    start, end = window_for_days(now, 1, 600)
    slots = list(expected_slots(start, end))
    store = GraphStore(GRAPH, root=configured / "data" / "graphs", hot_days=2)
    # Source has one old and one recent already-present slot, plus a conflicting CSV value.
    valid_hot, valid_cold = slots[-5], slots[10]
    store.insert_points([(valid_hot, "111")], "original", historical_backfill=True)
    store.insert_points([(valid_cold, "222")], "original", historical_backfill=True)
    store.move_expired(now_ms=now + 5 * DAY_MS)
    # Make a fresh native Hot row while Cold already holds a source-exact history row.
    store.insert_points([(valid_hot, "111")], "original", historical_backfill=True)
    missing = slots[8]
    imported = _csv((valid_hot, "999"), (valid_cold, "888"), (missing, "12345678901234567890"))
    result = sync_history(GRAPH["graph_id"], 1, mode="csv", root=configured,
                          csv_content=imported, now_ms=now)
    assert result["inserted_raw_points"] == 1
    assert result["missing_after"] == len(slots) - 3
    with store._connect(store.hot_path) as hot, store._connect(store.cold_path) as cold:
        row = hot.execute("SELECT value_raw FROM raw_points WHERE timestamp_ms=?", (missing,)).fetchone()
        assert row[0] == "12345678901234567890"
        assert cold.execute("SELECT value_raw FROM raw_points WHERE timestamp_ms=?", (valid_cold,)).fetchone()[0] == "222"
    second = sync_history(GRAPH["graph_id"], 1, mode="csv", root=configured,
                          csv_content=imported, now_ms=now)
    assert second["inserted_raw_points"] == 0


def test_sync_grafana_fills_single_missing_slot_in_wide_existing_history(configured: Path):
    now = _timestamp(8) + 21 * 60_000
    start, end = window_for_days(now, 1, 600)
    slots = list(expected_slots(start, end))
    gap = slots[150]
    store = GraphStore(GRAPH, root=configured / "data" / "graphs", hot_days=2)
    store.insert_points([(s, "10") for s in slots if s != gap], "original", historical_backfill=True)
    calls: list[tuple[int,int]] = []
    def fetch(graph, left, right):
        calls.append((left,right))
        return [(gap, "42")]
    result = sync_history(GRAPH["graph_id"], 1, root=configured, now_ms=now, remote_fetcher=fetch)
    assert result["missing_before"] == 1
    assert result["missing_after"] == 0
    assert result["inserted_raw_points"] == 1
    assert len(calls) == 1
    again = sync_history(GRAPH["graph_id"], 1, root=configured, now_ms=now, remote_fetcher=fetch)
    assert again["missing_before"] == 0
    assert again["inserted_raw_points"] == 0
    assert len(calls) == 1


def test_csv_rejects_timezone_naive_ambiguous_offgrid_or_invalid_data():
    start = _timestamp(3)
    end = start + 5 * STEP_MS
    with pytest.raises(ValueError, match="requires"):
        parse_csv(b"only_date,nonsense\n2026-01-01,10\n",start,end)
    rows = ("timestamp_ms,value\n"
            f"{start},1\n"
            f"{start - 10000},3\n"
            f"{start + 10000},4\n"
            f"{start + STEP_MS + 40000},5\n"
            "2026-01-01T10:00:00,7\n")
    result = parse_csv(rows.encode(),start,end)
    assert result["points"][start] == (start, "1")  # closest native timestamp wins
    assert result["audit"]["off_grid_csv_rows"] == 1
    assert result["audit"]["invalid_csv_rows"] == 1
    ambiguous = parse_csv(f"timestamp_ms,value\n{start-10000},3\n{start+10000},4\n".encode(),start,end)
    assert start not in ambiguous["points"]
    assert ambiguous["audit"]["ambiguous_slots"] == 1


def test_csv_timezone_aware_iso_time_and_raw_big_integer():
    stamp = _timestamp(2)
    iso = datetime.fromtimestamp(stamp/1000,timezone.utc).isoformat()
    parsed = parse_csv(f"time,value\n{iso},12345678901234567890\n".encode(), stamp, stamp+STEP_MS)
    assert parsed["points"][stamp] == (stamp, "12345678901234567890")


def test_hot_cold_transfer_is_idempotent_over_multi_day_offline_recovery(configured: Path):
    now = _timestamp(20)
    store = GraphStore(GRAPH, root=configured / "data" / "graphs", hot_days=2)
    old = now - 7 * DAY_MS
    recent = now - DAY_MS
    store.insert_points([(old, "13"), (recent, "15")], "original", historical_backfill=True)
    assert store.move_expired(now_ms=now) == 1
    assert store.move_expired(now_ms=now) == 0
    with store._connect(store.hot_path) as hot, store._connect(store.cold_path) as cold:
        assert hot.execute("SELECT COUNT(*) FROM raw_points WHERE timestamp_ms=?",(old,)).fetchone()[0] == 0
        assert cold.execute("SELECT COUNT(*) FROM raw_points WHERE timestamp_ms=?",(old,)).fetchone()[0] == 1
        assert hot.execute("SELECT COUNT(*) FROM raw_points WHERE timestamp_ms=?",(recent,)).fetchone()[0] == 1


def test_ambiguous_remote_measurements_never_select_arbitrary_value(configured: Path):
    now = _timestamp(8) + 21 * 60_000
    start, end = window_for_days(now, 1, 600)
    slots = list(expected_slots(start, end))
    gap = slots[100]
    store = GraphStore(GRAPH, root=configured / "data" / "graphs", hot_days=2)
    store.insert_points([(s, "10") for s in slots if s != gap], "original", historical_backfill=True)
    result = sync_history(GRAPH["graph_id"], 1, root=configured, now_ms=now,
                          remote_fetcher=lambda graph, left, right: [(gap - 10_000, "3"), (gap + 10_000, "4")])
    assert result["missing_before"] == 1
    assert result["missing_after"] == 1
    assert result["ambiguous_source_slots"] == 1
    assert result["status"] == "partial"


def test_storage_conflicts_in_hot_exclude_same_timestamp_from_cold_coverage(configured: Path):
    now = _timestamp(20) + 21 * 60_000
    start, end = window_for_days(now, 1, 600)
    slot = list(expected_slots(start, end))[10]
    store = GraphStore(GRAPH, root=configured / "data" / "graphs", hot_days=2)
    store.insert_points([(slot, "100")], "original", historical_backfill=True)
    store.move_expired(now_ms=now + 5 * DAY_MS)
    # Conflicting observation is stored in Hot conflicts table, raw remains Cold.
    conflict = store.insert_points([(slot, "110")], "conflicting", historical_backfill=True)
    assert conflict["conflicts"] == 1
    eligible, unusable = history_sync._existing_slots(store, start, end)
    assert slot not in eligible
    assert slot in unusable


def test_grafana_csv_header_uses_selected_registered_value_alias():
    start = _timestamp(3)
    payload = f"Time,Raw Value\n{start},12345678901234567890\n".encode("utf-8")
    parsed = parse_csv(payload, start, start + STEP_MS, value_aliases=(GRAPH["value_alias"],))
    assert parsed["points"][start] == (start, "12345678901234567890")



def test_read_only_history_preview_reports_exact_missing_and_unusable_ranges(configured: Path):
    now = _timestamp(8) + 21 * 60_000
    start, end = window_for_days(now, 1, 600)
    slots = list(expected_slots(start, end))
    missing_pair = {slots[100], slots[101]}
    conflicted = slots[400]
    store = GraphStore(GRAPH, root=configured / "data" / "graphs", hot_days=2)
    rows = [(slot, "10") for slot in slots if slot not in missing_pair and slot != conflicted]
    rows.append((conflicted, "10"))
    store.insert_points(rows, "original", historical_backfill=True)
    store.move_expired(now_ms=now + 5 * DAY_MS)
    store.insert_points([(conflicted, "11")], "conflicting", historical_backfill=True)

    before_counts = []
    for path in (store.hot_path, store.cold_path):
        with store._connect(path) as db:
            before_counts.append(db.execute("SELECT COUNT(*) FROM raw_points").fetchone()[0])
    total_before = sum(before_counts)
    report = history_sync.preview_history(
        GRAPH["graph_id"], 1, root=configured, now_ms=now, limit=500,
    )
    after_counts = []
    for path in (store.hot_path, store.cold_path):
        with store._connect(path) as db:
            after_counts.append(db.execute("SELECT COUNT(*) FROM raw_points").fetchone()[0])
    total_after = sum(after_counts)

    assert report["read_only"] is True
    assert report["expected_slots"] == len(slots)
    assert report["first_expected_slot_ms"] == slots[0]
    assert report["last_expected_slot_ms"] == slots[-1]
    assert report["maturity_lag_seconds"] == 600
    assert report["missing_slots"] == 3
    assert report["unusable_slots"] == 1
    assert report["eligible_slots"] == len(slots) - 3
    assert total_after == total_before
    assert any(g["missing_slots"] == 2 for g in report["gap_ranges"])
    assert any(g["unusable_slots"] == 1 and g["repair_method"] == "fill-missing-review-unusable"
               for g in report["gap_ranges"])


def test_history_preview_paginates_gap_ranges_and_validates_bounds(configured: Path):
    now = _timestamp(8) + 21 * 60_000
    start, end = window_for_days(now, 1, 600)
    slots = list(expected_slots(start, end))
    store = GraphStore(GRAPH, root=configured / "data" / "graphs", hot_days=2)
    # Isolated gaps produce independently paginated repair ranges.
    store.insert_points([(slot, "10") for i, slot in enumerate(slots) if i % 2 == 0],
                        "original", historical_backfill=True)
    first = history_sync.preview_history(GRAPH["graph_id"], 1, root=configured,
                                         now_ms=now, offset=0, limit=1)
    second = history_sync.preview_history(GRAPH["graph_id"], 1, root=configured,
                                          now_ms=now, offset=1, limit=1)
    assert len(first["gap_ranges"]) == 1
    assert first["has_more_gaps"] is True
    assert first["gap_ranges"][0]["start_ms"] != second["gap_ranges"][0]["start_ms"]
    with pytest.raises(ValueError, match="pagination"):
        history_sync.preview_history(GRAPH["graph_id"], 1, root=configured,
                                     now_ms=now, offset=-1)
