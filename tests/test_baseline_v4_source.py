"""Read-only Collector V4 source snapshot quality and timestamp contracts."""
from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path

from collector_v4.storage import GraphStore
from collector_v4.baseline_source import read_graph_points, read_graph_revision_token

GRAPH = {
    "graph_id": "test_graph",
    "display_name": "Test",
    "series_id": "TEST",
    "query_file": "unused.json",
    "itemid": "1",
}


class CollectorV4BaselineSourceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.project_root = Path(self.temp.name)
        self.store = GraphStore(
            GRAPH, root=self.project_root / "data" / "graphs", hot_days=100
        )

    def tearDown(self):
        self.temp.cleanup()

    def test_odd_minute_delayed_samples_and_historical_backfill_are_eligible(self):
        now_ms = int(time.time() * 1000)
        base = (((now_ms - 600_000 - 60_000) // 120_000) * 120_000) + 60_000 + 4_000
        backfill_ts = base - 10 * 86_400_000
        stale_ts = base - 86_400_000
        future_ts = now_ms + 300_000
        conflict_ts = base + 120_000

        self.store.insert_points(
            [(base, "100.25"), (conflict_ts, "200.5")],
            "test-query",
            max_source_lag_seconds=1800,
        )
        self.store.insert_points(
            [(backfill_ts, "90.5")],
            "test-query",
            historical_backfill=True,
        )
        self.store.insert_points(
            [(stale_ts, "80.5")],
            "test-query",
            max_source_lag_seconds=1,
        )
        self.store.insert_points(
            [(future_ts, "70.5")],
            "test-query",
            future_tolerance_seconds=0,
        )
        self.store.insert_points(
            [(conflict_ts, "201.5")],
            "different-query",
        )

        with self.store._connect(self.store.hot_path) as conn:
            revision_before = conn.execute(
                "SELECT revision FROM raw_data_revision WHERE id=1"
            ).fetchone()[0]

        rows, audit = read_graph_points(GRAPH, project_root=self.project_root, now_ms=now_ms)
        by_ts = {row["timestamp_ms"]: row for row in rows}

        self.assertIn(base, by_ts)
        self.assertIn(backfill_ts, by_ts)
        self.assertEqual(by_ts[base]["timestamp_ms"], base)  # exact source ms retained
        self.assertEqual(by_ts[base]["value_raw"], "100.25")  # exact source text retained
        self.assertEqual(by_ts[base]["baseline_slot_offset_ms"], 4_000)
        self.assertEqual(by_ts[backfill_ts]["source_quality"], "historical_backfill")
        self.assertNotIn(stale_ts, by_ts)
        self.assertNotIn(future_ts, by_ts)
        self.assertNotIn(conflict_ts, by_ts)
        self.assertEqual(audit["rows_excluded_by_reason"]["stale"], 1)
        self.assertEqual(audit["rows_excluded_by_reason"]["future_timestamp"], 1)
        self.assertEqual(audit["rows_excluded_by_reason"]["conflict"], 1)

        with self.store._connect(self.store.hot_path) as conn:
            revision_after = conn.execute(
                "SELECT revision FROM raw_data_revision WHERE id=1"
            ).fetchone()[0]
        self.assertEqual(revision_before, revision_after)

    def test_revision_token_is_stable_and_changes_with_raw_telemetry(self):
        first = read_graph_revision_token(GRAPH, project_root=self.project_root)
        repeated = read_graph_revision_token(GRAPH, project_root=self.project_root)
        self.assertIsNotNone(first)
        self.assertEqual(first, repeated)

        now_ms = int(time.time() * 1000)
        ts = (((now_ms - 600_000 - 60_000) // 120_000) * 120_000) + 60_000
        self.store.insert_points([(ts, "123.5")], "revision-test")
        after_insert = read_graph_revision_token(GRAPH, project_root=self.project_root)
        self.assertNotEqual(first, after_insert)

        with self.store._connect(self.store.hot_path) as conn:
            conn.execute(
                "UPDATE raw_points SET value=?, value_raw=? WHERE timestamp_ms=?",
                (124.5, "124.5", ts),
            )
            conn.commit()
        after_update = read_graph_revision_token(GRAPH, project_root=self.project_root)
        self.assertNotEqual(after_insert, after_update)

    def test_coverage_only_recovery_is_backed_off_but_transport_failures_retry(self):
        partial_range = (1_700_000_000_000, 1_700_432_000_000)
        self.store.record_chunk(
            *partial_range,
            "partial",
            attempts=1,
            error="Coverage incomplete: 1/3600 expected 120-second slots are missing.",
        )

        # A newly observed stable coverage gap is deferred rather than fetched
        # again on the next two-minute collection cycle.
        self.assertNotIn(partial_range, [
            (start, end) for start, end, _historical
            in self.store.pending_chunk_records(limit=10)
        ])

        # Once the backoff window has elapsed, the same idempotent range becomes
        # retryable again.
        with self.store._connect(self.store.hot_path) as conn:
            conn.execute(
                "UPDATE collection_chunks SET updated_at_utc=? WHERE start_ms=? AND end_ms=?",
                ("2000-01-01T00:00:00Z", *partial_range),
            )
            conn.commit()
        self.assertIn(partial_range, [
            (start, end) for start, end, _historical
            in self.store.pending_chunk_records(limit=10)
        ])

        transport_range = (1_701_000_000_000, 1_701_432_000_000)
        self.store.record_chunk(
            *transport_range,
            "failed",
            attempts=1,
            error="TimeoutError: Grafana request timed out.",
        )
        self.assertIn(transport_range, [
            (start, end) for start, end, _historical
            in self.store.pending_chunk_records(limit=10)
        ])

        # A coverage-only gap must not be abandoned permanently after the
        # original retry budget; later upstream history availability can heal it.
        exhausted_range = (1_702_000_000_000, 1_702_432_000_000)
        self.store.record_chunk(
            *exhausted_range,
            "partial",
            attempts=12,
            error="Coverage incomplete: 1/3600 expected 120-second slots are missing.",
        )
        with self.store._connect(self.store.hot_path) as conn:
            conn.execute(
                "UPDATE collection_chunks SET updated_at_utc=? WHERE start_ms=? AND end_ms=?",
                ("2000-01-01T00:00:00Z", *exhausted_range),
            )
            conn.commit()
        self.assertIn(exhausted_range, [
            (start, end) for start, end, _historical
            in self.store.pending_chunk_records(limit=10)
        ])

    def test_hot_cold_overlap_with_different_values_is_excluded_as_conflict(self):
        now_ms = int(time.time() * 1000)
        ts = (((now_ms - 600_000 - 60_000) // 120_000) * 120_000) + 60_000
        self.store.insert_points([(ts, "10")], "test-query")
        with self.store._connect(self.store.cold_path) as conn:
            conn.execute(
                "INSERT INTO raw_points(timestamp_ms,value,collected_at_utc,source_lag_seconds,grid_status,query_hash,value_raw) "
                "VALUES(?,?,?,?,?,?,?)",
                (ts, 11.0, "test", 0.0, "accepted", "test-query", "11"),
            )
            conn.commit()

        rows, audit = read_graph_points(GRAPH, project_root=self.project_root, now_ms=now_ms)
        self.assertNotIn(ts, {row["timestamp_ms"] for row in rows})
        self.assertEqual(audit["cross_store_value_mismatches"], 1)
        self.assertEqual(audit["rows_excluded_by_reason"]["conflict"], 1)


if __name__ == "__main__":
    unittest.main()
