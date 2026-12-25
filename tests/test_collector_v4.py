"""Offline contracts for Formula V4 ingestion, recovery and timestamp preservation."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from collector_v4 import collector
from collector_v4.grafana_client import GrafanaClientError
from collector_v4.storage import GraphStore


GRAPH = {
    "graph_id": "test_graph",
    "display_name": "Test",
    "series_id": "TEST",
    "query_file": "unused.json",
    "itemid": "1",
    "value_alias": "TEST_VALUE",
}


class FormulaV4CollectorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.store = GraphStore(GRAPH, root=Path(self.temp.name), hot_days=100)

    def tearDown(self):
        self.temp.cleanup()

    def test_expected_grid_audit_reports_exact_missing_ranges_and_off_grid_samples(self):
        result = collector._expected_grid_coverage(
            60_000, 660_000,
            [(60_000, 1), (180_000, 2), (240_000, 9), (540_000, 3)],
            now_ms=660_000,
            source_lag_seconds=0,
        )
        self.assertEqual(result["expected_points"], 5)
        self.assertEqual(result["missing_points"], 2)
        self.assertEqual(result["off_grid_points"], 1)
        self.assertEqual(result["missing_ranges"], [
            {"start_ms": 300_000, "end_ms": 420_000}
        ])
        self.assertEqual(result["observed_intervals"], 3)
        self.assertEqual(result["median_interval_seconds"], 120.0)
        self.assertEqual(
            result["timestamp_phase_assessment"],
            "odd_minute_phase_with_delayed_or_off_phase_samples",
        )

    def test_expected_grid_audit_detects_leading_and_trailing_missing_slots(self):
        result = collector._expected_grid_coverage(
            60_000, 660_000,
            [(180_000, 1), (300_000, 2), (420_000, 3)],
            now_ms=660_000,
            source_lag_seconds=0,
        )
        self.assertEqual(result["expected_points"], 5)
        self.assertEqual(result["observed_grid_points"], 3)
        self.assertEqual(result["missing_points"], 2)
        self.assertEqual(result["missing_ranges"], [
            {"start_ms": 60_000, "end_ms": 60_000},
            {"start_ms": 540_000, "end_ms": 540_000},
        ])
        self.assertAlmostEqual(result["coverage_ratio"], 0.6)
        self.assertTrue(result["audit_mature"])

    def test_expected_grid_audit_marks_entirely_empty_mature_chunk_as_missing(self):
        result = collector._expected_grid_coverage(
            60_000, 660_000, [],
            now_ms=660_000,
            source_lag_seconds=0,
        )
        self.assertEqual(result["expected_points"], 5)
        self.assertEqual(result["observed_grid_points"], 0)
        self.assertEqual(result["missing_points"], 5)
        self.assertEqual(result["coverage_ratio"], 0.0)
        self.assertTrue(result["audit_mature"])

    def test_expected_grid_audit_does_not_judge_not_yet_mature_tail(self):
        result = collector._expected_grid_coverage(
            60_000, 660_000, [],
            now_ms=300_000,
            source_lag_seconds=600,
        )
        self.assertEqual(result["expected_points"], 0)
        self.assertEqual(result["missing_points"], 0)
        self.assertIsNone(result["coverage_ratio"])
        self.assertFalse(result["audit_mature"])

    def test_partial_chunk_is_recoverable_and_missing_ranges_are_persisted(self):
        stats = {
            "expected_points": 5,
            "missing_points": 2,
            "off_grid_points": 1,
            "missing_ranges": [[300_000, 420_000]],
        }
        self.store.record_chunk(60_000, 660_000, "partial", attempts=1, stats=stats)
        self.assertEqual(self.store.pending_chunks(limit=10), [(60_000, 660_000)])
        with self.store._connect(self.store.hot_path) as conn:
            row = conn.execute(
                "SELECT expected_points,missing_points,off_grid_points,missing_ranges_json "
                "FROM collection_chunks WHERE start_ms=?",
                (60_000,),
            ).fetchone()
        self.assertEqual(row[:3], (5, 2, 1))
        self.assertEqual(json.loads(row[3]), [[300_000, 420_000]])
        self.store.record_chunk(60_000, 660_000, "success", attempts=1, stats={
            "expected_points": 5, "missing_points": 0, "off_grid_points": 0,
        })
        self.assertEqual(self.store.pending_chunks(limit=10), [])

    def test_recursive_payload_split_persists_successful_sibling_when_other_fails(self):
        class FakeClient:
            def query(self, body):
                start, end = body["range"]
                if end - start > 60_000:
                    raise GrafanaClientError("too large", kind="payload_too_large")
                if start >= 60_000:
                    raise GrafanaClientError("temporary server error", kind="http", status=503)
                return {"range": (start, end)}

        with patch.object(
            collector, "_body",
            side_effect=lambda graph, start, end, maximum: {"range": (start, end)},
        ), patch.object(
            collector, "extract_points",
            side_effect=lambda payload, *args, **kwargs: [(payload["range"][0], 7)],
        ):
            points, retries, requests, errors = collector._fetch_chunk(
                FakeClient(), {**GRAPH, "value_alias": "TEST_VALUE"},
                0, 120_000, 2000, 0,
                minimum_split_seconds=60,
            )

        self.assertEqual(points, [(0, 7)])
        self.assertEqual(retries, 0)
        self.assertEqual(requests, 3)  # parent + both children
        self.assertEqual(len(errors), 1)
        self.assertTrue(errors[0]["retryable"])

    def test_permanent_grafana_auth_error_is_not_retried(self):
        class UnauthorizedClient:
            calls = 0

            def query(self, body):
                self.calls += 1
                raise GrafanaClientError("unauthorized", kind="unauthorized", status=401)

        client = UnauthorizedClient()
        with patch.object(collector, "_body", return_value={}):
            points, retries, requests, errors = collector._fetch_chunk(
                client, GRAPH, 0, 120_000, 2000, 4,
            )

        self.assertEqual(points, [])
        self.assertEqual(client.calls, 1)
        self.assertEqual(retries, 0)
        self.assertEqual(requests, 1)
        self.assertEqual(len(errors), 1)
        self.assertFalse(errors[0]["retryable"])

    def test_partial_fetch_is_persisted_and_blocked_until_manual_requeue(self):
        start, end = 1_700_000_000_000, 1_700_000_120_000
        with patch.object(
            collector, "_fetch_chunk",
            return_value=(
                [(start, 12.5)], 0, 2,
                [{"retryable": False, "message": "HTTP 401: invalid credentials"}],
            ),
        ):
            summary = collector._fetch(
                object(), GRAPH, [(start, end)],
                {"chunk_days": 5, "initial_fetch_workers": 1, "chunk_retries": 1,
                 "fallback_cadence_seconds": 10},
                self.store, "query-hash",
            )

        self.assertEqual(summary["inserted"], 1)
        self.assertEqual(summary["failed_chunks"], 1)
        with self.store._connect(self.store.hot_path) as conn:
            self.assertEqual(
                conn.execute("SELECT value FROM raw_points WHERE timestamp_ms=?", (start,)).fetchone(),
                (12.5,),
            )
            status = conn.execute(
                "SELECT status,attempts FROM collection_chunks WHERE start_ms=? AND end_ms=?",
                (start, end),
            ).fetchone()
        self.assertEqual(status, ("blocked", 2))
        self.assertEqual(self.store.pending_chunks(limit=10), [])
        self.assertEqual(self.store.retry_exhausted_chunks(), 1)
        self.assertEqual(self.store.pending_chunks(limit=10), [(start, end)])

    def test_batch_duplicate_count_includes_existing_timestamps(self):
        timestamp = 1_700_000_005_000
        self.store.insert_points([(timestamp, "12.5")], "query-hash")
        result = self.store.insert_points(
            [(timestamp, "12.5"), (timestamp, "12.5")], "query-hash"
        )
        self.assertEqual(result["already_present"], 2)
        self.assertEqual(result["duplicates_in_batch"], 1)
        self.assertEqual(result["conflicts"], 0)

    def test_v4_preflight_auth_failure_blocks_chunks_instead_of_retrying_each_cycle(self):
        graph = {
            **GRAPH,
            "query_file": "collector_v4/registry.json",
        }
        cfg = {
            "initial_history_days": 1,
            "chunk_days": 1,
            "incremental_overlap_seconds": 900,
            "max_recovery_chunks_per_cycle": 2,
        }
        with patch.object(
            collector, "_client",
            side_effect=GrafanaClientError("missing Grafana credentials", kind="config"),
        ):
            completed = collector._collect_graph_with_store(cfg, graph, self.store)

        self.assertFalse(completed)
        self.assertEqual(self.store.pending_chunks(limit=10), [])
        with self.store._connect(self.store.hot_path) as conn:
            blocked = conn.execute(
                "SELECT COUNT(*) FROM collection_chunks WHERE status='blocked'"
            ).fetchone()[0]
        self.assertGreater(blocked, 0)
        self.assertEqual(self.store.retry_exhausted_chunks(), blocked)
        self.assertGreater(len(self.store.pending_chunks(limit=10)), 0)

    def test_initial_error_can_be_completed_after_successful_recovery(self):
        self.store.mark_initial_collection_started(1000, 9000, chunk_days=2)
        self.store.record_chunk(
            1000, 3000, "blocked", historical_backfill=True,
            attempts=0, error="missing Grafana credentials",
        )
        self.store.record_run("initial", 1000, 9000, 0, 0, "error")
        self.store.retry_exhausted_chunks()
        self.store.record_chunk(
            1000, 3000, "success", historical_backfill=True, attempts=1,
            stats={"received": 4, "inserted": 4},
        )
        self.store.record_run("recovery", 1000, 9000, 4, 4, "success")
        metadata = json.loads(self.store.metadata_path.read_text(encoding="utf-8"))
        self.assertEqual(metadata["initial_collection"]["status"], "success")
        self.assertIn("recovered_at_utc", metadata["initial_collection"])

    def test_partial_run_does_not_advance_last_successful_collection_timestamp(self):
        self.store.record_run("incremental", 1000, 2000, 1, 1, "partial")
        metadata = json.loads(self.store.metadata_path.read_text(encoding="utf-8"))
        self.assertIsNone(metadata["last_successful_collection_utc"])
        self.assertIsNotNone(metadata["last_collection_attempt_utc"])

        self.store.record_run("incremental", 1000, 2000, 2, 2, "success")
        metadata = json.loads(self.store.metadata_path.read_text(encoding="utf-8"))
        self.assertIsNotNone(metadata["last_successful_collection_utc"])

    def test_quality_warnings_on_a_successful_chunk_do_not_trigger_transport_retry(self):
        self.store.record_chunk(
            1000, 2000, "success", attempts=1,
            stats={"received": 4, "inserted": 2, "conflicts": 1, "invalid": 1},
        )
        self.assertEqual(self.store.pending_chunks(limit=10), [])

    def test_pending_chunk_records_preserve_historical_backfill_intent(self):
        self.store.record_chunk(
            1000, 2000, "failed", historical_backfill=True,
            attempts=1, error="timeout",
        )
        self.assertEqual(
            self.store.pending_chunk_records(limit=10),
            [(1000, 2000, True)],
        )

    def test_initial_backfill_marker_is_persisted_before_network_work(self):
        self.store.mark_initial_collection_started(1000, 5000)
        metadata = json.loads(self.store.metadata_path.read_text(encoding="utf-8"))
        initial = metadata["initial_collection"]
        self.assertEqual(initial["status"], "initial_backfill")
        self.assertEqual(initial["requested_from_ms"], 1000)
        self.assertEqual(initial["requested_to_ms"], 5000)

    def test_ensure_initial_backfill_chunks_restores_only_missing_ranges(self):
        self.store.record_chunk(
            1000, 2000, "success", historical_backfill=True, attempts=1
        )
        restored = self.store.ensure_initial_backfill_chunks([
            (1000, 2000), (2000, 3000), (3000, 4000),
        ])
        self.assertEqual(restored, 2)
        self.assertEqual(
            self.store.pending_chunk_records(limit=10),
            [(2000, 3000, True), (3000, 4000, True)],
        )
        # Re-running the repair is idempotent and does not reset success rows.
        self.assertEqual(
            self.store.ensure_initial_backfill_chunks([
                (1000, 2000), (2000, 3000), (3000, 4000),
            ]),
            0,
        )

    def test_initial_chunking_contract_survives_run_metadata_update(self):
        self.store.mark_initial_collection_started(1000, 9000, chunk_days=2)
        self.store.record_run("initial", 1000, 9000, 0, 0, "partial_history")
        metadata = json.loads(self.store.metadata_path.read_text(encoding="utf-8"))
        self.assertEqual(metadata["initial_collection"]["chunk_days"], 2)

    def test_recovered_initial_quality_warnings_remain_visible_after_final_chunk(self):
        self.store.mark_initial_collection_started(1000, 9000, chunk_days=2)
        self.store.record_chunk(
            1000, 3000, "success", historical_backfill=True, attempts=1,
            stats={"received": 4, "inserted": 4, "conflicts": 1},
        )
        self.store.record_chunk(
            3000, 5000, "success", historical_backfill=True, attempts=1,
        )
        self.store.record_run("recovery", 3000, 5000, 0, 0, "success")
        metadata = json.loads(self.store.metadata_path.read_text(encoding="utf-8"))
        self.assertEqual(
            metadata["initial_collection"]["status"],
            "success_with_quality_warnings",
        )

    def test_batch_insert_distinguishes_new_existing_and_conflicting_points(self):
        first = self.store.insert_points(
            [(1_700_000_001_123, 10.0), (1_700_000_003_456, 20.0)],
            "query-a",
        )
        self.assertEqual(first["inserted"], 2)
        self.assertEqual(first["already_present"], 0)
        self.assertEqual(first["conflicts"], 0)

        replay = self.store.insert_points(
            [
                (1_700_000_001_123, 10.0),
                (1_700_000_003_456, 20.0),
                (1_700_000_005_789, 30.0),
            ],
            "query-a",
        )
        self.assertEqual(replay["received"], 3)
        self.assertEqual(replay["inserted"], 1)
        self.assertEqual(replay["already_present"], 2)
        self.assertEqual(replay["conflicts"], 0)

        conflict = self.store.insert_points(
            [(1_700_000_001_123, 11.0)], "query-b"
        )
        self.assertEqual(conflict["inserted"], 0)
        self.assertEqual(conflict["conflicts"], 1)

        with self.store._connect(self.store.hot_path) as conn:
            original = conn.execute(
                "SELECT value FROM raw_points WHERE timestamp_ms=?",
                (1_700_000_001_123,),
            ).fetchone()
            conflicts = conn.execute(
                "SELECT COUNT(*) FROM conflicts WHERE timestamp_ms=?",
                (1_700_000_001_123,),
            ).fetchone()[0]
        self.assertEqual(original[0], 10.0)
        self.assertEqual(conflicts, 1)

    def test_ingestion_classifies_fresh_stale_future_and_historical_backfill(self):
        now_ms = int(time.time() * 1000)
        self.store.insert_points([
            (now_ms - 10_000, 1.0),
            (now_ms - 3_600_000, 2.0),
            (now_ms + 600_000, 3.0),
        ], "query-hash")
        self.store.insert_points([(1_700_000_000_123, 4.0)], "query-hash", historical_backfill=True)
        with self.store._connect(self.store.hot_path) as conn:
            statuses = dict(conn.execute("SELECT value,grid_status FROM raw_points"))
        self.assertEqual(statuses[1.0], "accepted")
        self.assertEqual(statuses[2.0], "stale")
        self.assertEqual(statuses[3.0], "future_timestamp")
        self.assertEqual(statuses[4.0], "historical_backfill")

    def test_portable_entrypoint_validates_from_another_working_directory(self):
        project_root = Path(__file__).resolve().parents[1]
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONHOME", None)
        completed = subprocess.run(
            [sys.executable, str(project_root / "run_collector_v4.py"), "--check"],
            cwd=self.temp.name,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(completed.returncode, 0, completed.stdout + "\n" + completed.stderr)
        self.assertIn("2 graph(s) validated", completed.stdout)

    def test_production_v4_registry_and_query_templates_validate_offline(self):
        validated = collector.validate_registry()
        self.assertEqual(
            {(row["series_id"], row["itemid"]) for row in validated},
            {
                ("SHAD_RUBIKA_TRAFFIC", "771910"),
                ("SHAD_RUBIKA_SESSIONS", "771818"),
            },
        )

    def test_registry_rejects_non_numeric_itemid_before_collection(self):
        config = json.loads(collector.CONFIG.read_text(encoding="utf-8"))
        config["graphs"][0]["itemid"] = "771910 OR 1=1"
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "registry.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            with patch.object(collector, "CONFIG", path):
                with self.assertRaisesRegex(ValueError, "digits only"):
                    collector.load_registry()

    def test_query_template_itemid_must_match_registry_exactly(self):
        graph = {
            **GRAPH,
            "itemid": "771910",
            "query_file": "config/queries/shad_sessions_query.json",
            "value_alias": "TEST_VALUE",
        }
        with self.assertRaisesRegex(ValueError, "raw MySQL table query"):
            collector._body(graph, 0, 120_000, 2_000)

    def test_arbitrary_source_timestamps_are_preserved_without_phase_filtering(self):
        points = [(1_700_000_001_123, 1.0), (1_700_000_011_127, 2.0), (1_700_000_026_141, 3.0)]
        stats = self.store.insert_points(points, "query-hash")
        self.assertEqual(stats["inserted"], 3)
        with self.store._connect(self.store.hot_path) as conn:
            stored = [row[0] for row in conn.execute(
                "SELECT timestamp_ms FROM raw_points ORDER BY timestamp_ms"
            )]
        self.assertEqual(stored, [point[0] for point in points])

    def test_same_batch_duplicate_and_non_finite_values_are_reported(self):
        stats = self.store.insert_points(
            [(1_700_000_001_000, 5.0), (1_700_000_001_000, 5.0),
             (1_700_000_001_000, 6.0), (1_700_000_002_000, float("nan"))],
            "query-hash",
        )
        self.assertEqual(stats["received"], 4)
        self.assertEqual(stats["inserted"], 1)
        self.assertEqual(stats["duplicates_in_batch"], 2)
        self.assertEqual(stats["conflicts"], 1)
        self.assertEqual(stats["invalid"], 1)

    def test_empty_multi_hour_response_is_not_treated_as_complete_history(self):
        class EmptyClient:
            def query(self, body):
                return {"results": {"A": {"frames": []}}}

        with patch.object(collector, "_body", return_value={}), \
             patch.object(collector, "extract_points", side_effect=collector.EmptyResultError), \
             patch.object(collector.time, "sleep"):
            points, retries, requests, errors = collector._fetch_chunk(
                EmptyClient(), GRAPH, 1_000, 7_201_000, 2_000, retries=1
            )
        self.assertEqual(points, [])
        self.assertEqual(retries, 1)
        self.assertEqual(requests, 2)
        self.assertTrue(errors)
        self.assertTrue(errors[0]["retryable"])
        self.assertIn("Empty successful response", errors[0]["message"])

    def test_short_empty_range_remains_a_valid_empty_window(self):
        class EmptyClient:
            def query(self, body):
                return {"results": {"A": {"frames": []}}}

        with patch.object(collector, "_body", return_value={}), \
             patch.object(collector, "extract_points", side_effect=collector.EmptyResultError), \
             patch.object(collector.time, "sleep"):
            points, retries, requests, errors = collector._fetch_chunk(
                EmptyClient(), GRAPH, 1_000, 120_000, 2_000, retries=1
            )
        self.assertEqual(points, [])
        self.assertEqual(retries, 0)
        self.assertEqual(requests, 1)
        self.assertEqual(errors, [])

    def test_empty_successful_chunk_is_not_added_to_recovery_queue(self):
        cfg = {"chunk_days": 5, "initial_fetch_workers": 1, "chunk_retries": 0, "fallback_cadence_seconds": 10}
        with patch.object(collector, "_fetch_chunk", return_value=([], 0)):
            summary = collector._fetch(
                object(), GRAPH, [(1000, 2000)], cfg, self.store, "query-hash"
            )
        self.assertEqual(summary["failed_chunks"], 0)
        self.assertEqual(summary["received"], 0)
        self.assertEqual(self.store.pending_chunks(limit=10), [])

    def test_initial_partial_status_closes_after_incremental_recovery(self):
        self.store.record_run("initial", 1000, 5000, 0, 0, "partial_history")
        self.store.record_chunk(1000, 2000, "failed", attempts=1, error="timeout")
        self.store.record_chunk(1000, 2000, "success", attempts=1)
        self.store.record_run("incremental", 4000, 6000, 0, 0, "success")
        metadata = json.loads(self.store.metadata_path.read_text(encoding="utf-8"))
        self.assertEqual(metadata["initial_collection"]["status"], "success")
        self.assertIn("recovered_at_utc", metadata["initial_collection"])

    def test_single_instance_lock_rejects_a_second_lock_for_same_graph(self):
        with self.store.single_instance_lock():
            with self.assertRaises(RuntimeError):
                with self.store.single_instance_lock():
                    pass

    def test_ledger_retention_preserves_pending_chunks(self):
        self.store.record_chunk(1000, 2000, "failed", attempts=1, error="retry")
        self.store.record_chunk(3000, 4000, "success", attempts=1)
        with self.store._connect(self.store.hot_path) as conn:
            conn.execute("UPDATE collection_runs SET finished_at_utc='2000-01-01T00:00:00Z'")
            conn.execute("UPDATE collection_chunks SET updated_at_utc='2000-01-01T00:00:00Z' WHERE status='success'")
        result = self.store.prune_ledgers(30)
        self.assertGreaterEqual(result["successful_chunks_deleted"], 1)
        self.assertEqual(self.store.pending_chunks(limit=10), [(1000, 2000)])

    def test_ledger_retention_prunes_resolved_quality_chunks_and_compacts_conflict_observations(self):
        self.store.record_chunk(
            1000, 2000, "success", attempts=1,
            stats={"conflicts": 2, "invalid": 1, "missing_points": 3},
        )
        with self.store._connect(self.store.hot_path) as conn:
            conn.execute(
                "UPDATE collection_chunks SET updated_at_utc='2000-01-01T00:00:00Z' "
                "WHERE start_ms=1000"
            )
            conn.executemany(
                "INSERT INTO conflicts(timestamp_ms,old_value,new_value,observed_at_utc) "
                "VALUES(?,?,?,?)",
                [
                    (123456, 1.0, 2.0, "2000-01-01T00:00:00Z"),
                    (123456, 1.0, 3.0, "2000-01-02T00:00:00Z"),
                    (123456, 1.0, 4.0, "2000-01-03T00:00:00Z"),
                ],
            )

        result = self.store.prune_ledgers(30)
        self.assertEqual(result["successful_chunks_deleted"], 1)
        self.assertEqual(result["conflict_observations_compacted"], 2)
        with self.store._connect(self.store.hot_path) as conn:
            remaining = conn.execute(
                "SELECT COUNT(*) FROM conflicts WHERE timestamp_ms=123456"
            ).fetchone()[0]
            chunks = conn.execute(
                "SELECT COUNT(*) FROM collection_chunks WHERE start_ms=1000"
            ).fetchone()[0]
        self.assertEqual(remaining, 1)
        self.assertEqual(chunks, 0)

    def test_failed_chunk_is_durable_and_removed_from_recovery_after_success(self):
        self.store.record_chunk(1000, 2000, "failed", attempts=4, error="timeout")
        self.store.record_chunk(3000, 4000, "failed", attempts=4, error="gateway")
        self.assertEqual(
            self.store.pending_chunks(limit=10),
            [(1000, 2000), (3000, 4000)],
        )
        self.store.record_chunk(1000, 2000, "success", attempts=1, stats={
            "received": 2, "inserted": 2,
        })
        self.assertEqual(self.store.pending_chunks(limit=10), [(3000, 4000)])

    def test_exhausted_chunk_requires_explicit_manual_requeue(self):
        start, end = 60_000, 660_000
        self.store.record_chunk(start, end, "failed", attempts=12, error="repeated transport failure")
        self.assertEqual(self.store.pending_chunks(limit=10), [])
        self.assertEqual(self.store.retry_exhausted_chunks(), 1)
        self.assertEqual(self.store.pending_chunks(limit=10), [(start, end)])
        with self.store._connect(self.store.hot_path) as conn:
            row = conn.execute(
                "SELECT status,attempts,last_error FROM collection_chunks WHERE start_ms=?",
                (start,),
            ).fetchone()
        self.assertEqual(row[0:2], ("failed", 0))
        self.assertIn("manually re-queued", row[2])

    def test_hot_to_cold_migration_uses_multiple_verified_batches(self):
        now_ms = int(time.time() * 1000)
        old_start = now_ms - 102 * 86_400_000
        points = [(old_start + index * 120_000, str(1000 + index)) for index in range(125)]
        self.store.insert_points(points, "test-query", historical_backfill=True)
        moved = self.store.move_expired(now_ms=now_ms, refresh=False, batch_size=50)
        self.assertEqual(moved, len(points))
        with self.store._connect(self.store.hot_path) as hot, self.store._connect(self.store.cold_path) as cold:
            self.assertEqual(hot.execute("SELECT COUNT(*) FROM raw_points").fetchone()[0], 0)
            self.assertEqual(cold.execute("SELECT COUNT(*) FROM raw_points").fetchone()[0], len(points))

    def test_store_counters_follow_insert_and_hot_to_cold_migration(self):
        now_ms = int(time.time() * 1000)
        old_ts = now_ms - 200 * 86400000
        recent_ts = now_ms - 50 * 86400000
        self.store.insert_points([(old_ts, 1.0), (recent_ts, 2.0)], "query-hash", historical_backfill=True)
        with self.store._connect(self.store.hot_path) as conn:
            before = conn.execute("SELECT total_points,eligible_points FROM store_stats WHERE id=1").fetchone()
        self.assertEqual(before, (2, 2))
        moved = self.store.move_expired(now_ms, refresh=False)
        self.assertEqual(moved, 1)
        with self.store._connect(self.store.hot_path) as hot, self.store._connect(self.store.cold_path) as cold:
            hot_stats = hot.execute("SELECT total_points,eligible_points FROM store_stats WHERE id=1").fetchone()
            cold_stats = cold.execute("SELECT total_points,eligible_points FROM store_stats WHERE id=1").fetchone()
        self.assertEqual(hot_stats, (1, 1))
        self.assertEqual(cold_stats, (1, 1))
        self.assertEqual(self.store.refresh_metadata()["total_points"], 2)

    def test_future_timestamp_does_not_advance_collector_cursor_or_coverage(self):
        now_ms = int(time.time() * 1000)
        self.store.insert_points([
            (now_ms - 30_000, 1.0),
            (now_ms - 15_000, 2.0),
            (now_ms + 600_000, 3.0),
        ], "query-hash")
        self.assertEqual(self.store.latest_timestamp(), now_ms - 15_000)
        coverage = self.store.refresh_metadata()
        self.assertEqual(coverage["total_points"], 2)
        self.assertEqual(coverage["last_timestamp_ms"], now_ms - 15_000)

    def test_metadata_infers_actual_cadence_without_materializing_timestamp_grid(self):
        points = [
            (1_700_000_000_123, 1.0),
            (1_700_000_010_127, 2.0),
            (1_700_000_025_141, 3.0),
            (1_700_000_040_155, 4.0),
        ]
        self.store.insert_points(points, "query-hash")
        coverage = self.store.refresh_metadata()
        self.assertEqual(coverage["total_points"], 4)
        self.assertAlmostEqual(coverage["inferred_cadence_seconds"], 15.014, places=3)
        self.assertGreater(coverage["coverage_ratio"], 0.99)

    def test_chunk_ranges_align_to_odd_minute_phase_without_losing_requested_coverage(self):
        requested_start = 1_700_000_000_001
        requested_end = requested_start + 11 * 86400000
        ranges = collector._chunk_ranges(requested_start, requested_end, 5)
        self.assertEqual(len(ranges), 3)
        self.assertLessEqual(ranges[0][0], requested_start)
        self.assertEqual(ranges[-1][1], requested_end)
        self.assertTrue(all(left[1] == right[0] for left, right in zip(ranges, ranges[1:])))
        self.assertEqual((ranges[0][0] - 60_000) % 120_000, 0)
        self.assertTrue(all(end > start for start, end in ranges))

    def test_max_data_points_uses_inferred_cadence_as_a_hint(self):
        self.store.insert_points(
            [(1_700_000_000_000, 1.0), (1_700_000_015_000, 2.0)],
            "query-hash",
        )
        self.store.refresh_metadata()
        cfg = {"fallback_cadence_seconds": 10, "max_data_points_per_chunk": 1000000}
        ranges = [(0, 5 * 86400000)]
        maximum = collector._max_points_for_range(cfg, GRAPH, self.store, ranges)
        self.assertEqual(maximum, 36000)

    def test_fetch_reports_already_present_points_separately_from_new_inserts(self):
        self.store.insert_points(
            [(1_700_000_001_000, 1.0), (1_700_000_002_000, 2.0)],
            "query-hash",
        )
        cfg = {
            "chunk_days": 5,
            "initial_fetch_workers": 2,
            "chunk_retries": 1,
            "fallback_cadence_seconds": 10,
        }
        with patch.object(
            collector, "_fetch_chunk",
            return_value=(
                [(1_700_000_001_000, 1.0), (1_700_000_002_000, 2.0),
                 (1_700_000_003_000, 3.0)],
                0,
            ),
        ):
            summary = collector._fetch(
                object(), GRAPH, [(1_700_000_000_000, 1_700_000_010_000)],
                cfg, self.store, "query-hash",
            )
        self.assertEqual(summary["received"], 3)
        self.assertEqual(summary["inserted"], 1)
        self.assertEqual(summary["already_present"], 2)
        self.assertEqual(summary["conflicts"], 0)
        self.assertEqual(self.store.pending_chunks(limit=10), [])


if __name__ == "__main__":
    unittest.main()
