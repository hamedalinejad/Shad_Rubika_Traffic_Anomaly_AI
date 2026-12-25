from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from collector_v4.baseline_source import latest_eligible_timestamp_ms
from collector_v4.storage import GraphStore


class LatestEligibleTimestampTests(unittest.TestCase):
    def test_latest_anchor_uses_quality_and_conflict_rules_across_hot_and_cold(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            graph = {
                "graph_id": "test_sessions",
                "series_id": "SHAD_RUBIKA_SESSIONS",
                "display_name": "Test Sessions",
                "query_file": "test.json",
                "itemid": "test-item",
            }
            store = GraphStore(graph, root=root / "data" / "graphs", initialize=True)

            with store._connect(store.hot_path) as conn:
                conn.executemany(
                    """INSERT INTO raw_points(
                        timestamp_ms,value,collected_at_utc,source_lag_seconds,
                        grid_status,query_hash,value_raw
                    ) VALUES(?,?,?,?,?,?,?)""",
                    [
                        (-1, 28_000_000.0, "2026-01-01T00:00:00Z", 0.0, "accepted", "negative", "28000000"),
                        (1_000_000, 30_000_000.0, "2026-01-01T00:00:00Z", 0.0, "accepted", "a", "30000000"),
                        (2_000_000, 31_000_000.0, "2026-01-01T00:00:00Z", 0.0, "historical_backfill", "b", "31000000"),
                        (3_000_000, 32_000_000.0, "2026-01-01T00:00:00Z", 0.0, "stale", "c", "32000000"),
                        (9_500_000, 33_000_000.0, "2026-01-01T00:00:00Z", 0.0, "accepted", "d", "33000000"),
                        (9_700_000, float("inf"), "2026-01-01T00:00:00Z", 0.0, "accepted", "e", "inf"),
                        (10_200_001, 34_000_000.0, "2026-01-01T00:00:00Z", 0.0, "accepted", "f", "34000000"),
                    ],
                )
                conn.execute(
                    "INSERT INTO conflicts(timestamp_ms,old_value,new_value,observed_at_utc) VALUES(?,?,?,?)",
                    (9_500_000, 32_000_000.0, 33_000_000.0, "2026-01-01T00:00:01Z"),
                )

            with store._connect(store.cold_path) as conn:
                conn.execute(
                    """INSERT INTO raw_points(
                        timestamp_ms,value,collected_at_utc,source_lag_seconds,
                        grid_status,query_hash,value_raw
                    ) VALUES(?,?,?,?,?,?,?)""",
                    (4_000_000, 29_000_000.0, "2026-01-01T00:00:00Z", 0.0, "historical_backfill", "g", "29000000"),
                )

            latest = latest_eligible_timestamp_ms(
                graph,
                project_root=root,
                now_ms=10_000_000,
            )
            self.assertEqual(latest, 4_000_000)
            previous = latest_eligible_timestamp_ms(
                graph,
                project_root=root,
                now_ms=10_000_000,
                before_ms=3_000_000,
            )
            self.assertEqual(previous, 2_000_000)

    def test_returns_none_when_both_stores_have_no_eligible_points(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            graph = {
                "graph_id": "empty_sessions",
                "series_id": "SHAD_RUBIKA_SESSIONS",
                "display_name": "Empty Sessions",
                "query_file": "test.json",
                "itemid": "empty-item",
            }
            GraphStore(graph, root=root / "data" / "graphs", initialize=True)
            self.assertIsNone(
                latest_eligible_timestamp_ms(graph, project_root=root, now_ms=10_000_000)
            )


if __name__ == "__main__":
    unittest.main()
