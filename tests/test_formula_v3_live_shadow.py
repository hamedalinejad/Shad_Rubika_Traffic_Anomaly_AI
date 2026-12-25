"""Focused contract tests for the Formula v3 live Shadow helpers."""
import csv
import hashlib
import json
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = PROJECT_ROOT / "web-dashboard"
if str(WEB_DIR) not in sys.path:
    sys.path.insert(0, str(WEB_DIR))

from dashboard_api.web_dashboard_live_formula_v3 import (
    _build_frozen_reference_points,
    _cache_connection,
    _historical_artifact_rows,
    _latest_ready_artifact_anchor,
    _normalise_observations,
    _read_cached,
    _safe_point,
    _write_cached,
    _slot,
    build_live_formula_v3_shadow,
)


class FormulaV3LiveShadowTests(unittest.TestCase):
    def test_two_minute_grid_phase_is_preserved(self):
        self.assertEqual(_slot(60_000), 60_000)
        self.assertEqual(_slot(180_000), 180_000)
        self.assertEqual(_slot(120_000), 60_000)
        self.assertEqual(_slot(240_000), 180_000)
        # Exact Collector milliseconds are intentionally retained separately;
        # artifact joins must use the same canonical slot for delayed samples.
        self.assertEqual(_slot(70_000), 60_000)
        self.assertEqual(_slot(170_000), 180_000)
        self.assertEqual(_slot(190_000), 180_000)

    def test_interpolated_and_conflicting_rows_are_skipped_and_valid_slot_duplicates_dedupe(self):
        frame = _normalise_observations([
            {"source_ts": 60_000, "raw_value": 10, "grid_status": "unknown"},
            {"source_ts": 180_000, "raw_value": 11, "grid_status": "interpolated"},
            {"source_ts": 180_001, "raw_value": 12, "grid_status": "unknown"},
            {"source_ts": 180_002, "raw_value": 13, "grid_status": "unknown"},
            {"source_ts": 300_000, "raw_value": 14, "grid_status": "unknown"},
            {"source_ts": 420_000, "raw_value": 15, "grid_status": "conflict"},
        ])
        self.assertEqual(frame["baseline_slot_timestamp_ms"].tolist(), [60_000, 180_000, 300_000])
        self.assertEqual(frame["value"].tolist(), [10.0, 13.0, 14.0])

    def test_frozen_historical_reference_projects_saved_v3_parameters_onto_live_data(self):
        grid_ms = 120_000
        day_ms = 86_400_000
        week_ms = 7 * day_ms
        live_timestamp = 80 * week_ms + 60_000
        artifact_rows = []

        # Create all 42 exact seasonal reference candidates from the saved artifact.
        for week in range(1, 7):
            for offset in range(-3, 4):
                timestamp = live_timestamp - week * week_ms + offset * grid_ms
                artifact_rows.append({
                    "source_ts": timestamp,
                    "raw_value": 100.0 + week * 0.1 + offset * 0.01,
                    "grid_status": "unknown",
                    "artifact_status": "",
                    "level": None,
                    "m50": None,
                    "m80": None,
                })

        # The latest READY historical row supplies the fixed Level and quantiles.
        anchor_timestamp = live_timestamp - 60 * grid_ms
        artifact_rows.append({
            "source_ts": anchor_timestamp,
            "raw_value": 105.0,
            "grid_status": "unknown",
            "artifact_status": "READY",
            "level": 0.08,
            "m50": 0.50,
            "m80": 1.10,
            "level_sample_count": 700,
            "calibration_sample_count": 9_800,
        })

        # An interpolated candidate must not be used to calculate the weekly Base.
        artifact_rows[0]["grid_status"] = "interpolated"

        anchor = _latest_ready_artifact_anchor(artifact_rows)
        self.assertIsNotNone(anchor)
        self.assertEqual(anchor["timestamp_ms"], anchor_timestamp)
        self.assertEqual(anchor["level"], 0.08)
        self.assertEqual(anchor["m50"], 0.50)
        self.assertEqual(anchor["m80"], 1.10)

        live_rows = [{
            "source_ts": live_timestamp,
            "raw_value": 130.0,
            "grid_status": "unknown",
        }]
        points, metadata = _build_frozen_reference_points(
            [live_timestamp],
            artifact_rows,
            live_rows,
            {"sigma_floor": 0.07},
            anchor,
        )

        self.assertEqual(metadata["mode"], "frozen_historical_v3_test_only")
        self.assertEqual(metadata["status"], "available")
        self.assertTrue(metadata["not_operational_ready"])
        self.assertEqual(metadata["anchor_timestamp_ms"], anchor_timestamp)
        self.assertEqual(len(points), 1)
        point = points[0]
        self.assertEqual(point["status"], "FROZEN_TEST")
        self.assertEqual(point["timestamp_ms"], live_timestamp)
        self.assertEqual(point["actual"], 130.0)
        self.assertIsNotNone(point["expected"])
        self.assertIsNotNone(point["lower_50"])
        self.assertIsNotNone(point["upper_50"])
        self.assertIsNotNone(point["lower_80"])
        self.assertIsNotNone(point["upper_80"])
        self.assertEqual(point["reference_count"], 41)
        self.assertEqual(point["level"], 0.08)
        self.assertEqual(point["m50"], 0.50)
        self.assertEqual(point["m80"], 1.10)
        self.assertEqual(point["anchor_timestamp_ms"], anchor_timestamp)
        self.assertNotEqual(point["status"], "READY")

    def test_frozen_historical_reference_requires_ready_artifact_anchor(self):
        points, metadata = _build_frozen_reference_points(
            [60_000],
            [{"source_ts": 1, "raw_value": 10.0, "grid_status": "unknown"}],
            [],
            {"sigma_floor": 0.07},
        )

        self.assertEqual(points, [])
        self.assertEqual(metadata["status"], "unavailable")
        self.assertTrue(metadata["not_operational_ready"])

    def test_historical_artifact_loader_accepts_worker_series_artifact_path(self):
        with tempfile.TemporaryDirectory() as temporary:
            project_root = Path(temporary)
            run_dir = (
                project_root / "data" / "reports" / "baseline_builder"
                / "2026-11-27" / "200951_007eb20f"
            )
            artifact_dir = project_root / "data" / "reports" / "shad_sessions"
            run_dir.mkdir(parents=True)
            artifact_dir.mkdir(parents=True)
            artifact = artifact_dir / "baseline_v3_walk_forward_9847004bca.csv"

            with artifact.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=[
                    "timestamp_ms", "value_raw", "level", "m50", "m80",
                    "level_sample_count", "calibration_sample_count", "status",
                ])
                writer.writeheader()
                writer.writerow({
                    "timestamp_ms": 60_000, "value_raw": 100,
                    "level": 0.02, "m50": 0.4, "m80": 0.9,
                    "level_sample_count": 700, "calibration_sample_count": 9800,
                    "status": "CALIBRATION_WARMUP",
                })
                writer.writerow({
                    "timestamp_ms": 180_000, "value_raw": 110,
                    "level": 0.08, "m50": 0.5, "m80": 1.1,
                    "level_sample_count": 720, "calibration_sample_count": 9800,
                    "status": "READY",
                })

            digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
            # This is the Windows-style relative path persisted by BaselineWorker.
            worker_path = str(artifact.relative_to(project_root)).replace("/", "\\")
            (run_dir / "manifest.json").write_text(json.dumps({
                "status": "COMPLETED",
                "run_id": "200951_007eb20f",
                "panels": [{
                    "status": "COMPLETED",
                    "series_id": "SHAD_RUBIKA_SESSIONS",
                    "panel_folder": "shad_sessions",
                    "baseline_file": worker_path,
                    "baseline_artifact_sha256": digest,
                }],
            }), encoding="utf-8")

            rows, source, relative_path = _historical_artifact_rows(
                project_root, "SHAD_RUBIKA_SESSIONS", 300_000
            )

            self.assertEqual(len(rows), 2)
            self.assertEqual(source, "saved_formula_v3_artifact:" + digest)
            self.assertEqual(relative_path, str(artifact.relative_to(project_root)))
            anchor = _latest_ready_artifact_anchor(rows)
            self.assertIsNotNone(anchor)
            self.assertEqual(anchor["timestamp_ms"], 180_000)
            self.assertEqual(anchor["level"], 0.08)
            self.assertEqual(anchor["m50"], 0.5)
            self.assertEqual(anchor["m80"], 1.1)

    def test_live_shadow_reads_only_collector_v4_hot_cold_stores(self):
        from collector_v4.storage import GraphStore

        with tempfile.TemporaryDirectory() as temporary:
            project_root = Path(temporary)
            (project_root / "config").mkdir()
            (project_root / "collector_v4").mkdir()
            (project_root / "data").mkdir()

            grid_ms = 120_000
            week_ms = 7 * 86_400_000
            live_timestamp = 80 * week_ms + 60_000
            graphs = [
                {
                    "graph_id": "shad_rubika_sessions",
                    "display_name": "Shad/Rubika Sessions",
                    "series_id": "SHAD_RUBIKA_SESSIONS",
                    "query_file": "config/queries/shad_sessions_query.json",
                    "itemid": "771818",
                },
                {
                    "graph_id": "shad_rubika_traffic",
                    "display_name": "Shad/Rubika Traffic",
                    "series_id": "SHAD_RUBIKA_TRAFFIC",
                    "query_file": "config/queries/shad_traffic_query.json",
                    "itemid": "771910",
                },
            ]
            (project_root / "collector_v4" / "registry.json").write_text(
                json.dumps({"graphs": graphs}), encoding="utf-8"
            )
            (project_root / "config" / "baseline.json").write_text(json.dumps({
                "algorithm": {"formula_v3": {
                    "enabled": True,
                    "history_weeks": 6,
                    "window_radius_slots": 3,
                    "sigma_floor": 0.07,
                    "level_window_hours": 24,
                    "level_exclusion_hours": 2,
                    "calibration_days": 14,
                    "minimum_calibration_coverage_ratio": 0.95,
                    "preview_only": True,
                    "reference_workers": 1,
                    "reference_chunk_rows": 1000,
                }},
            }), encoding="utf-8")

            for graph in graphs:
                store = GraphStore(graph, root=project_root / "data" / "graphs")
                with sqlite3.connect(str(store.hot_path)) as connection:
                    connection.execute(
                        """
                        INSERT INTO raw_points(
                            timestamp_ms, value, value_raw, collected_at_utc,
                            source_lag_seconds, grid_status, query_hash
                        ) VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            live_timestamp,
                            130.0,
                            "130",
                            "2026-12-01T00:00:00Z",
                            0.0,
                            "historical_backfill",
                            "v4-test",
                        ),
                    )

            results = build_live_formula_v3_shadow(
                {
                    "SHAD_RUBIKA_SESSIONS": [live_timestamp],
                    "SHAD_RUBIKA_TRAFFIC": [live_timestamp],
                },
                project_root,
            )

            for series_id in ("SHAD_RUBIKA_SESSIONS", "SHAD_RUBIKA_TRAFFIC"):
                with self.subTest(series_id=series_id):
                    result = results[series_id]
                    self.assertEqual(result["source"], "collector_v4_sqlite_recomputed")
                    self.assertEqual(result["historical_context_rows"], 1)
                    self.assertEqual(result["collector_v4_rows"], 1)
                    self.assertEqual(result["frozen_reference_meta"]["status"], "unavailable")
                    self.assertEqual(len(result["points"]), 1)
                    point = result["points"][0]
                    self.assertEqual(point["timestamp_ms"], live_timestamp)
                    self.assertNotEqual(point["status"], "READY")
                    if series_id == "SHAD_RUBIKA_SESSIONS":
                        self.assertIn("spike_score", point)
                        self.assertIn("spike_detected", point)
                        self.assertFalse(point["spike_detected"])

            # A second refresh with unchanged Collector revisions must not scan
            # the 84-day source history again; the revision token is the cache gate.
            with patch(
                "dashboard_api.web_dashboard_live_formula_v3.read_graph_points",
                side_effect=AssertionError("cache preflight should bypass full history read"),
            ):
                cached_results = build_live_formula_v3_shadow(
                    {
                        "SHAD_RUBIKA_SESSIONS": [live_timestamp],
                        "SHAD_RUBIKA_TRAFFIC": [live_timestamp],
                    },
                    project_root,
                )
            for series_id in ("SHAD_RUBIKA_SESSIONS", "SHAD_RUBIKA_TRAFFIC"):
                with self.subTest(cached_series_id=series_id):
                    cached = cached_results[series_id]
                    self.assertEqual(cached["source"], "collector_v4_revision_cache")
                    self.assertTrue(cached["formula_v3"]["diagnostics"]["cache_preflight_hit"])
                    self.assertEqual(cached["points"][0]["timestamp_ms"], live_timestamp)
                    if series_id == "SHAD_RUBIKA_SESSIONS":
                        self.assertIn("spike_score", cached["points"][0])
                        self.assertIn("spike_detected", cached["points"][0])

    def test_frozen_reference_does_not_claim_live_validation_without_exact_v4_value(self):
        grid_ms = 120_000
        week_ms = 7 * 86_400_000
        live_timestamp = 80 * week_ms + 60_000
        artifact_rows = []
        for week in range(1, 7):
            for offset in range(-3, 4):
                artifact_rows.append({
                    "source_ts": live_timestamp - week * week_ms + offset * grid_ms,
                    "raw_value": 100.0 + week + offset * 0.01,
                    "grid_status": "unknown",
                })
        anchor = {
            "timestamp_ms": live_timestamp - 60 * grid_ms,
            "level": 0.08,
            "m50": 0.5,
            "m80": 1.1,
            "level_sample_count": 700,
            "calibration_sample_count": 9800,
        }
        points, metadata = _build_frozen_reference_points(
            [live_timestamp], artifact_rows, [], {"sigma_floor": 0.07}, anchor
        )
        self.assertEqual(metadata["status"], "live_value_missing")
        self.assertEqual(metadata["live_matched_points"], 0)
        self.assertEqual(len(points), 1)
        self.assertEqual(points[0]["status"], "FROZEN_LIVE_VALUE_MISSING")


    def test_live_cache_migrates_diagnostics_and_round_trips_calibration_quantiles(self):
        with tempfile.TemporaryDirectory() as temporary:
            cache_path = Path(temporary) / "formula_v3_live_cache.sqlite"
            with sqlite3.connect(str(cache_path)) as connection:
                connection.execute(
                    """
                    CREATE TABLE formula_v3_live_cache (
                        series_id TEXT PRIMARY KEY,
                        fingerprint TEXT NOT NULL,
                        points_json TEXT NOT NULL,
                        updated_at_utc TEXT NOT NULL
                    )
                    """
                )

            timestamp = 60_000
            fingerprint = "test-fingerprint"
            point = {
                "timestamp_ms": timestamp,
                "status": "READY",
                "m50": 0.62,
                "m80": 1.18,
                "abs_z": 0.91,
                "reference_count": 42,
                "reference_week_count": 6,
                "level_sample_count": 700,
                "calibration_sample_count": 9_800,
            }
            diagnostics = {
                "rows_input": 60_383,
                "reference_count_median": 41.5,
                "level_sample_count_median": 702.0,
                "calibration_sample_count_median": 9_900.0,
                "reference_compute_seconds": 0.45,
            }

            _write_cached(
                cache_path,
                "SHAD_RUBIKA_TRAFFIC",
                fingerprint,
                [point],
                diagnostics,
            )
            cached = _read_cached(
                cache_path,
                "SHAD_RUBIKA_TRAFFIC",
                fingerprint,
                [timestamp],
            )

            self.assertIsNotNone(cached)
            cached_points, cached_diagnostics = cached
            self.assertEqual(cached_points[0]["m50"], 0.62)
            self.assertEqual(cached_points[0]["m80"], 1.18)
            self.assertEqual(cached_points[0]["abs_z"], 0.91)
            self.assertEqual(cached_diagnostics["rows_input"], 60_383)
            self.assertEqual(cached_diagnostics["reference_count_median"], 41.5)

            with _cache_connection(cache_path) as connection:
                columns = {
                    str(row[1])
                    for row in connection.execute("PRAGMA table_info(formula_v3_live_cache)")
                }
            self.assertIn("diagnostics_json", columns)

    def test_safe_point_preserves_point_in_time_calibration_diagnostics(self):
        source = {
            "timestamp_ms": 60_000,
            "expected": 120.0,
            "lower_50": 110.0,
            "upper_50": 130.0,
            "lower_80": 100.0,
            "upper_80": 140.0,
            "z": 0.75,
            "abs_z": 0.75,
            "base": 4.0,
            "level": 0.1,
            "sigma": 0.07,
            "residual": 0.12,
            "clean_residual": 0.1,
            "expected_log1p": 4.1,
            "value_log1p": 4.15,
            "m50": 0.55,
            "m80": 1.12,
            "outer_band_multiplier": 1.73,
            "reference_count": 42,
            "reference_week_count": 6,
            "level_sample_count": 700,
            "calibration_sample_count": 10_000,
            "benchmark_last_week": 118.0,
            "status": "READY",
        }
        point = _safe_point(source)
        self.assertEqual(point["m50"], 0.55)
        self.assertEqual(point["m80"], 1.12)
        self.assertEqual(point["outer_band_multiplier"], 1.73)
        self.assertEqual(point["reference_week_count"], 6)
        self.assertEqual(point["calibration_sample_count"], 10_000)
        self.assertEqual(point["benchmark_last_week"], 118.0)




if __name__ == "__main__":
    unittest.main()
