"""Regression tests for the causal Formula V3 Level mask."""
import unittest

import numpy as np
import pandas as pd

from src.baseline_v3_model import build_formula_v3_walk_forward


class FormulaV3LevelMaskTests(unittest.TestCase):
    def test_persistent_thirty_percent_shift_is_winsorized_then_learned(self):
        grid_ms = 120_000
        day_ms = 86_400_000
        total_days = 70
        count = total_days * day_ms // grid_ms
        timestamps = 60_000 + np.arange(count, dtype=np.int64) * grid_ms

        # A stable signal with a +30% regime shift during the final four days.
        values = np.full(count, 1_000.0, dtype=np.float64)
        shift_index = count - (4 * day_ms // grid_ms)
        values[shift_index:] = 1_300.0
        frame = pd.DataFrame({
            "series_id": "SHAD_RUBIKA_TRAFFIC",
            "baseline_slot_timestamp_ms": timestamps,
            "value": values,
        })
        result, metadata = build_formula_v3_walk_forward(
            frame,
            config={
                "history_weeks": 6,
                "window_radius_slots": 3,
                "minimum_reference_samples": 18,
                "minimum_reference_weeks": 4,
                "minimum_level_samples": 180,
                "sigma_floor": 0.07,
                "level_window_hours": 24,
                "level_exclusion_hours": 2,
                "calibration_days": 14,
                "minimum_calibration_coverage_ratio": 0.95,
                "reference_workers": 1,
                "reference_chunk_rows": 10_000,
            },
        )

        # The first shifted points remain anomalies; bounded residuals then
        # let the causal median Level follow a sustained change without being
        # permanently pinned to the old Base.
        first_shift = result.iloc[shift_index]
        settled = result.iloc[-(36 * 60 // 2):]
        expected_log_shift = np.log1p(1_300.0) - np.log1p(1_000.0)
        self.assertGreater(float(first_shift["z"]), 3.0)
        self.assertGreater(float(settled["level"].median()), 0.20)
        self.assertLess(
            abs(float(result.iloc[-1]["level"]) - expected_log_shift),
            0.02,
        )
        self.assertGreaterEqual(int(settled["level_sample_count"].median()), 180)
        self.assertTrue(settled["status"].eq("READY").all())
        self.assertLess(abs(float(result.iloc[-1]["z"])), 1.0)
        self.assertGreater(metadata["diagnostics"]["level_prior_winsorized"], 0)
        self.assertIn("winsorized", metadata["level_mask"])

    def test_small_in_band_level_shift_remains_adaptive(self):
        grid_ms = 120_000
        day_ms = 86_400_000
        total_days = 70
        count = total_days * day_ms // grid_ms
        timestamps = 60_000 + np.arange(count, dtype=np.int64) * grid_ms
        rng = np.random.default_rng(42)
        values = 1_000.0 * np.exp(rng.normal(0.0, 0.015, size=count))
        values[-(4 * day_ms // grid_ms):] *= 1.05
        frame = pd.DataFrame({
            "series_id": "SHAD_RUBIKA_TRAFFIC",
            "baseline_slot_timestamp_ms": timestamps,
            "value": values,
        })
        result, metadata = build_formula_v3_walk_forward(
            frame,
            config={
                "history_weeks": 6,
                "window_radius_slots": 3,
                "minimum_reference_samples": 18,
                "minimum_reference_weeks": 4,
                "minimum_level_samples": 180,
                "series_overrides": {
                    "SHAD_RUBIKA_TRAFFIC": {"outer_band_multiplier": 1.5}
                },
                "sigma_floor": 0.07,
                "level_window_hours": 24,
                "level_exclusion_hours": 2,
                "calibration_days": 14,
                "minimum_calibration_coverage_ratio": 0.95,
                "reference_workers": 1,
                "reference_chunk_rows": 10_000,
            },
        )
        settled = result.iloc[-(36 * 60 // 2):]
        self.assertGreater(float(settled["level"].median()), 0.02)
        self.assertLess(abs(float(result.iloc[-1]["z"])), 1.5)
        self.assertEqual(result.iloc[-1]["status"], "READY")

        calibration_index = pd.to_datetime(result["timestamp_ms"], unit="ms", utc=True)
        abs_z = pd.to_numeric(result["abs_z"], errors="coerce").to_numpy(dtype=np.float64)
        past_inliers = pd.Series(
            np.where(np.isfinite(abs_z) & (abs_z < 3.0), abs_z, np.nan),
            index=calibration_index,
        )
        base_q80 = float(
            past_inliers.rolling("14D", min_periods=1, closed="left")
            .quantile(0.80).iloc[-1]
        )
        self.assertGreater(base_q80, 0.0)
        self.assertAlmostEqual(float(result.iloc[-1]["m80"]), base_q80 * 1.5, places=8)
        self.assertAlmostEqual(metadata["diagnostics"]["outer_band_multiplier"], 1.5)

    def test_outer_band_multiplier_rejects_invalid_values(self):
        frame = pd.DataFrame({
            "series_id": ["SHAD_RUBIKA_TRAFFIC"],
            "baseline_slot_timestamp_ms": [60_000],
            "value": [100.0],
        })
        for invalid in (0.9, 3.01, True, float("nan")):
            with self.subTest(multiplier=invalid):
                with self.assertRaisesRegex(ValueError, "outer_band_multiplier"):
                    build_formula_v3_walk_forward(
                        frame,
                        config={
                            "series_overrides": {
                                "SHAD_RUBIKA_TRAFFIC": {
                                    "outer_band_multiplier": invalid
                                }
                            }
                        },
                    )

    def test_isolated_spike_does_not_become_a_persistent_level_shift(self):
        grid_ms = 120_000
        day_ms = 86_400_000
        total_days = 70
        count = total_days * day_ms // grid_ms
        timestamps = 60_000 + np.arange(count, dtype=np.int64) * grid_ms
        values = np.full(count, 1_000.0, dtype=np.float64)
        values[-1] = 5_000.0
        frame = pd.DataFrame({
            "series_id": "SHAD_RUBIKA_SESSIONS",
            "baseline_slot_timestamp_ms": timestamps,
            "value": values,
        })
        result, _ = build_formula_v3_walk_forward(
            frame,
            config={
                "history_weeks": 6,
                "window_radius_slots": 3,
                "minimum_reference_samples": 18,
                "minimum_reference_weeks": 4,
                "minimum_level_samples": 180,
                "sigma_floor": 0.07,
                "level_window_hours": 24,
                "level_exclusion_hours": 2,
                "calibration_days": 14,
                "minimum_calibration_coverage_ratio": 0.95,
                "reference_workers": 1,
                "reference_chunk_rows": 10_000,
            },
        )
        self.assertLess(float(result.iloc[-2]["level"]), 0.02)
        self.assertGreater(float(result.iloc[-1]["value_raw"]), float(result.iloc[-1]["upper_80"]))


if __name__ == "__main__":
    unittest.main()
