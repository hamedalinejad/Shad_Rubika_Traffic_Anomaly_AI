from __future__ import annotations

import unittest

import numpy as np

from src.session_spike import compute_session_spike_signal


class SessionSpikeSignalTests(unittest.TestCase):
    def timestamps(self, count: int, *, gap_at: int | None = None) -> np.ndarray:
        values = 60_000 + np.arange(count, dtype=np.int64) * 120_000
        if gap_at is not None:
            values[gap_at:] += 120_000
        return values

    def test_detects_short_upward_spike_and_fast_return_as_two_directions(self):
        timestamps = self.timestamps(48)
        phase = np.arange(48, dtype=np.float64)
        values = 30_000_000 + 80_000 * np.sin(phase * 0.7)
        values[30] = 34_000_000
        values[31] = 30_100_000

        result = compute_session_spike_signal(timestamps, values)

        self.assertTrue(bool(result["spike_detected"][30]))
        self.assertEqual(result["spike_direction"][30], "UP")
        self.assertGreater(result["spike_score"][30], 3.0)
        self.assertTrue(bool(result["spike_detected"][31]))
        self.assertEqual(result["spike_direction"][31], "DOWN")
        self.assertLess(result["spike_score"][31], -3.0)

    def test_relative_impulses_are_comparable_at_different_session_levels(self):
        timestamps = self.timestamps(48)
        phase = np.arange(48, dtype=np.float64)

        values_19m = 19_000_000 + 40_000 * np.sin(phase * 0.7)
        values_19m[30] = 22_000_000
        values_19m[31] = 19_100_000

        values_30m = 30_000_000 + 40_000 * np.sin(phase * 0.7)
        values_30m[30] = 34_000_000
        values_30m[31] = 30_100_000

        lower = compute_session_spike_signal(timestamps, values_19m)
        higher = compute_session_spike_signal(timestamps, values_30m)

        self.assertTrue(bool(lower["spike_detected"][30]))
        self.assertTrue(bool(higher["spike_detected"][30]))
        self.assertLess(
            abs(float(lower["spike_score"][30]) - float(higher["spike_score"][30])),
            2.0,
        )

    def test_user_examples_are_detected_during_a_normal_one_million_step_ramp(self):
        timestamps = self.timestamps(32)

        # 19M -> 22M instead of the usual 20M, then a quick return to 21M.
        values_19m = 5_000_000 + np.arange(32, dtype=np.float64) * 1_000_000
        values_19m[15] = 22_000_000
        values_19m[16] = 21_000_000

        # 30M -> 34M instead of the usual 31M, then a quick return to 32M.
        values_30m = 16_000_000 + np.arange(32, dtype=np.float64) * 1_000_000
        values_30m[15] = 34_000_000
        values_30m[16] = 32_000_000

        lower = compute_session_spike_signal(timestamps, values_19m)
        higher = compute_session_spike_signal(timestamps, values_30m)

        self.assertTrue(bool(lower["spike_detected"][15]))
        self.assertEqual(lower["spike_direction"][15], "UP")
        self.assertTrue(bool(lower["spike_detected"][16]))
        self.assertEqual(lower["spike_direction"][16], "DOWN")
        self.assertTrue(bool(higher["spike_detected"][15]))
        self.assertEqual(higher["spike_direction"][15], "UP")
        self.assertTrue(bool(higher["spike_detected"][16]))
        self.assertEqual(higher["spike_direction"][16], "DOWN")
        self.assertLess(
            abs(float(lower["spike_score"][15]) - float(higher["spike_score"][15])),
            1.0,
        )

    def test_regular_one_million_step_ramp_is_not_flagged(self):
        timestamps = self.timestamps(60)
        values = 19_000_000 + np.arange(60, dtype=np.float64) * 1_000_000

        result = compute_session_spike_signal(timestamps, values)

        self.assertFalse(bool(result["spike_detected"].any()))

    def test_gap_resets_local_history_and_does_not_score_across_missing_slots(self):
        timestamps = self.timestamps(48, gap_at=30)
        values = np.full(48, 30_000_000.0)
        values[30] = 34_000_000.0
        values[31] = 30_100_000.0

        result = compute_session_spike_signal(timestamps, values)

        self.assertFalse(bool(result["spike_detected"][30]))
        self.assertFalse(bool(result["spike_detected"][31]))
        self.assertTrue(np.isnan(result["spike_score"][30]))
        self.assertTrue(np.isnan(result["spike_score"][31]))

    def test_future_changes_do_not_change_a_past_spike_score(self):
        timestamps = self.timestamps(48)
        values = np.full(48, 30_000_000.0)
        values[30] = 34_000_000.0
        values[31] = 30_100_000.0
        first = compute_session_spike_signal(timestamps, values)

        altered_future = values.copy()
        altered_future[32:] = 90_000_000.0
        second = compute_session_spike_signal(timestamps, altered_future)

        self.assertEqual(first["spike_score"][30], second["spike_score"][30])
        self.assertEqual(first["spike_direction"][30], second["spike_direction"][30])


if __name__ == "__main__":
    unittest.main()
