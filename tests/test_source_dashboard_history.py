"""Focused tests for the navigation-only Shad/Rubika history overview."""
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = PROJECT_ROOT / "web-dashboard"
if str(WEB_DIR) not in sys.path:
    sys.path.insert(0, str(WEB_DIR))

from dashboard_api.shad_rubika import _downsample as _downsample_minmax_history


class SourceDashboardHistoryTests(unittest.TestCase):
    def test_min_max_downsampling_preserves_endpoints_extremes_and_order(self):
        points = [
            {"timestamp_ms": index * 120_000, "value": (index % 37) - 18.0}
            for index in range(2_000)
        ]
        points[731]["value"] = -10_000.0
        points[1_423]["value"] = 20_000.0

        sampled = _downsample_minmax_history(points, maximum_points=160)

        self.assertLessEqual(len(sampled), 160)
        self.assertEqual(sampled[0], points[0])
        self.assertEqual(sampled[-1], points[-1])
        self.assertEqual(min(row["value"] for row in sampled), -10_000.0)
        self.assertEqual(max(row["value"] for row in sampled), 20_000.0)
        timestamps = [row["timestamp_ms"] for row in sampled]
        self.assertEqual(timestamps, sorted(timestamps))

    def test_short_history_is_returned_without_resampling(self):
        points = [
            {"timestamp_ms": 60_000, "value": 10.0},
            {"timestamp_ms": 180_000, "value": 7.0},
        ]
        self.assertEqual(_downsample_minmax_history(points, maximum_points=100), points)


if __name__ == "__main__":
    unittest.main()