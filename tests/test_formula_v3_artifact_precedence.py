from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web-dashboard"
if str(WEB) not in sys.path:
    sys.path.insert(0, str(WEB))

from dashboard_api import formula_v3_shadow


class FormulaV3DashboardArtifactPrecedenceTests(unittest.TestCase):
    def test_dashboard_uses_live_recomputed_points_and_never_substitutes_saved_artifact(self):
        timestamp = 1_800_000_060_000
        live_point = {
            "timestamp_ms": timestamp,
            "status": "READY",
            "expected": 31_000_000.0,
            "z": 0.25,
        }
        stale_artifact_point = {
            "timestamp_ms": timestamp,
            "status": "READY",
            "expected": 44_000_000.0,
            "z": 9.5,
        }
        mocked_live = {
            "SHAD_RUBIKA_SESSIONS": {
                "status": "shadow_ready",
                "source": "collector_v4_sqlite_recomputed",
                "points": [live_point],
                "historical_artifact_points": [stale_artifact_point],
                "historical_artifact_source": "historical_artifact",
                "historical_artifact_id": "old-run",
            }
        }
        payload = {"series_timestamps": {"SHAD_RUBIKA_SESSIONS": [timestamp]}}

        with patch.object(formula_v3_shadow, "build_live_formula_v3_shadow", return_value=mocked_live):
            result = formula_v3_shadow._shadow_curves_payload(payload)

        item = result["items"]["SHAD_RUBIKA_SESSIONS"]
        self.assertEqual(result["mode"], "live_formula_v3")
        self.assertEqual(item["points"], [live_point])
        self.assertEqual(item["points"][0]["expected"], 31_000_000.0)
        self.assertEqual(item["dashboard_model_source"], "collector_v4_sqlite_recomputed_current_config")
        self.assertNotIn("historical_artifact_points", item)
        self.assertNotIn("historical_artifact_source", item)
        self.assertNotIn("historical_artifact_id", item)

    def test_live_warmup_is_not_replaced_by_an_old_ready_artifact(self):
        timestamp = 1_800_000_060_000
        warmup_point = {"timestamp_ms": timestamp, "status": "INSUFFICIENT_LEVEL", "expected": None}
        stale_artifact_point = {"timestamp_ms": timestamp, "status": "READY", "expected": 44_000_000.0}
        mocked_live = {
            "SHAD_RUBIKA_SESSIONS": {
                "status": "shadow_warmup",
                "source": "collector_v4_sqlite_recomputed",
                "points": [warmup_point],
                "historical_artifact_points": [stale_artifact_point],
            }
        }
        payload = {"series_timestamps": {"SHAD_RUBIKA_SESSIONS": [timestamp]}}

        with patch.object(formula_v3_shadow, "build_live_formula_v3_shadow", return_value=mocked_live):
            result = formula_v3_shadow._shadow_curves_payload(payload)

        item = result["items"]["SHAD_RUBIKA_SESSIONS"]
        self.assertEqual(result["mode"], "shadow_only")
        self.assertEqual(item["points"], [warmup_point])
        self.assertEqual(item["points"][0]["status"], "INSUFFICIENT_LEVEL")
        self.assertNotIn("historical_artifact_points", item)


if __name__ == "__main__":
    unittest.main()
