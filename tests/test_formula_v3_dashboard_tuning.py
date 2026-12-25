"""Regression checks for the conservative Shad/Rubika Formula V3 dashboard tuning."""
from __future__ import annotations

import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from src.baseline_v3_model import build_formula_v3_walk_forward

ROOT = Path(__file__).resolve().parents[1]



class FormulaV3DashboardTuningTests(unittest.TestCase):
    def test_sessions_restores_last_stable_profile_and_traffic_remains_unchanged(self):
        config = json.loads((ROOT / "config" / "baseline.json").read_text(encoding="utf-8"))
        overrides = config["algorithm"]["formula_v3"]["series_overrides"]
        sessions = overrides["SHAD_RUBIKA_SESSIONS"]
        traffic = overrides["SHAD_RUBIKA_TRAFFIC"]

        self.assertEqual(sessions["level_window_hours"], 1)
        self.assertEqual(sessions["level_exclusion_hours"], 0.25)
        self.assertEqual(sessions["minimum_level_samples"], 20)
        self.assertEqual(sessions["outer_band_multiplier"], 1.10)
        self.assertEqual(traffic["outer_band_multiplier"], 1.10)
        self.assertEqual(traffic["level_window_hours"], 1)
        self.assertEqual(traffic["level_exclusion_hours"], 0.25)
        self.assertEqual(traffic["minimum_level_samples"], 20)

    def test_sessions_level_window_and_exclusion_match_last_stable_profile(self):
        config = json.loads((ROOT / "config" / "baseline.json").read_text(encoding="utf-8"))
        sessions = config["algorithm"]["formula_v3"]["series_overrides"]["SHAD_RUBIKA_SESSIONS"]
        traffic = config["algorithm"]["formula_v3"]["series_overrides"]["SHAD_RUBIKA_TRAFFIC"]

        self.assertEqual(sessions["level_window_hours"], 1)
        self.assertEqual(sessions["level_exclusion_hours"], 0.25)
        self.assertEqual(sessions["minimum_level_samples"], 20)
        self.assertEqual(sessions["outer_band_multiplier"], 1.10)
        self.assertEqual(traffic["level_window_hours"], 1)
        self.assertEqual(traffic["level_exclusion_hours"], 0.25)
        self.assertEqual(traffic["outer_band_multiplier"], 1.10)

    def test_sessions_restored_level_profile_has_expected_causal_response(self):
        grid_ms = 120_000
        count = 90 * 86_400_000 // grid_ms
        timestamps = 60_000 + np.arange(count, dtype=np.int64) * grid_ms
        phase = np.arange(count, dtype=np.float64)
        rng = np.random.default_rng(42)
        noise = rng.normal(0.0, 0.008, count)
        log_values = (
            np.log1p(30_000_000.0)
            + 0.10 * np.sin(2 * np.pi * phase / 720)
            + 0.025 * np.sin(2 * np.pi * phase / (7 * 720))
            + noise
        )
        shift_index = 80 * 720
        log_values[shift_index:] += np.log(1.15)
        frame = pd.DataFrame({
            "series_id": "SHAD_RUBIKA_SESSIONS",
            "baseline_slot_timestamp_ms": timestamps,
            "value": np.expm1(log_values),
        })
        current_config = json.loads((ROOT / "config" / "baseline.json").read_text(encoding="utf-8"))["algorithm"]["formula_v3"]
        output, metadata = build_formula_v3_walk_forward(frame, config=current_config)
        level = output["level"].to_numpy(dtype=np.float64)
        before = float(np.nanmedian(level[shift_index - 30:shift_index - 5]))
        after = float(np.nanmedian(level[shift_index + 180:shift_index + 240]))
        target = before + (after - before) * 0.5
        crossed = np.flatnonzero(level[shift_index:] >= target)
        response_minutes = int(crossed[0]) * 2 if len(crossed) else None

        self.assertIsNotNone(response_minutes)
        self.assertGreaterEqual(response_minutes, 35)
        self.assertLessEqual(response_minutes, 55)
        self.assertEqual(metadata["diagnostics"]["effective_level_parameters"], {
            "window_hours": 1.0,
            "exclusion_hours": 0.25,
            "minimum_samples": 20,
        })
        self.assertEqual(metadata["diagnostics"]["outer_band_multiplier"], 1.10)

    def test_110_percent_multiplier_changes_only_effective_outer_band(self):
        grid_ms = 120_000
        day_ms = 86_400_000
        count = 70 * day_ms // grid_ms
        timestamps = 60_000 + np.arange(count, dtype=np.int64) * grid_ms
        rng = np.random.default_rng(20261213)
        values = 1_000.0 * np.exp(rng.normal(0.0, 0.018, size=count))
        frame = pd.DataFrame({
            "series_id": "SHAD_RUBIKA_TRAFFIC",
            "baseline_slot_timestamp_ms": timestamps,
            "value": values,
        })
        common = {
            "history_weeks": 6,
            "window_radius_slots": 3,
            "minimum_reference_samples": 18,
            "minimum_reference_weeks": 4,
            "minimum_level_samples": 20,
            "sigma_floor": 0.07,
            "level_window_hours": 1,
            "level_exclusion_hours": 0.25,
            "calibration_days": 14,
            "minimum_calibration_coverage_ratio": 0.95,
            "reference_workers": 1,
            "reference_chunk_rows": 10_000,
        }
        base, _ = build_formula_v3_walk_forward(
            frame, config={**common, "series_overrides": {
                "SHAD_RUBIKA_TRAFFIC": {"outer_band_multiplier": 1.0}
            }}
        )
        widened, metadata = build_formula_v3_walk_forward(
            frame, config={**common, "series_overrides": {
                "SHAD_RUBIKA_TRAFFIC": {"outer_band_multiplier": 1.10}
            }}
        )

        self.assertListEqual(base["status"].tolist(), widened["status"].tolist())
        for column in ("base", "level", "sigma", "expected", "expected_log1p", "z", "m50", "lower_50", "upper_50"):
            np.testing.assert_allclose(
                widened[column].to_numpy(dtype=np.float64),
                base[column].to_numpy(dtype=np.float64),
                rtol=0.0,
                atol=1e-12,
                equal_nan=True,
                err_msg=f"outer widening must not change {column}",
            )
        ready = widened["status"].eq("READY")
        self.assertGreater(int(ready.sum()), 0)
        np.testing.assert_allclose(
            widened.loc[ready, "m80"].to_numpy(dtype=np.float64),
            base.loc[ready, "m80"].to_numpy(dtype=np.float64) * 1.10,
            rtol=1e-10,
            atol=1e-12,
        )
        self.assertTrue((widened.loc[ready, "lower_80"] <= base.loc[ready, "lower_80"]).all())
        self.assertTrue((widened.loc[ready, "upper_80"] >= base.loc[ready, "upper_80"]).all())
        self.assertEqual(metadata["diagnostics"]["outer_band_multiplier"], 1.10)

    def test_expected_and_observed_chart_axis_titles_are_removed_but_legend_remains(self):
        source = (ROOT / "web-dashboard" / "src" / "FormulaV3AnalysisChart.tsx").read_text(encoding="utf-8")
        self.assertNotIn('title: "Expected"', source)
        self.assertNotIn('title: "Observed"', source)
        self.assertIn('Observed</button>', source)
        self.assertIn('Expected</button>', source)

    def test_z_chart_is_larger_and_linked_zoom_controls_are_present(self):
        source = (ROOT / "web-dashboard" / "src" / "FormulaV3AnalysisChart.tsx").read_text(encoding="utf-8")
        css = (ROOT / "web-dashboard" / "src" / "FormulaV3AnalysisChart.css").read_text(encoding="utf-8")
        self.assertIn("height: 180", source)
        self.assertIn("height:180px", css)
        self.assertIn("const zoomTime =", source)
        self.assertIn("Zoom −", source)
        self.assertIn("Zoom +", source)
        self.assertIn("Fit Y", source)

    def test_pointer_updates_do_not_rebuild_chart_data_or_validation_metrics(self):
        source = (ROOT / "web-dashboard" / "src" / "FormulaV3AnalysisChart.tsx").read_text(encoding="utf-8")
        self.assertIn("const drawable = useMemo", source)
        self.assertIn("const validation = useMemo", source)
        self.assertIn("const canUseLogScale = useMemo", source)


    def test_z_diagnostic_mismatch_counts_are_returned_and_destructured(self):
        source = (ROOT / "web-dashboard" / "src" / "FormulaV3AnalysisChart.tsx").read_text(encoding="utf-8")
        validation_start = source.index("const validation = useMemo")
        return_start = source.index("return {", validation_start)
        return_end = source.index("}, [chartRows, frozenMode])", return_start)
        returned = source[return_start:return_end]
        destructure_start = source.index("const {", return_end)
        destructure_end = source.index("} = validation", destructure_start)
        destructured = source[destructure_start:destructure_end]

        for field in ("zRecomputeMismatches", "zBand80ParityMismatches"):
            with self.subTest(field=field):
                self.assertIn(field, returned)
                self.assertIn(field, destructured)

    def test_chart_toolbar_exposes_safe_time_pan_and_grouped_controls(self):
        source = (ROOT / "web-dashboard" / "src" / "FormulaV3AnalysisChart.tsx").read_text(encoding="utf-8")
        self.assertIn("const panTime =", source)
        self.assertIn('aria-label="Pan time window left"', source)
        self.assertIn('aria-label="Pan time window right"', source)
        self.assertIn('role="toolbar"', source)
        self.assertIn('className="formula-v3-control-group"', source)


    def test_24_hour_live_window_and_full_requested_chart_range_are_preserved(self):
        page = (ROOT / "web-dashboard" / "src" / "SourceDashboardPage.tsx").read_text(encoding="utf-8")
        api = (ROOT / "web-dashboard" / "dashboard_api" / "shad_rubika.py").read_text(encoding="utf-8")
        chart = (ROOT / "web-dashboard" / "src" / "FormulaV3AnalysisChart.tsx").read_text(encoding="utf-8")

        self.assertIn('useState("24")', page)
        self.assertIn("followLatest: true, windowHours: Number(rangeHours)", page)
        self.assertIn("rangeEndMs !== null ? rangeFromMs : undefined", page)
        self.assertIn("rangeEndMs !== null ? rangeToMs : undefined", page)
        self.assertIn("latest_eligible_timestamp_ms", api)
        self.assertIn("anchor_timestamp_ms", api)
        self.assertIn("lower_ms=from_ms, upper_ms=to_ms", api)
        self.assertIn("...liveByTime.keys()", chart)
        self.assertIn("() => frozenMode ? frozenPoints : livePoints", chart)
        self.assertNotIn("useHistoricalArtifact", chart)
        self.assertNotIn("historicalPoints", chart)
        self.assertIn("windowFromMs", chart)
        self.assertIn("windowToMs", chart)
        self.assertIn("withWindowWhitespace", chart)

    def test_full_shadow_refresh_clears_previous_window_points_when_no_source_rows_exist(self):
        page = (ROOT / "web-dashboard" / "src" / "SourceDashboardPage.tsx").read_text(encoding="utf-8")
        self.assertIn("let formulaV3Items: Record<string, FormulaItem> = includeShadow ? {} : formulaV3ItemsRef.current", page)
        self.assertIn("if (includeShadow) formulaV3ItemsRef.current = {}", page)
        self.assertIn("const currentTimestamps = new Set((series.points || []).map((point) => Number(point.timestamp_ms)))", page)

    def test_frozen_saved_reference_is_never_auto_selected_when_live_model_is_warming(self):
        page = (ROOT / "web-dashboard" / "src" / "SourceDashboardPage.tsx").read_text(encoding="utf-8")
        self.assertIn("const hasCurrentLivePoints = strictPoints.length > 0", page)
        self.assertIn('(hasCurrentLivePoints ? "formula_v3_candidate" : "core_active")', page)
        self.assertNotIn('hasFrozenTest ? "formula_v3_frozen_reference"', page)
        self.assertIn('>Frozen V3 test</button>', page)

    def test_sessions_have_separate_short_term_impulse_signal_without_replacing_baseline_z(self):
        live = (ROOT / "web-dashboard" / "dashboard_api" / "web_dashboard_live_formula_v3.py").read_text(encoding="utf-8")
        chart = (ROOT / "web-dashboard" / "src" / "FormulaV3AnalysisChart.tsx").read_text(encoding="utf-8")
        helper = (ROOT / "src" / "session_spike.py").read_text(encoding="utf-8")

        self.assertIn('series_id in {"SHAD_RUBIKA_SESSIONS", "SHAD_RUBIKA_TRAFFIC"}', live)
        self.assertIn("_CACHE_MODEL_REVISION = 19", live)
        self.assertIn("compute_short_term_impulse_signal", live)
        self.assertIn("spike_detected", live)
        self.assertIn('const isSessionsSeries = series.series_id === "SHAD_RUBIKA_SESSIONS"', chart)
        self.assertIn("spikeScore: isShadRubikaSeries", chart)
        self.assertIn("spikeUp.setData(chartInput.spikeUp)", chart)
        self.assertIn("spikeDown.setData(chartInput.spikeDown)", chart)
        self.assertIn("zSpike.setData(chartInput.spikeScore)", chart)
        self.assertIn("prior_steps.append(current_step)", helper)
        self.assertIn('"lookback_steps": 7', live)
        self.assertIn('"lookback_minutes": 14', live)
        self.assertIn('"minimum_history_steps": 5', live)

    def test_sessions_impulse_line_is_smoothed_for_display_only_and_preserves_strong_events(self):
        chart = (ROOT / "web-dashboard" / "src" / "FormulaV3AnalysisChart.tsx").read_text(encoding="utf-8")

        self.assertIn("const IMPULSE_DISPLAY_ALPHA = 0.45", chart)
        self.assertIn("const IMPULSE_DISPLAY_PEAK_THRESHOLD = 5", chart)
        self.assertIn("const IMPULSE_DISPLAY_MAX_GAP_MS = 180_000", chart)
        self.assertIn("smoothImpulseForDisplay(chartRows)", chart)
        self.assertIn("row.point.spike_detected === true", chart)
        self.assertIn("Math.abs(raw) >= IMPULSE_DISPLAY_PEAK_THRESHOLD", chart)
        self.assertIn("IMPULSE_DISPLAY_ALPHA * raw", chart)
        self.assertNotIn("spike_recovery", chart)
        self.assertIn("selected?.spike_score", chart)
        self.assertIn("const spikeRows = chartRows.filter((row) => row.point.spike_detected === true)", chart)
        self.assertIn("spikeUp.setData(chartInput.spikeUp)", chart)
        self.assertIn("spikeDown.setData(chartInput.spikeDown)", chart)

    def test_chart_time_presets_and_edge_pan_request_a_new_collector_window(self):
        page = (ROOT / "web-dashboard" / "src" / "SourceDashboardPage.tsx").read_text(encoding="utf-8")
        chart = (ROOT / "web-dashboard" / "src" / "FormulaV3AnalysisChart.tsx").read_text(encoding="utf-8")
        api = (ROOT / "web-dashboard" / "dashboard_api" / "shad_rubika.py").read_text(encoding="utf-8")
        live = (ROOT / "web-dashboard" / "dashboard_api" / "web_dashboard_live_formula_v3.py").read_text(encoding="utf-8")
        route = (ROOT / "web-dashboard" / "dashboard_api" / "source_dashboard.py").read_text(encoding="utf-8")
        client = (ROOT / "web-dashboard" / "src" / "api" / "client.ts").read_text(encoding="utf-8")
        navigator = (ROOT / "web-dashboard" / "src" / "HistoryNavigator.tsx").read_text(encoding="utf-8")
        telemetry = (ROOT / "web-dashboard" / "src" / "TelemetryLineChart.tsx").read_text(encoding="utf-8")

        self.assertIn("follow_latest", route)
        self.assertIn("options.followLatest", client)
        self.assertIn("previous_data_timestamp_ms", api)
        self.assertIn("overview.latest_data_timestamp_ms ?? overview.window_end_ms", navigator)
        self.assertIn("onRequestWindowHours(requestedHours)", chart)
        self.assertIn("onNavigateWindow(direction)", chart)
        self.assertIn("onNavigateWindow(-1)", chart)
        self.assertIn('title="Load the previous full source window"', telemetry)
        self.assertIn('title="Load the next full source window"', telemetry)
        self.assertIn("latestAvailableEndMs", page)
        self.assertIn("previousDataTimestamp", page)
        self.assertIn("previousWindowStart", page)
        self.assertIn("nextEnd = previousDataTimestamp !== null && previousDataTimestamp >= previousWindowStart", page)
        self.assertIn("nextEnd = currentEnd + durationMs", page)
        self.assertIn("latest_data_timestamp_ms", page)
        self.assertIn('key={panel.panel_id + ":" + chartRangeKey}', page)
        self.assertIn('onNavigateWindow={dashboardType === "shad-rubika" ? navigateShadWindow : undefined}', page)
        self.assertIn("hasTransientV4ReadIssue", page)
        self.assertIn("}, 8_000)", page)
        self.assertIn("retrying automatically", page)
        self.assertIn("range.from <= 1", chart)
        self.assertIn("range.to >= maxIndex - 1", chart)
        self.assertIn("requestedWindowHours?: number;", page)
        self.assertIn("onRequestWindowHours?: (hours: number) => void;", page)
        self.assertIn("onNavigateWindow?: (direction: -1 | 1) => void;", page)
        self.assertIn('requestedWindowHours={dashboardType === "shad-rubika" ? Number(rangeHours) : undefined}', page)
        self.assertIn('onRequestWindowHours={dashboardType === "shad-rubika" ? requestShadWindowHours : undefined}', page)
        self.assertIn('onNavigateWindow={dashboardType === "shad-rubika" ? navigateShadWindow : undefined}', page)
        self.assertIn("chartRangeKey={chartRangeKey}", page)
        self.assertIn('setRangeHours(event.target.value)', page)
        self.assertNotIn('setRangeHours(event.target.value); setRangeEndMs(null)', page)
        self.assertIn("requestedWindowHours === requestedHours", chart)
        self.assertIn('title="Fit the complete selected source window in the chart"', chart)
        self.assertIn('option value="48">Last 2 days', page)
        self.assertIn('option value="72">Last 3 days', page)
        self.assertIn("{rangeWindowLabel} SOURCE WINDOW", page)
        self.assertIn("to_ms - from_ms > 7 * 86_400_000", api)
        self.assertIn("lower_ms = min(timestamps) - _HISTORY_MS", live)
        self.assertIn("upper_ms = max(_slot(timestamp) for timestamp in timestamps) + _GRID_MS // 2", live)
        self.assertIn("_CACHE_TAIL_ROWS = 6_000", live)
        self.assertIn('const [rangeHours, setRangeHours] = useState("24")', page)
        self.assertIn("options.windowHours ?? 24", client)
        self.assertIn('query.get("window_hours") or ["24"]', route)
        self.assertIn("window_hours: float = 24.0", api)
        self.assertIn("windowFromMs={windowFromMs}", page)
        self.assertIn("windowToMs={windowToMs}", page)
        self.assertIn("withWindowWhitespace", chart)
        self.assertIn('series.formula_v3_source === "collector_v4_revision_cache"', page)
        self.assertNotIn('series.formula_v3_source === "saved_artifact_live_continuation"', page)
        self.assertIn("windowFromMs", telemetry)
        self.assertIn("out.unshift({time:fromSecond as Time})", telemetry)
        self.assertIn("const requestId = ++requestSequence.current", page)

    def test_drag_selection_uses_plot_width_not_the_price_scale_width(self):
        source = (ROOT / "web-dashboard" / "src" / "FormulaV3AnalysisChart.tsx").read_text(encoding="utf-8")
        self.assertGreaterEqual(source.count("timeScale().width()"), 2)

    def test_frontend_build_pipeline_and_server_asset_packaging_are_configured(self):
        package = json.loads((ROOT / "web-dashboard" / "package.json").read_text(encoding="utf-8"))
        copy_server = (ROOT / "web-dashboard" / "copy-server.cjs").read_text(encoding="utf-8")
        self.assertIn("tsc -b && vite build && node copy-server.cjs", package["scripts"]["build"])
        self.assertIn('"grafana-rubika.json"', copy_server)
        self.assertNotIn('"grafana-mci-dcn.json"', copy_server)
        self.assertNotIn('"grafana-mci-wan.json"', copy_server)
        self.assertNotIn('"grafana-keyhan-users.json"', copy_server)
        payload = json.loads((ROOT / "Other-Data" / "grafana-rubika.json").read_text(encoding="utf-8"))
        elements = payload.get("spec", {}).get("elements")
        self.assertIsInstance(elements, (dict, list))
        self.assertTrue(elements)
        self.assertFalse((ROOT / "Other-Data" / "grafana-mci-dcn.json").exists())
        self.assertFalse((ROOT / "Other-Data" / "grafana-mci-wan.json").exists())
        self.assertFalse((ROOT / "Other-Data" / "grafana-keyhan-users.json").exists())
