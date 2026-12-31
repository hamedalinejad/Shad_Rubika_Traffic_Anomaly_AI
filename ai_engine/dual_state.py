from __future__ import annotations

import json
import math
import sqlite3
import time
from bisect import bisect_left
from pathlib import Path
from typing import Any

from sqlite_support import connect_sqlite
from ai_engine.dual_models import MODEL_VERSION
from ai_engine.graph_config import config
from collector_v4.grid import STEP_MS


def replay_path(directory: Path, event_time: bool, *, for_write: bool = False) -> Path:
    stem = "walkforward_event_time_v1" if event_time else "walkforward_replay_v1"
    current = directory / f"{stem}_model{MODEL_VERSION}.sqlite"
    legacy = directory / f"{stem}.sqlite"
    if not for_write and not current.exists() and legacy.is_file():
        return legacy
    return current


class DualStateStore:
    """Independent comparison ledger for LightGBM and CatBoost candidate forecasts."""
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            conn.executescript("""
            CREATE TABLE IF NOT EXISTS candidate_forecasts (
                series_id TEXT NOT NULL, model_key TEXT NOT NULL,
                target_timestamp_ms INTEGER NOT NULL, forecast_origin_ms INTEGER NOT NULL,
                expected_log REAL NOT NULL, q10_log REAL NOT NULL, q25_log REAL NOT NULL,
                q50_log REAL NOT NULL, q75_log REAL NOT NULL, q90_log REAL NOT NULL,
                lower_50_log REAL NOT NULL, upper_50_log REAL NOT NULL,
                lower_80_log REAL NOT NULL, upper_80_log REAL NOT NULL,
                river_correction_log REAL NOT NULL DEFAULT 0,
                river_applied INTEGER NOT NULL DEFAULT 0,
                features_json TEXT NOT NULL, actual REAL, settled_at_ms INTEGER,
                river_updated INTEGER NOT NULL DEFAULT 0,
                impulse_excluded INTEGER NOT NULL DEFAULT 0,
                one_step INTEGER NOT NULL DEFAULT 0,
                model_version INTEGER NOT NULL,
                PRIMARY KEY(series_id, model_key, target_timestamp_ms)
            );
            CREATE INDEX IF NOT EXISTS idx_candidate_settle ON candidate_forecasts(series_id,target_timestamp_ms,actual);
            CREATE INDEX IF NOT EXISTS idx_pending_river ON candidate_forecasts(series_id,target_timestamp_ms,model_key)
                WHERE actual IS NOT NULL AND river_updated=0;
            CREATE INDEX IF NOT EXISTS idx_candidate_chart ON candidate_forecasts(series_id,model_key,target_timestamp_ms,model_version);
            CREATE TABLE IF NOT EXISTS candidate_replay (
                series_id TEXT NOT NULL, model_key TEXT NOT NULL,
                target_timestamp_ms INTEGER NOT NULL, forecast_origin_ms INTEGER NOT NULL,
                expected_log REAL NOT NULL, lower_50_log REAL NOT NULL, upper_50_log REAL NOT NULL,
                lower_80_log REAL NOT NULL, upper_80_log REAL NOT NULL,
                model_z REAL, actual REAL NOT NULL, model_version INTEGER NOT NULL,
                PRIMARY KEY(series_id,model_key,target_timestamp_ms)
            );
            CREATE INDEX IF NOT EXISTS idx_candidate_replay_chart
                ON candidate_replay(series_id,model_key,target_timestamp_ms,model_version);
            CREATE TABLE IF NOT EXISTS candidate_walkforward_replay (
                series_id TEXT NOT NULL, model_key TEXT NOT NULL,
                target_timestamp_ms INTEGER NOT NULL, forecast_origin_ms INTEGER NOT NULL,
                expected_log REAL NOT NULL, q10_log REAL NOT NULL, q25_log REAL NOT NULL,
                q50_log REAL NOT NULL, q75_log REAL NOT NULL, q90_log REAL NOT NULL,
                lower_50_log REAL NOT NULL, upper_50_log REAL NOT NULL,
                lower_80_log REAL NOT NULL, upper_80_log REAL NOT NULL,
                model_z REAL NOT NULL, actual REAL NOT NULL,
                naive_expected_log REAL NOT NULL,
                river_correction_log REAL NOT NULL DEFAULT 0,
                river_updated INTEGER NOT NULL DEFAULT 0,
                impulse_excluded INTEGER NOT NULL DEFAULT 0,
                training_cutoff_timestamp_ms INTEGER NOT NULL,
                retrain_timestamp_ms INTEGER NOT NULL,
                model_version INTEGER NOT NULL,
                replay_protocol_version INTEGER NOT NULL,
                PRIMARY KEY(series_id,model_key,target_timestamp_ms,replay_protocol_version)
            );
            CREATE INDEX IF NOT EXISTS idx_candidate_walkforward_chart
                ON candidate_walkforward_replay(series_id,model_key,target_timestamp_ms,model_version,replay_protocol_version);
            CREATE TABLE IF NOT EXISTS candidate_walkforward_segments (
                series_id TEXT NOT NULL, segment_start_ms INTEGER NOT NULL, segment_end_ms INTEGER NOT NULL,
                retrain_timestamp_ms INTEGER NOT NULL, training_cutoff_timestamp_ms INTEGER NOT NULL,
                source_fingerprint TEXT NOT NULL, expected_slots INTEGER NOT NULL,
                predicted_slots INTEGER NOT NULL, status TEXT NOT NULL,
                model_version INTEGER NOT NULL, replay_protocol_version INTEGER NOT NULL,
                training_window_days INTEGER NOT NULL DEFAULT 100,
                completed_at_ms INTEGER NOT NULL,
                PRIMARY KEY(series_id,segment_start_ms,replay_protocol_version)
            );
            CREATE TABLE IF NOT EXISTS candidate_state (
                series_id TEXT NOT NULL, model_key TEXT NOT NULL,
                trained_at_ms INTEGER NOT NULL DEFAULT 0,
                river_updates INTEGER NOT NULL DEFAULT 0,
                river_last_update_timestamp_ms INTEGER NOT NULL DEFAULT 0,
                last_forecast_ms INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY(series_id,model_key)
            );
            """)
            segment_columns = {str(row[1]) for row in conn.execute("PRAGMA table_info(candidate_walkforward_segments)")}
            if "training_window_days" not in segment_columns:
                conn.execute(
                    "ALTER TABLE candidate_walkforward_segments ADD COLUMN training_window_days INTEGER NOT NULL DEFAULT 100"
                )
            forecast_columns = {str(row[1]) for row in conn.execute("PRAGMA table_info(candidate_forecasts)")}
            if "issued_ms" not in forecast_columns:
                conn.execute("ALTER TABLE candidate_forecasts ADD COLUMN issued_ms INTEGER")
            if "receipt_status" not in forecast_columns:
                conn.execute("ALTER TABLE candidate_forecasts ADD COLUMN receipt_status TEXT")
            if "river_applied" not in forecast_columns:
                conn.execute("ALTER TABLE candidate_forecasts ADD COLUMN river_applied INTEGER NOT NULL DEFAULT 0")
            if "one_step" not in forecast_columns:
                conn.execute("ALTER TABLE candidate_forecasts ADD COLUMN one_step INTEGER NOT NULL DEFAULT 0")
            candidate_columns = {str(row[1]) for row in conn.execute("PRAGMA table_info(candidate_state)")}
            if "river_last_update_timestamp_ms" not in candidate_columns:
                conn.execute(
                    "ALTER TABLE candidate_state ADD COLUMN river_last_update_timestamp_ms INTEGER NOT NULL DEFAULT 0"
                )

    def connect(self):
        conn = connect_sqlite(self.path, timeout=20, close_on_exit=True)
        conn.row_factory = sqlite3.Row
        if str(conn.execute("PRAGMA journal_mode").fetchone()[0]).lower() != "wal":
            conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA busy_timeout=20000")
        return conn

    def insert_forecast(self, series_id: str, model_key: str, row: dict[str, Any]) -> bool:
        with self.connect() as conn:
            cur = conn.execute("""INSERT OR IGNORE INTO candidate_forecasts
                (series_id,model_key,target_timestamp_ms,forecast_origin_ms,expected_log,
                 q10_log,q25_log,q50_log,q75_log,q90_log,lower_50_log,upper_50_log,
                 lower_80_log,upper_80_log,river_correction_log,river_applied,features_json,model_version,issued_ms)
                VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""", (
                series_id, model_key, int(row["target_timestamp_ms"]), int(row["forecast_origin_ms"]),
                float(row["expected_log"]), float(row["q10_log"]), float(row["q25_log"]),
                float(row["q50_log"]), float(row["q75_log"]), float(row["q90_log"]),
                float(row["lower_50_log"]), float(row["upper_50_log"]),
                float(row["lower_80_log"]), float(row["upper_80_log"]),
                float(row["river_correction_log"]), int(bool(row.get("river_applied", False))),
                json.dumps(row["features"], allow_nan=False),
                int(row["model_version"]), int(time.time()*1000),
            ))
            conn.execute("""INSERT INTO candidate_state(series_id,model_key,last_forecast_ms)
                VALUES(?,?,?) ON CONFLICT(series_id,model_key) DO UPDATE SET
                last_forecast_ms=MAX(last_forecast_ms,excluded.last_forecast_ms)""",
                (series_id, model_key, int(row["target_timestamp_ms"])))
            return cur.rowcount > 0

    def upsert_future_forecasts(self, series_id: str, model_key: str,
                                rows: list[dict[str, Any]]) -> int:
        """Refresh only unsettled future targets; once actual arrives, its forecast is immutable."""
        if not rows:
            return 0
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            issued = int(time.time()*1000)
            forecast_cursor = conn.executemany("""INSERT INTO candidate_forecasts
                (series_id,model_key,target_timestamp_ms,forecast_origin_ms,expected_log,
                 q10_log,q25_log,q50_log,q75_log,q90_log,lower_50_log,upper_50_log,
                 lower_80_log,upper_80_log,river_correction_log,river_applied,features_json,model_version,issued_ms)
                VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(series_id,model_key,target_timestamp_ms) DO UPDATE SET
                    issued_ms=excluded.issued_ms,
                    forecast_origin_ms=excluded.forecast_origin_ms,
                    expected_log=excluded.expected_log,
                    q10_log=excluded.q10_log,q25_log=excluded.q25_log,q50_log=excluded.q50_log,
                    q75_log=excluded.q75_log,q90_log=excluded.q90_log,
                    lower_50_log=excluded.lower_50_log,upper_50_log=excluded.upper_50_log,
                    lower_80_log=excluded.lower_80_log,upper_80_log=excluded.upper_80_log,
                    river_correction_log=excluded.river_correction_log,
                    river_applied=excluded.river_applied,
                    features_json=excluded.features_json,model_version=excluded.model_version
                WHERE candidate_forecasts.actual IS NULL
                  AND candidate_forecasts.receipt_status IS NULL
                  AND candidate_forecasts.forecast_origin_ms < excluded.forecast_origin_ms
                  AND candidate_forecasts.model_version=excluded.model_version""", [(
                series_id, model_key, int(row["target_timestamp_ms"]), int(row["forecast_origin_ms"]),
                float(row["expected_log"]), float(row["q10_log"]), float(row["q25_log"]),
                float(row["q50_log"]), float(row["q75_log"]), float(row["q90_log"]),
                float(row["lower_50_log"]), float(row["upper_50_log"]),
                float(row["lower_80_log"]), float(row["upper_80_log"]),
                float(row["river_correction_log"]), int(bool(row.get("river_applied", False))),
                json.dumps(row["features"], allow_nan=False),
                int(row["model_version"]), issued,
            ) for row in rows])
            first = rows[0]
            origin = int(first["forecast_origin_ms"])
            if not conn.execute("""SELECT 1 FROM candidate_forecasts
                    WHERE series_id=? AND model_key=? AND target_timestamp_ms=? AND forecast_origin_ms=?
                    AND model_version=? AND actual IS NULL AND receipt_status IS NULL""",
                    (series_id, model_key, origin+STEP_MS, origin, MODEL_VERSION)).fetchone():
                raise RuntimeError("One-step forecast unavailable after publication")
            conn.execute("""INSERT INTO candidate_state(series_id,model_key,last_forecast_ms)
                VALUES(?,?,?) ON CONFLICT(series_id,model_key) DO UPDATE SET
                last_forecast_ms=MAX(last_forecast_ms,excluded.last_forecast_ms)""",
                (series_id, model_key, max(int(row["target_timestamp_ms"]) for row in rows)))
            return max(0, int(forecast_cursor.rowcount))

    def upsert_historical_holdout(self, series_id: str, model_key: str,
                                  rows: list[dict[str, Any]]) -> int:
        """Persist each candidate's strictly out-of-sample holdout separately from live metrics."""
        if not rows:
            return 0
        with self.connect() as conn:
            before = conn.total_changes
            conn.executemany("""INSERT INTO candidate_replay
                (series_id,model_key,target_timestamp_ms,forecast_origin_ms,expected_log,
                 lower_50_log,upper_50_log,lower_80_log,upper_80_log,model_z,actual,model_version)
                VALUES(?,?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(series_id,model_key,target_timestamp_ms) DO UPDATE SET
                    forecast_origin_ms=excluded.forecast_origin_ms,
                    expected_log=excluded.expected_log,
                    lower_50_log=excluded.lower_50_log,upper_50_log=excluded.upper_50_log,
                    lower_80_log=excluded.lower_80_log,upper_80_log=excluded.upper_80_log,
                    model_z=excluded.model_z,actual=excluded.actual,model_version=excluded.model_version""", [(
                series_id, model_key, int(row["target_timestamp_ms"]), int(row["forecast_origin_ms"]),
                float(row["expected_log"]), float(row["lower_50_log"]), float(row["upper_50_log"]),
                float(row["lower_80_log"]), float(row["upper_80_log"]),
                float(row["model_z"]) if row.get("model_z") is not None else None,
                float(row["actual"]), int(row["model_version"]),
            ) for row in rows])
            return conn.total_changes - before

    @staticmethod
    def _chart_point(row: dict[str, Any], model_key: str, *, replay: bool = False,
                     source_kind: str | None = None) -> dict[str, Any]:
        actual = float(row["actual"]) if row.get("actual") is not None else None
        expected_log = float(row["expected_log"])
        sigma = max((float(row.get("q90_log", expected_log)) - float(row.get("q10_log", expected_log))) / 2.563, 0.015)
        z_value = row.get("model_z")
        if z_value is None and actual is not None:
            z_value = (math.log1p(max(actual, 0.0)) - expected_log) / sigma
        return {
            "timestamp_ms": int(row["target_timestamp_ms"]),
            "expected": max(0.0, math.expm1(expected_log)),
            "q10": max(0.0, math.expm1(float(row["q10_log"]))) if row.get("q10_log") is not None else None,
            "q25": max(0.0, math.expm1(float(row["q25_log"]))) if row.get("q25_log") is not None else None,
            "q50": max(0.0, math.expm1(float(row["q50_log"]))) if row.get("q50_log") is not None else max(0.0, math.expm1(expected_log)),
            "q75": max(0.0, math.expm1(float(row["q75_log"]))) if row.get("q75_log") is not None else None,
            "q90": max(0.0, math.expm1(float(row["q90_log"]))) if row.get("q90_log") is not None else None,
            "lower_50": max(0.0, math.expm1(float(row["lower_50_log"]))),
            "upper_50": max(0.0, math.expm1(float(row["upper_50_log"]))),
            "lower_80": max(0.0, math.expm1(float(row["lower_80_log"]))),
            "upper_80": max(0.0, math.expm1(float(row["upper_80_log"]))),
            "z": float(z_value) if z_value is not None else None,
            "actual": actual,
            "status": "READY" if actual is not None else "FORECAST_PENDING",
            "model_key": model_key,
            "model_version": int(row["model_version"]),
            "forecast_origin_ms": int(row["forecast_origin_ms"]),
            "forecast_horizon_steps": max(1, int((int(row["target_timestamp_ms"]) - int(row["forecast_origin_ms"])) // 120_000)),
            "river_correction_log": float(row.get("river_correction_log") or 0.0),
            "river_applied": (True if source_kind == "walkforward_replay" else
                              bool(row.get("river_applied", False)) if not replay else False),
            "source_kind": source_kind or ("holdout_replay" if replay else "live_candidate"),
            "training_cutoff_timestamp_ms": int(row["training_cutoff_timestamp_ms"]) if row.get("training_cutoff_timestamp_ms") is not None else None,
            "retrain_timestamp_ms": int(row["retrain_timestamp_ms"]) if row.get("retrain_timestamp_ms") is not None else None,
            "impulse_excluded": bool(row.get("impulse_excluded", False)),
        }

    def chart_points(self, series_id: str, model_key: str, start_ms: int, end_ms: int,
                     latest_timestamp_ms: int, model_version: int = MODEL_VERSION,
                     include_future: bool = True, future_limit: int = 10,
                     freshness_ms: int = 10 * 60_000) -> list[dict[str, Any]]:
        """Return causal walk-forward/holdout/live history plus fresh rolling forecasts."""
        # Sparse feeds may settle an issued longer horizon before another
        # origin is available. Keep calibration and scoring one-step only.
        max_steps = 10 if config.profile(series_id).max_sample_gap_seconds else 1
        with self.connect() as conn:
            replay_rows = conn.execute("""SELECT * FROM candidate_replay
                WHERE series_id=? AND model_key=? AND model_version=?
                  AND target_timestamp_ms BETWEEN ? AND ? ORDER BY target_timestamp_ms""",
                (series_id, model_key, int(model_version), int(start_ms), int(end_ms))).fetchall()
            walkforward_rows = conn.execute("""SELECT * FROM candidate_walkforward_replay
                WHERE series_id=? AND model_key=? AND model_version=? AND replay_protocol_version=1
                  AND target_timestamp_ms BETWEEN ? AND ? ORDER BY target_timestamp_ms""",
                (series_id, model_key, int(model_version), int(start_ms), int(end_ms))).fetchall()
            settled_rows = conn.execute("""SELECT * FROM candidate_forecasts
                WHERE series_id=? AND model_key=? AND model_version=? AND actual IS NOT NULL
                  AND (target_timestamp_ms-forecast_origin_ms=? OR
                       (issued_ms IS NOT NULL AND receipt_status IS NULL
                        AND target_timestamp_ms-forecast_origin_ms BETWEEN ? AND ?
                        AND (target_timestamp_ms-forecast_origin_ms) % ? = 0))
                  AND target_timestamp_ms BETWEEN ? AND ? ORDER BY target_timestamp_ms""",
                (series_id, model_key, int(model_version), STEP_MS, 2*STEP_MS, max_steps*STEP_MS,
                 STEP_MS, int(start_ms), int(end_ms))).fetchall()
            future_rows = []
            if include_future:
                future_rows = conn.execute("""SELECT * FROM candidate_forecasts
                    WHERE series_id=? AND model_key=? AND model_version=? AND actual IS NULL
                      AND receipt_status IS NULL
                      AND target_timestamp_ms>? AND forecast_origin_ms>=?
                    ORDER BY target_timestamp_ms LIMIT ?""",
                    (series_id, model_key, int(model_version), int(latest_timestamp_ms),
                     int(latest_timestamp_ms) - int(freshness_ms), int(future_limit))).fetchall()
        by_timestamp: dict[int, tuple[dict[str, Any], bool, str]] = {}
        for row in replay_rows:
            item = dict(row)
            by_timestamp[int(item["target_timestamp_ms"])] = (item, True, "holdout_replay")
        for row in walkforward_rows:
            item = dict(row)
            by_timestamp[int(item["target_timestamp_ms"])] = (item, True, "walkforward_replay")
        for row in settled_rows:
            item = dict(row)
            by_timestamp[int(item["target_timestamp_ms"])] = (item, False, "live_candidate")
        for row in future_rows:
            item = dict(row)
            by_timestamp[int(item["target_timestamp_ms"])] = (item, False, "live_candidate")
        return [self._chart_point(item, model_key, replay=is_replay, source_kind=kind)
                for _, (item, is_replay, kind) in sorted(by_timestamp.items())]


    def replay_compatible(self, series_id, protocol=1):
        profile = config.profile(series_id)
        with self.connect() as conn:
            if not conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='replay_profiles'").fetchone():
                return profile.matches({})
            row = conn.execute("SELECT profile FROM replay_profiles WHERE series_id=? AND protocol=?",
                               (series_id, protocol)).fetchone()
            return row[0] == profile.fingerprint if row else profile.matches({})

    def ensure_walkforward_window(self, days: int, replay_protocol_version: int = 1, *, series_id: str) -> bool:
        """Invalidate only this series when its replay inputs change."""
        profile = config.profile(series_id)
        key = (series_id, int(replay_protocol_version))
        with self.connect() as conn:
            conn.execute("""CREATE TABLE IF NOT EXISTS replay_profiles (
                series_id TEXT, protocol INTEGER, profile TEXT, PRIMARY KEY(series_id, protocol))""")
            old = conn.execute("SELECT profile FROM replay_profiles WHERE series_id=? AND protocol=?", key).fetchone()
            conn.execute("INSERT OR REPLACE INTO replay_profiles VALUES (?,?,?)", (*key, profile.fingerprint))
            rows = conn.execute("""SELECT DISTINCT training_window_days
                FROM candidate_walkforward_segments
                WHERE series_id=? AND replay_protocol_version=?""", key).fetchall()
            existing = {int(row[0]) for row in rows}
            compatible = old[0] == profile.fingerprint if old else profile.matches({})
            if not existing or (compatible and existing == {int(days)}):
                return False
            conn.execute(
                "DELETE FROM candidate_walkforward_replay WHERE series_id=? AND replay_protocol_version=?", key,
            )
            conn.execute(
                "DELETE FROM candidate_walkforward_segments WHERE series_id=? AND replay_protocol_version=?", key,
            )
            return True

    def has_walkforward_segment(self, series_id: str, segment_start_ms: int,
                                source_fingerprint: str, replay_protocol_version: int = 1) -> bool:
        with self.connect() as conn:
            row = conn.execute("""SELECT 1 FROM candidate_walkforward_segments
                WHERE series_id=? AND segment_start_ms=? AND source_fingerprint=?
                  AND status='completed' AND replay_protocol_version=?""",
                (series_id, int(segment_start_ms), source_fingerprint, int(replay_protocol_version))).fetchone()
        return row is not None

    def replay_comparison(self, series_id, fingerprint):
        with self.connect() as conn:
            if not conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='replay_comparison'").fetchone():
                return None
            row = conn.execute("SELECT summary FROM replay_comparison WHERE series_id=? AND fingerprint=?",
                               (series_id, fingerprint)).fetchone()
            return json.loads(row[0]) if row else None

    def replace_walkforward_segment(
        self, series_id: str, segment_start_ms: int, segment_end_ms: int,
        rows_by_model: dict[str, list[dict[str, Any]]], metadata: dict[str, Any],
        replay_protocol_version: int = 1,
    ) -> int:
        """Atomically replace one complete causal replay segment and its audit metadata."""
        inserted = 0
        with self.connect() as conn:
            # A source correction can shift the daily checkpoint schedule. Remove
            # old overlapping segments before inserting the new non-overlapping one.
            overlaps = conn.execute("""SELECT segment_start_ms,segment_end_ms
                FROM candidate_walkforward_segments
                WHERE series_id=? AND replay_protocol_version=?
                  AND segment_start_ms<>? AND segment_start_ms<=? AND segment_end_ms>=?""",
                (series_id, int(replay_protocol_version), int(segment_start_ms),
                 int(segment_end_ms), int(segment_start_ms))).fetchall()
            for old_segment in overlaps:
                old_start = int(old_segment["segment_start_ms"])
                old_end = int(old_segment["segment_end_ms"])
                conn.execute("""DELETE FROM candidate_walkforward_replay
                    WHERE series_id=? AND target_timestamp_ms BETWEEN ? AND ?
                      AND replay_protocol_version=?""",
                    (series_id, old_start, old_end, int(replay_protocol_version)))
                conn.execute("""DELETE FROM candidate_walkforward_segments
                    WHERE series_id=? AND segment_start_ms=? AND replay_protocol_version=?""",
                    (series_id, old_start, int(replay_protocol_version)))
            if "comparison" in metadata:
                conn.execute("""CREATE TABLE IF NOT EXISTS replay_comparison(
                    series_id TEXT, start INTEGER, fingerprint TEXT, summary TEXT,
                    PRIMARY KEY(series_id,start))""")
                conn.execute("DELETE FROM replay_comparison WHERE series_id=? AND start BETWEEN ? AND ?",
                             (series_id, segment_start_ms, segment_end_ms))
                conn.execute("INSERT INTO replay_comparison VALUES(?,?,?,?)",
                             (series_id, segment_start_ms, metadata["source_fingerprint"],
                              json.dumps(metadata["comparison"], allow_nan=False)))
            previous_segment = conn.execute("""SELECT segment_end_ms FROM candidate_walkforward_segments
                WHERE series_id=? AND segment_start_ms=? AND replay_protocol_version=?""",
                (series_id, int(segment_start_ms), int(replay_protocol_version))).fetchone()
            delete_end_ms = max(
                int(segment_end_ms),
                int(previous_segment["segment_end_ms"]) if previous_segment is not None else int(segment_end_ms),
            )
            for model_key, rows in rows_by_model.items():
                conn.execute("""DELETE FROM candidate_walkforward_replay
                    WHERE series_id=? AND model_key=? AND target_timestamp_ms BETWEEN ? AND ?
                      AND replay_protocol_version=?""",
                    (series_id, model_key, int(segment_start_ms), delete_end_ms,
                     int(replay_protocol_version)))
                if rows:
                    conn.executemany("""INSERT OR REPLACE INTO candidate_walkforward_replay
                        (series_id,model_key,target_timestamp_ms,forecast_origin_ms,
                         expected_log,q10_log,q25_log,q50_log,q75_log,q90_log,
                         lower_50_log,upper_50_log,lower_80_log,upper_80_log,
                         model_z,actual,naive_expected_log,river_correction_log,
                         river_updated,impulse_excluded,training_cutoff_timestamp_ms,
                         retrain_timestamp_ms,model_version,replay_protocol_version)
                        VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""", [(
                        series_id, model_key, int(row["target_timestamp_ms"]),
                        int(row["forecast_origin_ms"]), float(row["expected_log"]),
                        float(row["q10_log"]), float(row["q25_log"]), float(row["q50_log"]),
                        float(row["q75_log"]), float(row["q90_log"]),
                        float(row["lower_50_log"]), float(row["upper_50_log"]),
                        float(row["lower_80_log"]), float(row["upper_80_log"]),
                        float(row["model_z"]), float(row["actual"]),
                        float(row["naive_expected_log"]), float(row["river_correction_log"]),
                        int(bool(row.get("river_updated"))), int(bool(row.get("impulse_excluded"))),
                        int(row["training_cutoff_timestamp_ms"]), int(row["retrain_timestamp_ms"]),
                        int(row.get("model_version", MODEL_VERSION)), int(replay_protocol_version),
                    ) for row in rows])
                    inserted += len(rows)
            conn.execute("""INSERT INTO candidate_walkforward_segments
                (series_id,segment_start_ms,segment_end_ms,retrain_timestamp_ms,
                 training_cutoff_timestamp_ms,source_fingerprint,expected_slots,predicted_slots,
                 status,model_version,replay_protocol_version,training_window_days,completed_at_ms)
                VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(series_id,segment_start_ms,replay_protocol_version) DO UPDATE SET
                 segment_end_ms=excluded.segment_end_ms,
                 retrain_timestamp_ms=excluded.retrain_timestamp_ms,
                 training_cutoff_timestamp_ms=excluded.training_cutoff_timestamp_ms,
                 source_fingerprint=excluded.source_fingerprint,
                 expected_slots=excluded.expected_slots,predicted_slots=excluded.predicted_slots,
                 status=excluded.status,model_version=excluded.model_version,
                 training_window_days=excluded.training_window_days,
                 completed_at_ms=excluded.completed_at_ms""", (
                series_id, int(segment_start_ms), int(segment_end_ms),
                int(metadata["retrain_timestamp_ms"]), int(metadata["training_cutoff_timestamp_ms"]),
                str(metadata["source_fingerprint"]), int(metadata["expected_slots"]),
                int(metadata["predicted_slots"]), "completed", int(metadata.get("model_version", MODEL_VERSION)),
                int(replay_protocol_version), int(metadata.get("training_window_days", 100)),
                int(time.time() * 1000),
            ))
        return inserted

    def walkforward_segment_point_count(self, series_id: str, segment_start_ms: int,
                                        segment_end_ms: int, replay_protocol_version: int = 1) -> int:
        with self.connect() as conn:
            rows = conn.execute("""SELECT model_key,COUNT(*) AS n
                FROM candidate_walkforward_replay
                WHERE series_id=? AND replay_protocol_version=? AND model_version=?
                  AND target_timestamp_ms BETWEEN ? AND ?
                GROUP BY model_key""",
                (series_id, int(replay_protocol_version), MODEL_VERSION, int(segment_start_ms),
                 int(segment_end_ms))).fetchall()
        counts = {row["model_key"]: int(row["n"]) for row in rows}
        return min(counts.get(key, 0) for key in config.profile(series_id).tree_models)

    def walkforward_metrics(self, series_id: str, model_key: str, start_ms: int, end_ms: int,
                            model_version: int = MODEL_VERSION, replay_protocol_version: int = 1) -> dict[str, Any]:
        with self.connect() as conn:
            rows = [dict(row) for row in conn.execute("""SELECT * FROM candidate_walkforward_replay
                WHERE series_id=? AND model_key=? AND model_version=? AND replay_protocol_version=?
                  AND target_timestamp_ms BETWEEN ? AND ? ORDER BY target_timestamp_ms""",
                (series_id, model_key, int(model_version), int(replay_protocol_version),
                 int(start_ms), int(end_ms))).fetchall()]
        n = len(rows)
        expected_slots = max(0, int((int(end_ms) - int(start_ms)) // 120_000) + 1)
        if not n:
            return {
                "n": 0, "expected_slots": expected_slots,
                "coverage_pct": 0.0 if expected_slots else None,
                "first_timestamp_ms": None, "last_timestamp_ms": None,
            }
        abs_error = sq_error = abs_actual_sum = signed_error = 0.0
        naive_abs_error = naive_sq_error = naive_abs_actual_sum = 0.0
        within5 = within10 = covered50 = covered80 = 0
        pinball_sum = width50 = width80 = 0.0
        for row in rows:
            actual_raw = max(0.0, float(row["actual"]))
            actual_log = math.log1p(actual_raw)
            predicted_raw = max(0.0, math.expm1(float(row["expected_log"])))
            naive_raw = max(0.0, math.expm1(float(row["naive_expected_log"])))
            error_raw = predicted_raw - actual_raw
            naive_error_raw = naive_raw - actual_raw
            abs_error += abs(error_raw)
            sq_error += error_raw * error_raw
            abs_actual_sum += abs(actual_raw)
            signed_error += error_raw
            naive_abs_error += abs(naive_error_raw)
            naive_sq_error += naive_error_raw * naive_error_raw
            naive_abs_actual_sum += abs(actual_raw)
            relative = abs(error_raw) / abs(actual_raw) if abs(actual_raw) > 1e-12 else (0.0 if abs(error_raw) <= 1e-12 else math.inf)
            within5 += int(relative <= 0.05)
            within10 += int(relative <= 0.10)
            covered50 += int(float(row["lower_50_log"]) <= actual_log <= float(row["upper_50_log"]))
            covered80 += int(float(row["lower_80_log"]) <= actual_log <= float(row["upper_80_log"]))
            width50 += float(row["upper_50_log"]) - float(row["lower_50_log"])
            width80 += float(row["upper_80_log"]) - float(row["lower_80_log"])
            for q, column in ((0.10, "q10_log"), (0.25, "q25_log"), (0.50, "q50_log"),
                              (0.75, "q75_log"), (0.90, "q90_log")):
                residual = actual_log - float(row[column])
                pinball_sum += max(q * residual, (q - 1.0) * residual)
        mae = abs_error / n
        naive_mae = naive_abs_error / n
        wape = abs_error / abs_actual_sum * 100 if abs_actual_sum > 1e-12 else None
        naive_wape = naive_abs_error / naive_abs_actual_sum * 100 if naive_abs_actual_sum > 1e-12 else None
        improvement = ((naive_wape - wape) / naive_wape * 100
                       if wape is not None and naive_wape is not None and naive_wape > 1e-12 else None)
        return {
            "n": n, "expected_slots": expected_slots,
            "coverage_pct": min(100.0, n / expected_slots * 100) if expected_slots else None,
            "mae_actual": mae, "rmse_actual": math.sqrt(sq_error / n),
            "wape_pct": wape, "bias_pct": signed_error / abs_actual_sum * 100 if abs_actual_sum > 1e-12 else None,
            "success_rate_5pct": within5 / n * 100, "success_rate_10pct": within10 / n * 100,
            "coverage_50": covered50 / n, "coverage_80": covered80 / n,
            "mean_pinball_loss": pinball_sum / (n * 5),
            "mean_width_50_log1p": width50 / n, "mean_width_80_log1p": width80 / n,
            "naive_mae_actual": naive_mae,
            "naive_rmse_actual": math.sqrt(naive_sq_error / n),
            "naive_wape_pct": naive_wape,
            "improvement_vs_naive_wape_pct": improvement,
            "first_timestamp_ms": int(rows[0]["target_timestamp_ms"]),
            "last_timestamp_ms": int(rows[-1]["target_timestamp_ms"]),
            "river_updated": sum(int(row["river_updated"]) for row in rows),
            "impulse_excluded": sum(int(row["impulse_excluded"]) for row in rows),
            "metric_policy": "strict one-step-ahead walk-forward actuals only; naive persistence benchmark included",
        }

    def walkforward_summary(self, series_id: str, model_version: int = MODEL_VERSION,
                            replay_protocol_version: int = 1) -> dict[str, Any]:
        with self.connect() as conn:
            row = conn.execute("""SELECT MIN(target_timestamp_ms) AS first_ms,
                MAX(target_timestamp_ms) AS last_ms, COUNT(*) AS point_count
                FROM candidate_walkforward_replay
                WHERE series_id=? AND model_version=? AND replay_protocol_version=?""",
                (series_id, int(model_version), int(replay_protocol_version))).fetchone()
            segments = conn.execute("""SELECT COUNT(*) AS n, SUM(expected_slots) AS expected,
                SUM(predicted_slots) AS predicted
                FROM candidate_walkforward_segments
                WHERE series_id=? AND model_version=? AND replay_protocol_version=? AND status='completed'""",
                (series_id, int(model_version), int(replay_protocol_version))).fetchone()
        expected = int(segments["expected"] or 0)
        predicted = int(segments["predicted"] or 0)
        return {
            "first_timestamp_ms": row["first_ms"], "last_timestamp_ms": row["last_ms"],
            "point_count": int(row["point_count"] or 0),
            "completed_segments": int(segments["n"] or 0),
            "expected_slots": expected, "predicted_slots": predicted,
            "coverage_pct": predicted / expected * 100 if expected else None,
            "replay_protocol_version": int(replay_protocol_version),
        }

    def settle(self, series_id: str, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not rows:
            return []
        from ai_engine.band_evidence import _receipt
        by_slot = {int(r["timestamp_ms"]): r for r in rows}
        from collector_v4.grid import source_breaks
        gap = config.profile(series_id).max_sample_gap_seconds
        observed_slots = sorted(by_slot) if gap else []
        breaks = source_breaks((by_slot[t] for t in observed_slots), gap)
        with self.connect() as conn:
            found = conn.execute("""SELECT * FROM candidate_forecasts WHERE series_id=?
                AND actual IS NULL AND receipt_status IS NULL AND target_timestamp_ms BETWEEN ? AND ?
                ORDER BY target_timestamp_ms,model_key""",
                (series_id, min(by_slot), max(by_slot))).fetchall()
            now = int(time.time() * 1000)
            result = []
            for row in found:
                item = dict(row)
                if int(item["target_timestamp_ms"]) not in by_slot:
                    continue
                observed = by_slot[int(item["target_timestamp_ms"])]
                received = _receipt(observed)
                issued = item["issued_ms"]
                if issued is None or received is None or issued >= received:
                    reason = ("unknown_issue_time" if issued is None else
                              "missing_receipt" if received is None else "late_forecast")
                    conn.execute("""UPDATE candidate_forecasts SET receipt_status=?
                        WHERE series_id=? AND model_key=? AND target_timestamp_ms=? AND actual IS NULL""",
                        (reason, series_id, item["model_key"], item["target_timestamp_ms"]))
                    continue
                actual = float(observed["value"])
                target_ms = int(item["target_timestamp_ms"])
                origin_ms = int(item["forecast_origin_ms"])
                expected_origin = target_ms - STEP_MS
                if gap:
                    index = bisect_left(observed_slots, target_ms)
                    if index > 0 and target_ms not in breaks:
                        expected_origin = observed_slots[index - 1]
                one_step = int(origin_ms == expected_origin)
                conn.execute("UPDATE candidate_forecasts SET actual=?,settled_at_ms=?,one_step=? WHERE series_id=? AND model_key=? AND target_timestamp_ms=? AND actual IS NULL",
                             (actual, now, one_step, series_id, item["model_key"], target_ms))
                item["actual"] = actual
                item["one_step"] = one_step
                result.append(item)
            return result

    def pending_river_updates(self, series_id: str, model_key: str | None = None) -> list[dict[str, Any]]:
        """Return settled forecasts whose River update has not been acknowledged.

        This is a durable recovery queue.  A source point can be settled in one
        worker cycle and its River update safely resumed in a later cycle.
        """
        query = """SELECT * FROM candidate_forecasts
            WHERE series_id=? AND actual IS NOT NULL AND river_updated=0"""
        args: list[Any] = [series_id]
        if model_key is not None:
            query += " AND model_key=?"
            args.append(str(model_key))
        query += " ORDER BY target_timestamp_ms,model_key"
        with self.connect() as conn:
            return [dict(row) for row in conn.execute(query, args).fetchall()]

    def one_step_status(self, series_id, target_ms, keys):
        """Inspect the stored target, including longer horizons left after a skipped origin."""
        with self.connect() as conn:
            rows = conn.execute("""SELECT model_key,forecast_origin_ms,model_version,actual,receipt_status,one_step
                FROM candidate_forecasts WHERE series_id=? AND target_timestamp_ms=?""",
                (series_id, target_ms)).fetchall()
        result = dict.fromkeys(keys, "not_published")
        for key, origin, version, actual, receipt_status, one_step in rows:
            result[key] = ("version_mismatch" if version != MODEL_VERSION else
                           "wrong_horizon" if origin != target_ms-STEP_MS and not one_step else
                           receipt_status or ("unsettled" if actual is None else "settled"))
        return result

    def river_outcomes(self, series_id: str, target_ms: int) -> dict[str, str]:
        """Return persisted outcomes even on a repeated cycle for the same slot."""
        with self.connect() as conn:
            rows = conn.execute("""SELECT model_key,river_updated,impulse_excluded FROM candidate_forecasts
                WHERE series_id=? AND target_timestamp_ms=? AND (forecast_origin_ms=? OR one_step=1)
                  AND model_version=? AND actual IS NOT NULL""",
                (series_id, target_ms, target_ms-STEP_MS, MODEL_VERSION)).fetchall()
        return {key: ("excluded" if excluded else "learned" if done else "deferred")
                for key, done, excluded in rows}

    def mark_river_updated(self, series_id: str, model_key: str, target_ms: int, impulse_excluded: bool) -> None:
        with self.connect() as conn:
            changed = conn.execute(
                "UPDATE candidate_forecasts SET river_updated=1,impulse_excluded=? "
                "WHERE series_id=? AND model_key=? AND target_timestamp_ms=? "
                "AND actual IS NOT NULL AND river_updated=0",
                (int(impulse_excluded), series_id, model_key, int(target_ms)),
            )
            # Idempotent on a repeated settlement / recovery call; a second
            # acknowledgement must never inflate River update counters.
            if changed.rowcount and not impulse_excluded:
                conn.execute("""UPDATE candidate_state SET river_updates=river_updates+1,
                    river_last_update_timestamp_ms=MAX(river_last_update_timestamp_ms,?)
                    WHERE series_id=? AND model_key=?""",
                    (int(target_ms), series_id, model_key))

    def river_update_count(self, series_id: str, model_key: str) -> int:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT river_updates FROM candidate_state WHERE series_id=? AND model_key=?",
                (series_id, model_key),
            ).fetchone()
        return int(row[0]) if row else 0

    def calibration_pads(self, series_id: str, model_key: str, model_version: int = MODEL_VERSION,
                         window_days: int = 7, minimum_samples: int = 60) -> tuple[float | None, float | None, int]:
        """Rolling conformal padding from settled, non-impulse forecasts for this candidate."""
        cutoff = int(time.time() * 1000) - int(window_days) * 86_400_000
        with self.connect() as conn:
            rows = conn.execute("""SELECT q10_log,q25_log,q75_log,q90_log,actual
                FROM candidate_forecasts
                WHERE series_id=? AND model_key=? AND actual IS NOT NULL
                  AND impulse_excluded=0 AND river_updated=1 AND model_version=? AND target_timestamp_ms>=?
                  AND (target_timestamp_ms-forecast_origin_ms=? OR one_step=1)
                ORDER BY target_timestamp_ms DESC LIMIT 10000""",
                (series_id, model_key, int(model_version), cutoff, STEP_MS)).fetchall()
        if len(rows) < minimum_samples:
            return None, None, len(rows)
        scores50: list[float] = []
        scores80: list[float] = []
        for row in rows:
            actual_log = math.log1p(max(float(row["actual"]), 0.0))
            scores50.append(max(float(row["q25_log"]) - actual_log,
                                actual_log - float(row["q75_log"]), 0.0))
            scores80.append(max(float(row["q10_log"]) - actual_log,
                                actual_log - float(row["q90_log"]), 0.0))
        def finite_quantile(values: list[float], coverage: float) -> float:
            ordered = sorted(values)
            rank = min(len(ordered), max(1, math.ceil((len(ordered) + 1) * coverage)))
            return max(0.0, float(ordered[rank - 1]))
        return finite_quantile(scores50, 0.50), finite_quantile(scores80, 0.80), len(rows)

    def reset_model_generation(self) -> None:
        """Discard stale candidate comparisons when a new incompatible model generation is published."""
        with self.connect() as conn:
            conn.execute("DELETE FROM candidate_forecasts")
            conn.execute("DELETE FROM candidate_replay")
            conn.execute("DELETE FROM candidate_state")

    def set_trained(self, series_id: str, model_key: str, trained_at_ms: int) -> None:
        with self.connect() as conn:
            conn.execute("""INSERT INTO candidate_state(series_id,model_key,trained_at_ms)
                VALUES(?,?,?) ON CONFLICT(series_id,model_key) DO UPDATE SET trained_at_ms=excluded.trained_at_ms""",
                (series_id, model_key, int(trained_at_ms)))

    def series_states(self, series_id: str) -> list[dict[str, Any]]:
        with self.connect() as conn:
            return [dict(row) for row in conn.execute(
                "SELECT * FROM candidate_state WHERE series_id=?", (series_id,))]

    def comparison(self, window_days: int = 7, model_version: int | None = None) -> dict[str, Any]:
        cutoff = int(time.time() * 1000) - window_days * 86_400_000
        with self.connect() as conn:
            states = [dict(r) for r in conn.execute("SELECT * FROM candidate_state ORDER BY series_id,model_key")]
            # Keep large feature payloads out of every rolling comparison.
            sql = """SELECT series_id,model_key,target_timestamp_ms,settled_at_ms,actual,expected_log,
                q10_log,q25_log,q50_log,q75_log,q90_log,lower_50_log,upper_50_log,lower_80_log,upper_80_log,
                river_updated,impulse_excluded FROM candidate_forecasts
                WHERE actual IS NOT NULL AND settled_at_ms>=? AND target_timestamp_ms>=?
                AND (target_timestamp_ms-forecast_origin_ms=? OR one_step=1)"""
            params = [cutoff, cutoff, STEP_MS]
            if model_version is not None:
                sql += " AND model_version=?"
                params.append(int(model_version))
            rows = conn.execute(sql + " ORDER BY series_id,model_key,target_timestamp_ms", params).fetchall()
        groups: dict[str, dict[str, Any]] = {}
        selection_rows: dict[str, dict[int, dict[str, float]]] = {}
        for row in rows:
            key = f"{row['series_id']}:{row['model_key']}"
            g = groups.setdefault(key, {"series_id": row["series_id"], "model_key": row["model_key"], "n": 0,
                "abs_error": 0.0, "sq_error": 0.0, "pinball_sum": 0.0,
                "covered50": 0, "covered80": 0, "width50": 0.0, "width80": 0.0,
                "river_updates": 0, "impulse_excluded": 0,
                "abs_error_actual": 0.0, "sq_error_actual": 0.0,
                "abs_actual_sum": 0.0, "signed_error_actual": 0.0,
                "within5": 0, "within10": 0,
                "last_settled_at_ms": 0, "last_target_timestamp_ms": 0})
            actual_raw = max(0.0, float(row["actual"]))
            predicted_raw = max(0.0, math.expm1(float(row["expected_log"])))
            actual = math.log1p(actual_raw)
            error = actual - float(row["expected_log"])
            raw_error = predicted_raw - actual_raw
            raw_abs_error = abs(raw_error)
            g["n"] += 1
            g["abs_error"] += abs(error)
            g["sq_error"] += error * error
            g["abs_error_actual"] += raw_abs_error
            g["sq_error_actual"] += raw_error * raw_error
            g["abs_actual_sum"] += abs(actual_raw)
            g["signed_error_actual"] += raw_error
            relative_error = raw_abs_error / abs(actual_raw) if abs(actual_raw) > 1e-12 else (0.0 if raw_abs_error <= 1e-12 else math.inf)
            g["within5"] += int(relative_error <= 0.05)
            g["within10"] += int(relative_error <= 0.10)
            g["last_settled_at_ms"] = max(g["last_settled_at_ms"], int(row["settled_at_ms"] or 0))
            g["last_target_timestamp_ms"] = max(g["last_target_timestamp_ms"], int(row["target_timestamp_ms"]))
            row_pinball = 0.0
            for q, col in ((0.10,"q10_log"),(0.25,"q25_log"),(0.50,"q50_log"),(0.75,"q75_log"),(0.90,"q90_log")):
                e = actual - float(row[col])
                row_pinball += max(q * e, (q - 1) * e)
            g["pinball_sum"] += row_pinball
            # Selection must not be driven by guarded/impulse rows or samples
            # whose River update was intentionally withheld. Keep these fields
            # separate so the published live error metrics above retain their
            # established semantics.
            if not row["impulse_excluded"] and row["river_updated"]:
                selection_rows.setdefault(row["series_id"], {}).setdefault(
                    int(row["target_timestamp_ms"]), {}
                )[row["model_key"]] = row_pinball
            g["covered50"] += int(float(row["lower_50_log"]) <= actual <= float(row["upper_50_log"]))
            g["covered80"] += int(float(row["lower_80_log"]) <= actual <= float(row["upper_80_log"]))
            g["width50"] += float(row["upper_50_log"]) - float(row["lower_50_log"])
            g["width80"] += float(row["upper_80_log"]) - float(row["lower_80_log"])
            g["river_updates"] += int(row["river_updated"] and not row["impulse_excluded"])
            g["impulse_excluded"] += int(row["impulse_excluded"])
        selection_groups: dict[str, dict[str, Any]] = {}
        for series_id, by_target in selection_rows.items():
            try:
                required = config.profile(series_id).tree_models
            except KeyError:
                continue
            totals = {model_key: 0.0 for model_key in required}
            paired = 0
            latest = None
            for target, values in by_target.items():
                if all(model_key in values for model_key in required):
                    paired += 1
                    for model_key in required:
                        totals[model_key] += values[model_key]
                    latest = target if latest is None else max(latest, target)
            selection_groups[series_id] = {"n": paired, "totals": totals, "last": latest}
        for g in groups.values():
            n = max(1, g["n"])
            g["mae_log1p"] = g.pop("abs_error") / n
            g["rmse_log1p"] = math.sqrt(g.pop("sq_error") / n)
            g["mean_pinball_loss"] = g.pop("pinball_sum") / (n * 5)
            g["coverage_50"] = g.pop("covered50") / n
            g["coverage_80"] = g.pop("covered80") / n
            g["mean_width_50_log1p"] = g.pop("width50") / n
            g["mean_width_80_log1p"] = g.pop("width80") / n
            g["mae_actual"] = g.pop("abs_error_actual") / n
            g["rmse_actual"] = math.sqrt(g.pop("sq_error_actual") / n)
            actual_sum = g.pop("abs_actual_sum")
            signed_error = g.pop("signed_error_actual")
            g["wape_pct"] = g["mae_actual"] * n / actual_sum * 100 if actual_sum > 1e-12 else None
            g["bias_pct"] = signed_error / actual_sum * 100 if actual_sum > 1e-12 else None
            g["success_rate_5pct"] = g.pop("within5") / n * 100
            g["success_rate_10pct"] = g.pop("within10") / n * 100
            g["last_settled_at_ms"] = g["last_settled_at_ms"] or None
            g["last_target_timestamp_ms"] = g["last_target_timestamp_ms"] or None
            selected = selection_groups.get(g["series_id"])
            if selected and g["model_key"] not in selected["totals"]:
                selected = None
            paired_n = int(selected["n"]) if selected else 0
            g["selection_n"] = paired_n
            g["selection_mean_pinball_loss"] = (
                selected["totals"][g["model_key"]] / (paired_n * 5)
                if selected and paired_n else None
            )
            g["selection_last_target_timestamp_ms"] = selected["last"] if selected else None
        return {"window_days": window_days, "generated_at_ms": int(time.time()*1000),
                "candidate_state": states, "metrics": list(groups.values()),
                "metric_policy": "settled live forecasts only; per-point absolute error, WAPE, bias, 5%/10% tolerance hit rates and empirical interval coverage; holdout replay excluded; selection_* fields use only paired settled non-impulse processed one-step targets"}
