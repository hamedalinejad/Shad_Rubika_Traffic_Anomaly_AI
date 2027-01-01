from __future__ import annotations

import json
import math
import sqlite3
import time
from pathlib import Path
from typing import Any

from ai_engine.model import MODEL_VERSION, STEP_MS
from sqlite_support import connect_sqlite


class AIStateStore:
    """Independent durable state for AI forecasts and online residual calibration."""
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            conn.executescript("""
            CREATE TABLE IF NOT EXISTS forecasts (
                series_id TEXT NOT NULL,
                target_timestamp_ms INTEGER NOT NULL,
                forecast_origin_ms INTEGER NOT NULL,
                expected_log REAL NOT NULL,
                lower_50_log REAL NOT NULL,
                upper_50_log REAL NOT NULL,
                lower_80_log REAL NOT NULL,
                upper_80_log REAL NOT NULL,
                model_z REAL,
                actual REAL,
                settled_at_ms INTEGER,
                model_version INTEGER NOT NULL,
                calibration_eligible INTEGER NOT NULL DEFAULT 1,
                PRIMARY KEY(series_id, target_timestamp_ms)
            );
            CREATE INDEX IF NOT EXISTS idx_ai_forecasts_ts ON forecasts(series_id,target_timestamp_ms);
            CREATE TABLE IF NOT EXISTS model_state (
                series_id TEXT PRIMARY KEY,
                trained_at_ms INTEGER NOT NULL DEFAULT 0,
                last_processed_slot_ms INTEGER NOT NULL DEFAULT 0,
                ewma_abs_error REAL,
                reference_abs_error REAL,
                drift_observations INTEGER NOT NULL DEFAULT 0,
                drift_streak INTEGER NOT NULL DEFAULT 0,
                drift_detected INTEGER NOT NULL DEFAULT 0,
                updated_at_ms INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS ai_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                series_id TEXT NOT NULL,
                timestamp_ms INTEGER NOT NULL,
                event_type TEXT NOT NULL,
                details_json TEXT NOT NULL
            );
            """)
            model_state_columns = {str(row[1]) for row in conn.execute("PRAGMA table_info(model_state)")}
            if "drift_observations" not in model_state_columns:
                conn.execute("ALTER TABLE model_state ADD COLUMN drift_observations INTEGER NOT NULL DEFAULT 0")
            forecast_columns = {str(row[1]) for row in conn.execute("PRAGMA table_info(forecasts)")}
            if "issued_ms" not in forecast_columns:
                conn.execute("ALTER TABLE forecasts ADD COLUMN issued_ms INTEGER")
            if "calibration_eligible" not in forecast_columns:
                conn.execute("ALTER TABLE forecasts ADD COLUMN calibration_eligible INTEGER NOT NULL DEFAULT 1")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_ai_calibration ON forecasts(series_id,calibration_eligible,target_timestamp_ms)")

    def connect(self) -> sqlite3.Connection:
        conn = connect_sqlite(self.path, timeout=20, close_on_exit=True)
        conn.row_factory = sqlite3.Row
        if str(conn.execute("PRAGMA journal_mode").fetchone()[0]).lower() != "wal":
            conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA busy_timeout=20000")
        return conn

    def insert_forecasts(self, series_id: str, rows: list[dict[str, Any]]) -> int:
        if not rows:
            return 0
        with self.connect() as conn:
            before = conn.total_changes
            conn.executemany("""INSERT OR IGNORE INTO forecasts
                (series_id,target_timestamp_ms,forecast_origin_ms,expected_log,lower_50_log,upper_50_log,
                 lower_80_log,upper_80_log,model_z,actual,settled_at_ms,model_version,issued_ms)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""", [(
                    series_id, int(r["target_timestamp_ms"]), int(r.get("forecast_origin_ms") or int(r["target_timestamp_ms"])-STEP_MS),
                    float(r["expected_log"]), float(r["lower_50_log"]), float(r["upper_50_log"]),
                    float(r["lower_80_log"]), float(r["upper_80_log"]),
                    float(r["model_z"]) if r.get("model_z") is not None else None,
                    float(r["actual"]) if r.get("actual") is not None else None,
                    int(time.time()*1000) if r.get("actual") is not None else None,
                    int(r.get("model_version") or MODEL_VERSION),
                    int(time.time()*1000) if r.get("actual") is None else None,
                ) for r in rows])
            return conn.total_changes - before

    def delete_forecasts_before_version(self, model_version: int) -> int:
        """Remove only stale AI forecasts from older incompatible model generations."""
        with self.connect() as conn:
            cur = conn.execute("DELETE FROM forecasts WHERE model_version < ?", (int(model_version),))
            return int(cur.rowcount)

    def reset_model_generation(self) -> int:
        """Remove forecasts and drift reference state from the previous batch generation.

        Model version numbers describe the feature/algorithm contract, not an
        individual training run. Keeping same-version forecasts after a retrain
        would mix predictions from different model weights in the selected chart
        and would compare new errors against the previous model's drift baseline.
        The new generation's holdout is reinserted immediately after this call.
        Historical event records are intentionally retained for auditability.
        """
        with self.connect() as conn:
            cur = conn.execute("DELETE FROM forecasts")
            conn.execute("""UPDATE model_state SET last_processed_slot_ms=0,
                ewma_abs_error=NULL,reference_abs_error=NULL,drift_observations=0,
                drift_streak=0,drift_detected=0,updated_at_ms=?""", (int(time.time() * 1000),))
            return int(cur.rowcount)

    def upsert_historical_holdout(self, series_id: str, rows: list[dict[str, Any]]) -> int:
        """Persist only out-of-sample chronological holdout predictions for chart replay."""
        if not rows:
            return 0
        with self.connect() as conn:
            before = conn.total_changes
            conn.executemany("""INSERT INTO forecasts
                (series_id,target_timestamp_ms,forecast_origin_ms,expected_log,lower_50_log,upper_50_log,
                 lower_80_log,upper_80_log,model_z,actual,settled_at_ms,model_version,calibration_eligible)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,1)
                ON CONFLICT(series_id,target_timestamp_ms) DO UPDATE SET
                    forecast_origin_ms=excluded.forecast_origin_ms,
                    expected_log=excluded.expected_log,
                    lower_50_log=excluded.lower_50_log,
                    upper_50_log=excluded.upper_50_log,
                    lower_80_log=excluded.lower_80_log,
                    upper_80_log=excluded.upper_80_log,
                    model_z=excluded.model_z,
                    actual=excluded.actual,
                    settled_at_ms=excluded.settled_at_ms,
                    model_version=excluded.model_version,
                    calibration_eligible=1""", [(
                series_id, int(r["target_timestamp_ms"]), int(r["forecast_origin_ms"]),
                float(r["expected_log"]), float(r["lower_50_log"]), float(r["upper_50_log"]),
                float(r["lower_80_log"]), float(r["upper_80_log"]),
                float(r["model_z"]) if r.get("model_z") is not None else None,
                float(r["actual"]), int(time.time()*1000), int(r.get("model_version") or MODEL_VERSION),
            ) for r in rows])
            return conn.total_changes - before

    def settle(self, series_id: str, slot_ms: int, actual: float) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM forecasts WHERE series_id=? AND target_timestamp_ms=? AND actual IS NULL", (series_id, int(slot_ms))).fetchone()
            if row is None:
                return None
            conn.execute("UPDATE forecasts SET actual=?,settled_at_ms=? WHERE series_id=? AND target_timestamp_ms=? AND actual IS NULL",
                         (float(actual), int(time.time()*1000), series_id, int(slot_ms)))
            return dict(row)

    def settle_many(self, series_id: str, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not rows:
            return []
        from ai_engine.band_evidence import _receipt
        by_slot = {int(r["timestamp_ms"]): r for r in rows}
        with self.connect() as conn:
            forecasts = conn.execute(
                "SELECT * FROM forecasts WHERE series_id=? AND actual IS NULL AND calibration_eligible=1 AND target_timestamp_ms BETWEEN ? AND ?",
                (series_id, min(by_slot), max(by_slot)),
            ).fetchall()
            now_ms = int(time.time()*1000)
            settled = []
            for forecast in forecasts:
                item = dict(forecast)
                if int(item["target_timestamp_ms"]) not in by_slot:
                    continue
                observed = by_slot[int(item["target_timestamp_ms"])]
                received = _receipt(observed)
                if (not received or not item["issued_ms"] or item["issued_ms"] >= received
                        or item["target_timestamp_ms"] - item["forecast_origin_ms"] != STEP_MS):
                    conn.execute("UPDATE forecasts SET calibration_eligible=0 WHERE series_id=? AND target_timestamp_ms=?",
                                 (series_id, item["target_timestamp_ms"]))
                    continue
                actual = float(observed["value"])
                conn.execute("UPDATE forecasts SET actual=?,settled_at_ms=? WHERE series_id=? AND target_timestamp_ms=? AND actual IS NULL",
                             (actual, now_ms, series_id, int(item["target_timestamp_ms"])))
                item["actual"] = actual
                settled.append(item)
            return settled

    def update_settled_z(self, series_id: str, slot_ms: int, z_score: float) -> None:
        with self.connect() as conn:
            conn.execute("UPDATE forecasts SET model_z=? WHERE series_id=? AND target_timestamp_ms=?", (float(z_score), series_id, int(slot_ms)))

    def calibration_pads(self, series_id: str, default50: float, default80: float, window_days: int = 7) -> tuple[float, float, int]:
        lower = int(time.time()*1000) - window_days*86_400_000
        with self.connect() as conn:
            rows = conn.execute("""SELECT expected_log,lower_50_log,upper_50_log,lower_80_log,upper_80_log,actual
                FROM forecasts WHERE series_id=? AND actual IS NOT NULL AND calibration_eligible=1
                  AND (model_z IS NULL OR ABS(model_z)<3.0) AND target_timestamp_ms>=?
                ORDER BY target_timestamp_ms DESC LIMIT 10000""", (series_id, lower)).fetchall()
        if len(rows) < 30:
            return float(default50), float(default80), len(rows)
        scores50, scores80 = [], []
        import numpy as np
        for row in rows:
            actual_log = math.log1p(max(float(row["actual"]), 0.0))
            scores50.append(max(float(row["lower_50_log"])-actual_log, actual_log-float(row["upper_50_log"]), 0.0))
            scores80.append(max(float(row["lower_80_log"])-actual_log, actual_log-float(row["upper_80_log"]), 0.0))
        # Online conformal residual correction: only settled past forecasts are used.
        pad50 = max(0.0, float(np.quantile(scores50, 0.50, method="higher")))
        pad80 = max(0.0, float(np.quantile(scores80, 0.80, method="higher")))
        return pad50, pad80, len(rows)


    def mark_calibration_excluded(self, series_id: str, slot_ms: int) -> None:
        with self.connect() as conn:
            conn.execute(
                "UPDATE forecasts SET calibration_eligible=0 WHERE series_id=? AND target_timestamp_ms=?",
                (series_id, int(slot_ms)),
            )

    def record_event(self, series_id: str, timestamp_ms: int, event_type: str, details: dict[str, Any]) -> None:
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO ai_events(series_id,timestamp_ms,event_type,details_json) VALUES(?,?,?,?)",
                (series_id, int(timestamp_ms), str(event_type), json.dumps(details, ensure_ascii=False, allow_nan=False)),
            )

    def update_error_state(self, series_id: str, timestamp_ms: int, abs_error: float) -> dict[str, Any]:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM model_state WHERE series_id=?", (series_id,)).fetchone()
            state = dict(row) if row else {}
            previous = state.get("ewma_abs_error")
            reference = state.get("reference_abs_error")
            ewma = float(abs_error) if previous is None else 0.12*float(abs_error) + 0.88*float(previous)
            reference = float(abs_error) if reference is None else 0.02*float(abs_error) + 0.98*float(reference)
            observations = int(state.get("drift_observations") or 0) + 1
            streak = int(state.get("drift_streak") or 0)
            if reference > 0 and ewma > max(reference*1.8, reference+0.02):
                streak += 1
            else:
                streak = max(0, streak-1)
            drift = streak >= 20
            drift_status = (
                "insufficient_evidence" if observations < 20 or ewma is None or reference is None
                else "drift" if drift
                else "watch" if streak > 0
                else "stable"
            )
            conn.execute("""INSERT INTO model_state(series_id,trained_at_ms,last_processed_slot_ms,ewma_abs_error,
                reference_abs_error,drift_observations,drift_streak,drift_detected,updated_at_ms)
                VALUES(?,?,?,?,?,?,?,?,?) ON CONFLICT(series_id) DO UPDATE SET
                ewma_abs_error=excluded.ewma_abs_error,reference_abs_error=excluded.reference_abs_error,
                drift_observations=excluded.drift_observations,drift_streak=excluded.drift_streak,
                drift_detected=excluded.drift_detected,updated_at_ms=excluded.updated_at_ms""",
                (series_id, int(state.get("trained_at_ms") or 0), int(state.get("last_processed_slot_ms") or 0),
                 ewma, reference, observations, streak, int(drift), int(timestamp_ms)))
            if drift and not bool(state.get("drift_detected")):
                conn.execute("INSERT INTO ai_events(series_id,timestamp_ms,event_type,details_json) VALUES(?,?,?,?)",
                             (series_id, int(timestamp_ms), "drift_detected", json.dumps({"ewma_abs_error":ewma,"reference_abs_error":reference})))
            return {
                "ewma_abs_error": ewma, "reference_abs_error": reference,
                "drift_observations": observations, "drift_streak": streak,
                "drift_detected": drift, "drift_status": drift_status,
            }

    def set_model_state(self, series_id: str, *, trained_at_ms: int | None = None, last_processed_slot_ms: int | None = None, clear_drift: bool = False) -> None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM model_state WHERE series_id=?", (series_id,)).fetchone()
            old = dict(row) if row else {}
            conn.execute("""INSERT INTO model_state(series_id,trained_at_ms,last_processed_slot_ms,ewma_abs_error,
                reference_abs_error,drift_observations,drift_streak,drift_detected,updated_at_ms) VALUES(?,?,?,?,?,?,?,?,?)
                ON CONFLICT(series_id) DO UPDATE SET trained_at_ms=excluded.trained_at_ms,
                last_processed_slot_ms=excluded.last_processed_slot_ms,drift_observations=excluded.drift_observations,
                drift_streak=excluded.drift_streak,drift_detected=excluded.drift_detected,
                updated_at_ms=excluded.updated_at_ms""",
                (series_id, int(trained_at_ms if trained_at_ms is not None else old.get("trained_at_ms",0)),
                 int(last_processed_slot_ms if last_processed_slot_ms is not None else old.get("last_processed_slot_ms",0)),
                 old.get("ewma_abs_error"), old.get("reference_abs_error"),
                 0 if clear_drift else int(old.get("drift_observations") or 0),
                 0 if clear_drift else int(old.get("drift_streak") or 0),
                 0 if clear_drift else int(old.get("drift_detected") or 0), int(time.time()*1000)))

    def get_points(self, series_id: str, timestamps: list[int]) -> list[dict[str, Any]]:
        if not timestamps:
            return []
        low, high = min(timestamps), max(timestamps)
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM forecasts WHERE series_id=? AND target_timestamp_ms BETWEEN ? AND ? ORDER BY target_timestamp_ms",
                                (series_id, low, high)).fetchall()
        result = []
        for row in rows:
            actual = float(row["actual"]) if row["actual"] is not None else None
            expected = math.expm1(float(row["expected_log"]))
            result.append({
                "timestamp_ms": int(row["target_timestamp_ms"]), "expected": max(0.0, expected),
                "lower_50": max(0.0, math.expm1(float(row["lower_50_log"]))),
                "upper_50": max(0.0, math.expm1(float(row["upper_50_log"]))),
                "lower_80": max(0.0, math.expm1(float(row["lower_80_log"]))),
                "upper_80": max(0.0, math.expm1(float(row["upper_80_log"]))),
                "z": float(row["model_z"]) if row["model_z"] is not None else None,
                "actual": actual, "status": "READY" if actual is not None else "FORECAST_PENDING",
                "model_version": int(row["model_version"]),
                "forecast_origin_ms": int(row["forecast_origin_ms"]),
            })
        return result

    def status(self) -> dict[str, Any]:
        with self.connect() as conn:
            models = [dict(r) for r in conn.execute("SELECT * FROM model_state ORDER BY series_id").fetchall()]
            counts = {str(r[0]): int(r[1]) for r in conn.execute("SELECT series_id,COUNT(*) FROM forecasts GROUP BY series_id").fetchall()}
            settled = {str(r[0]): int(r[1]) for r in conn.execute("SELECT series_id,COUNT(*) FROM forecasts WHERE actual IS NOT NULL GROUP BY series_id").fetchall()}
            eligible = {str(r[0]): int(r[1]) for r in conn.execute("SELECT series_id,COUNT(*) FROM forecasts WHERE actual IS NOT NULL AND calibration_eligible=1 GROUP BY series_id").fetchall()}
            events = {str(r[0]): int(r[1]) for r in conn.execute("SELECT event_type,COUNT(*) FROM ai_events GROUP BY event_type").fetchall()}
        for model in models:
            observations = int(model.get("drift_observations") or 0)
            has_reference = model.get("ewma_abs_error") is not None and model.get("reference_abs_error") is not None
            model["drift_status"] = (
                "insufficient_evidence" if observations < 20 or not has_reference
                else "drift" if bool(model.get("drift_detected"))
                else "watch" if int(model.get("drift_streak") or 0) > 0
                else "stable"
            )
        return {"models": models, "forecast_rows": counts, "settled_rows": settled, "calibration_eligible_rows": eligible, "events": events, "state_db": str(self.path)}
