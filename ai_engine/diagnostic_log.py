"""Compact, formula-aware diagnostics for Shad/Rubika AI.

JSONL records aggregate signals and issued forecasts for offline analysis.
Best-effort only — must never stop inference/training.
Includes bug 6: needs_review when a large observed change coincides with an
unavailable event reference.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import time
from pathlib import Path
from typing import Any

from ai_engine.contracts import LOG_SCHEMA_VERSION, graph_name_for_series

INTERVAL_MS = 60 * 60_000
MAX_BYTES = 32 * 1024 * 1024
FILE_NAME = "ai_diagnostics.jsonl"


def _pick(data, *fields):
    return {k: data[k] for k in fields if isinstance(data, dict) and k in data}


def _number(value: Any, places: int = 4) -> float | None:
    try:
        result = float(value)
        return round(result, places) if math.isfinite(result) else None
    except (ValueError, TypeError, OverflowError):
        return None


def _graph_name(sid: Any) -> str | None:
    try:
        return graph_name_for_series(str(sid)) if sid is not None else None
    except Exception:
        return None


class DiagnosticLog:
    def __init__(self, output: Path, interval_ms: int = INTERVAL_MS, *, worker_session=True):
        self.path = Path(output) / FILE_NAME
        self.root = self._infer_root(self.path.parent)
        self.interval_ms = max(60_000, int(interval_ms))
        self.last_snapshot_ms = 0
        self.last_event_signature: str | None = None
        self.last_event_ms = 0
        self.write_failures = 0
        self._last_config_hash = None
        self._last_generation: str | None = None
        self._decision = None
        self._slots: dict = {}
        self.run_id = hashlib.sha256(f"{os.getpid()}:{time.time_ns()}".encode()).hexdigest()[:16]
        self.started_monotonic = time.monotonic()
        self.snapshot_sequence = 0
        if worker_session:
            self._append({
                "v": LOG_SCHEMA_VERSION, "kind": "worker_session_start",
                "timestamp_ms": int(time.time() * 1000), "run_id": self.run_id,
                "pid": os.getpid(), "interval_ms": self.interval_ms,
                "python": platform.python_version(), "platform": platform.platform(),
            })

    @staticmethod
    def _infer_root(output: Path) -> Path:
        output = Path(output)
        if output.name.casefold() == "ai_engine" and output.parent.name.casefold() == "data":
            return output.parent.parent
        if output.name.casefold() == "ai_engine":
            return output.parent
        return output

    def _mirror(self, event: dict[str, Any]) -> None:
        try:
            from system_log import default_log
            default_log(self.root).record(event)
        except Exception:
            pass

    def _append(self, event: dict[str, Any]) -> bool:
        try:
            line = (json.dumps(event, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("ab") as fh:
                fh.write(line)
            self._mirror(event)
            return True
        except Exception:
            self.write_failures += 1
            return False

    def session_end(self, reason):
        self._append(dict(
            v=LOG_SCHEMA_VERSION, kind="worker_session_end",
            timestamp_ms=int(time.time() * 1000), pid=os.getpid(),
            run_id=self.run_id, reason=reason,
            uptime_seconds=round(time.monotonic() - self.started_monotonic, 2),
        ))

    def error(self, stage: str, message: str) -> None:
        self._append({
            "v": LOG_SCHEMA_VERSION, "kind": "error",
            "timestamp_ms": int(time.time() * 1000),
            "run_id": self.run_id, "stage": stage, "message": str(message)[:500],
        })

    def training_completed(self, report: dict[str, Any]) -> None:
        try:
            payload = {k: report[k] for k in report
                       if k in ("model_generation_id", "series", "status", "reason", "source_diagnostics")}
            self._append(dict(
                v=LOG_SCHEMA_VERSION, kind="training_complete",
                timestamp_ms=int(time.time() * 1000), run_id=self.run_id, **payload,
            ))
        except Exception:
            pass

    def snapshot(self, status: dict[str, Any]) -> bool:
        """Best-effort; never raises into the worker."""
        try:
            now = int(time.time() * 1000)
            for sid, row in (status.get("series") or {}).items():
                if isinstance(row, dict):
                    self._record_slot(sid, row, now)
            self._transitions(status, now)
            self.snapshot_sequence += 1
            return True
        except Exception as exc:
            try:
                self.error("snapshot", f"{type(exc).__name__}: {exc}")
            except Exception:
                pass
            return False

    def _record_slot(self, sid, row, now):
        t = row.get("latest_timestamp_ms")
        if type(t) is not int:
            return
        actual = row.get("latest_value")
        models = row.get("models") or {}
        point = (row.get("episodes") or {}).get("latest") or {}
        live = row.get("live_behavior") or {}
        if row.get("latest_timestamp_ms") != t:
            live = {}
        diagnostics = row.get("impulse_diagnostics") or {}
        eligibility = diagnostics.get("river_eligibility")
        learn_block_reasons = diagnostics.get("learn_block_reasons")
        continuity = _pick(diagnostics, "one_step", "missing_forecast_reason")
        continuity.update(_pick(row, "missing_recent_slots", "latest_missing_slot_ms"))
        signature = (
            t, actual, models, point.get("change"), point.get("gap"),
            live.get("guard"), live.get("input_value"), eligibility,
            learn_block_reasons, continuity, row.get("status"),
        )
        if self._slots.get(sid) == signature:
            return
        guard = live.get("guard") or {}
        change = point.get("change")
        # Bug 6: large observed moves must stay visible when model bands are REFERENCE_UNCERTAIN.
        needs_review = None
        try:
            pct = None
            if isinstance(change, dict) and change.get("pct") is not None:
                pct = abs(float(change["pct"]))
            ref_uncertain = (
                guard.get("event_reference_available") is False
                or guard.get("guard_state") == "REFERENCE_UNCERTAIN"
                or guard.get("event_reference_source") == "provisional"
            )
            if pct is not None and pct >= 10 and ref_uncertain:
                needs_review = "large_change_uncertain_reference"
        except (TypeError, ValueError):
            pass
        event = dict(
            v=LOG_SCHEMA_VERSION, kind="slot", timestamp_ms=now, signal=sid,
            graph_name=_graph_name(sid), slot_ms=t,
            actual=actual, models=models, age_sec=round((now - t) / 1000, 2),
            generation_id=row.get("model_generation_id"), status=row.get("status"),
            active_model=row.get("active_model"),
            protected=(row.get("impulse_diagnostics") or {}).get("protected_latest"),
            missing_features=(row.get("feature_health") or {}).get("missing_count"),
            river_updates=row.get("river_updates_by_model_this_cycle"),
            river_eligibility=eligibility,
            learn_block_reasons=learn_block_reasons,
            **continuity,
            clock=live.get("clock"),
            change_pct_by_minutes={
                k: v.get("change_pct") for k, v in (live.get("exact_lag_changes") or {}).items()
            },
            **_pick(live, "input_value", "source_timestamp_ms", "source_lag_seconds"),
            **guard,
            **_pick(point, "lastWeek", "weekPct", "weeks", "weeklyMedian", "gap", "change"),
        )
        if needs_review:
            event["needs_review"] = needs_review
            event["review_note"] = (
                "Observed large change while event reference was unavailable; "
                "model band labels alone omit this."
            )
        self._append(event)
        if not self.write_failures:
            self._slots[sid] = signature

    def _transitions(self, status, now):
        decision = _pick(
            status.get("auto_training"),
            "status", "reason", "policy", "driver", "interval_hours",
        )
        if decision and decision != self._decision:
            self._append(dict(
                v=LOG_SCHEMA_VERSION, kind="training_decision", timestamp_ms=now,
                schedule=_pick(
                    status.get("batch_training"),
                    "trained_at_ms", "retrain_interval_hours",
                    "retrain_due_at_ms", "training_window_days",
                ),
                **decision,
            ))
            self._decision = decision
