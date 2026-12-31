from __future__ import annotations

import argparse
import hashlib
import json
import math
import sqlite3
from ai_engine.durable import replace as durable_replace
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable

import numpy as np

from collector_v4.baseline_source import ROOT, load_v4_registry
from collector_v4.storage import StorageError
from ai_engine.dual_models import (
    MODEL_VERSION, fit_walkforward_snapshot, predict_quantiles,
    river_feature_dict, split_counts,
)
from ai_engine.dual_state import DualStateStore, replay_path
from ai_engine.model import STEP_MS, FEATURE_VERSION, FEATURE_INDEX
from ai_engine.model import build_feature_rows
from ai_engine.graph_config import config
from ai_engine.normal_context import build_context, DEFER_SLOTS
from ai_engine.legacy_context import normal_context as legacy_context
from ai_engine.band_evidence import _receipt
from collector_v4.grid import LAG_SECONDS
from ai_engine.river_online import _new_model, learn_residual, predict_correction
from ai_engine.train_shadow import SERIES, canonical_rows
from src.session_spike import compute_short_term_impulse_signal

REPLAY_PROTOCOL_VERSION = 1
DAY_MS = 86_400_000
RETRAIN_INTERVAL_MS = DAY_MS
CALIBRATION_WINDOW_MS = 7 * DAY_MS
MAX_ONLINE_CALIBRATION_SAMPLES = 7 * 720


def _write_progress(path: Path | None, **values: Any) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"updated_at_ms": int(time.time() * 1000), **values}
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    durable_replace(tmp, path)


def _publish_report(root: Path, report: dict[str, Any]) -> None:
    """Keep the last result of each policy as well as the latest export."""
    output = Path(root) / "data" / "ai_engine"
    output.mkdir(parents=True, exist_ok=True)
    mode = "event_time" if report["event_time"] else "receipt_time"
    for sid, item in report["series"].items():
        item.update(completed_at_ms=report["completed_at_ms"], profile_id=config.profile(sid).fingerprint,
                    training_window_days=min(report["training_window_days"], config.profile(sid).training_window_days))
    for name in (f"walkforward_{mode}_report.json", "walkforward_replay_report.json"):
        path = output / name
        snapshot = report
        if name == f"walkforward_{mode}_report.json" and path.is_file():
            try:
                previous = json.loads(path.read_text(encoding="utf-8"))
            except (ValueError, OSError):
                previous = {}
            if (previous.get("model_version") == MODEL_VERSION
                    and previous.get("replay_protocol_version") == REPLAY_PROTOCOL_VERSION
                    and previous.get("event_time") == report["event_time"]):
                saved = {sid: dict(item, completed_at_ms=item.get("completed_at_ms", previous.get("completed_at_ms")),
                                   training_window_days=item.get("training_window_days", previous.get("training_window_days")))
                         for sid, item in previous.get("series", {}).items()
                         if sid in SERIES and config.profile(sid).matches(item)}
                snapshot = dict(report, series={**saved, **report["series"]})
        content = json.dumps(snapshot, indent=2, ensure_ascii=False, allow_nan=False)
        temp = path.with_suffix(".json.tmp")
        temp.write_text(content, encoding="utf-8")
        durable_replace(temp, path)


def _finite_sample_quantile(values: deque[float], coverage: float) -> float:
    if not values:
        return 0.0
    ordered = np.sort(np.fromiter(values, dtype=np.float64))
    rank = min(len(ordered), max(1, int(math.ceil((len(ordered) + 1) * coverage))))
    return max(0.0, float(ordered[rank - 1]))


def _source_fingerprint(
    series_id: str,
    own_rows: list[dict[str, Any]],
    peer_rows: list[dict[str, Any]],
    window_start_ms: int,
    segment_end_ms: int,
    days: int,
) -> str:
    from ai_engine.weekly import REVISION
    digest = hashlib.blake2b(digest_size=20)
    digest.update(REVISION.encode())
    digest.update(config.profile(series_id).fingerprint.encode())
    digest.update(f"{series_id}|{days}|{MODEL_VERSION}|{FEATURE_VERSION}|{REPLAY_PROTOCOL_VERSION}".encode("utf-8"))
    for label, rows in (("own", own_rows),):
        selected = [
            row for row in rows
            if int(window_start_ms) <= int(row["timestamp_ms"]) <= int(segment_end_ms)
        ]
        digest.update(label.encode("ascii"))
        digest.update(np.asarray([int(row["timestamp_ms"]) for row in selected], dtype=np.int64).tobytes())
        digest.update(np.asarray([float(row["value"]) for row in selected], dtype=np.float64).tobytes())
        if config.profile(series_id).max_sample_gap_seconds:
            for row in selected:
                digest.update(f"{row.get('first_source_timestamp_ms')}:{row.get('source_timestamp_ms')}:{_receipt(row)};".encode())
    return digest.hexdigest()


def _prepare_series(
    sid: str,
    own_rows: list[dict[str, Any]],
    peer_rows: list[dict[str, Any]],
    days: int,
    progress_callback: Callable[[int, int], None] | None = None,
    *, event_time: bool = False,
) -> dict[str, Any]:
    # Issue as soon as the origin is available. The six-minute deadline is
    # an upper bound, not an assumed arrival time. The collector can publish
    # the next slot early; simultaneous batch receipts cannot be scored live.
    original_count = len(own_rows)
    deadline = (LAG_SECONDS+60)*1000
    end = int(own_rows[-1]["timestamp_ms"]) if own_rows else 0
    warm_until = end-40*DAY_MS if days >= 100 else 0
    rejected = dict(unknown=0, late=0, unordered=0)
    if not event_time:
        accepted = []
        watermark = 0
        for row in own_rows:
            stamp = int(row["timestamp_ms"])
            received = _receipt(row)
            native = int(row.get("source_timestamp_ms", stamp)) if row.get("max_sample_gap_seconds") else stamp
            if received is None or received < native:
                rejected["unknown"] += 1
            elif received > max(stamp, warm_until)+deadline:
                rejected["late"] += 1
            elif stamp > warm_until and received <= watermark:
                rejected["unordered"] += 1
            else:
                accepted.append(row)
                # Until the interval closes a later native observation can replace the origin.
                watermark = max(watermark, received, stamp)
        own_rows = accepted
    audit = dict(series_id=sid, rows=len(own_rows), source_rows=original_count, warm_until_ms=warm_until or None,
                 late_or_unknown_receipts=original_count-len(own_rows), rejected_receipts=rejected,
                 event_time=event_time)
    own_ts = np.asarray([int(row["timestamp_ms"]) for row in own_rows], dtype=np.int64)
    own_values = np.asarray([float(row["value"]) for row in own_rows], dtype=np.float64)
    peer_ts, peer_values = [], []
    gap_seconds = config.profile(sid).max_sample_gap_seconds
    from collector_v4.grid import source_breaks
    breaks = source_breaks(own_rows, gap_seconds)
    context = build_context(own_ts, own_values, breaks=breaks if gap_seconds else None, observations=own_rows)
    X, y, target_ts, target_actual = build_feature_rows(
        own_ts, own_values, peer_ts, peer_values,
        progress_callback=progress_callback, context=context, max_gap_seconds=gap_seconds, breaks=breaks,
        irregular=bool(gap_seconds),
    )
    if not len(y):
        return dict(audit, status="insufficient_history", feature_rows=0, segments=[],
                    reason="Need sufficient input history and an observed one-step target")

    # The impulse detector is explicitly causal: the current change is scored
    # against prior changes only. Computing it once over the source is therefore
    # equivalent to evaluating it incrementally during the replay.
    impulse = compute_short_term_impulse_signal(own_ts, own_values)
    impulse_by_timestamp = {
        int(timestamp): bool(impulse["spike_detected"][index])
        for index, timestamp in enumerate(own_ts)
    }

    first_checkpoint_index = None
    # For 100 days: 60 days of initial history, 19 development, 21 evaluation.
    # Shorter operator-selected histories retain the normal warm-up policy.
    split = end-21*DAY_MS
    for index in range(len(target_ts)):
        checkpoint_ms = int(target_ts[index])
        if checkpoint_ms < warm_until:
            continue
        window_start_ms = checkpoint_ms - int(days) * DAY_MS
        first_usable_target_ms = window_start_ms + 61 * STEP_MS
        train_start = int(np.searchsorted(target_ts, first_usable_target_ms, side="left"))
        train_count, calibration_count, holdout_count = split_counts(index + 1 - train_start, config.profile(sid))
        if train_count >= config.profile(sid).min_train_rows and calibration_count >= 300 and holdout_count >= 500:
            first_checkpoint_index = index
            break
    if first_checkpoint_index is None or first_checkpoint_index >= len(target_ts)-1:
        return dict(audit, status="insufficient_history", feature_rows=len(y), segments=[],
                    reason="Insufficient eligible targets after warm-up, fit, calibration and holdout")

    checkpoint_indices = [first_checkpoint_index]
    current_index = first_checkpoint_index
    while True:
        next_index = int(np.searchsorted(
            target_ts, int(target_ts[current_index]) + RETRAIN_INTERVAL_MS, side="left"
        ))
        if next_index >= len(target_ts):
            break
        if next_index <= current_index:
            next_index = current_index + 1
        checkpoint_indices.append(next_index)
        current_index = next_index

    segments: list[dict[str, Any]] = []
    for segment_index, checkpoint_index in enumerate(checkpoint_indices):
        next_checkpoint_index = (
            checkpoint_indices[segment_index + 1]
            if segment_index + 1 < len(checkpoint_indices) else len(target_ts) - 1
        )
        if next_checkpoint_index <= checkpoint_index:
            continue
        checkpoint_ms = int(target_ts[checkpoint_index])
        segment_start_ms = checkpoint_ms + STEP_MS
        segment_end_ms = int(target_ts[next_checkpoint_index])
        window_start_ms = checkpoint_ms - int(days) * DAY_MS
        train_feature_start_ms = window_start_ms + 61 * STEP_MS
        train_start_index = int(np.searchsorted(target_ts, train_feature_start_ms, side="left"))
        train_end_index = checkpoint_index + 1
        train_count, calibration_count, holdout_count = split_counts(train_end_index - train_start_index, config.profile(sid))
        if train_count < config.profile(sid).min_train_rows or calibration_count < 300 or holdout_count < 500:
            continue
        segment_indices = np.arange(checkpoint_index + 1, next_checkpoint_index + 1, dtype=np.int64)
        if not len(segment_indices):
            continue
        fingerprint = _source_fingerprint(
            sid, own_rows, peer_rows, window_start_ms, segment_end_ms, days,
        )
        expected_slots = max(0, int((segment_end_ms - segment_start_ms) // STEP_MS) + 1)
        segments.append({
            "checkpoint_index": checkpoint_index,
            "next_checkpoint_index": next_checkpoint_index,
            "checkpoint_ms": checkpoint_ms,
            "segment_start_ms": segment_start_ms,
            "segment_end_ms": segment_end_ms,
            "window_start_ms": window_start_ms,
            "train_start_index": train_start_index,
            "train_end_index": train_end_index,
            "segment_indices": segment_indices,
            "training_rows": train_count,
            "calibration_rows": calibration_count,
            "holdout_rows": holdout_count,
            "source_fingerprint": fingerprint,
            "expected_slots": expected_slots,
        })
    if not segments:
        return dict(audit, status="insufficient_history", feature_rows=len(y), segments=[],
                    reason="No complete forecast segment after warm-up")
    value_by_timestamp = {int(t): float(v) for t, v in zip(own_ts, own_values)}
    origin_by_target = {int(target): int(previous) for previous, target in zip(own_ts, own_ts[1:])}
    legacy_X = guard_X = legacy_guard = None
    if not gap_seconds:
        legacy_X = build_feature_rows(own_ts, own_values, legacy=True, max_gap_seconds=gap_seconds, breaks=breaks)[0]
        guard_X = build_feature_rows(own_ts, own_values, legacy=True, context=context, max_gap_seconds=gap_seconds, breaks=breaks)[0]
        legacy_guard = legacy_context(own_ts, own_values)[1]
    return {
        **audit, "status": "ready", "evaluation_after": split,
        "context": context, "legacy_X": legacy_X, "guard_X": guard_X,
        "legacy_guard": legacy_guard,
        "feature_rows": len(y), "X": X, "y": y, "target_ts": target_ts,
        "target_actual": target_actual, "own_rows": own_rows, "peer_rows": peer_rows,
        "own_value_by_timestamp": value_by_timestamp,
        "origin_by_target": origin_by_target,
        "impulse_by_timestamp": impulse_by_timestamp,
        "segments": segments,
    }


def _predict_segment(
    sid: str,
    model_key: str,
    model_payload: dict[str, Any],
    X: np.ndarray,
    target_ts: np.ndarray,
    target_actual: np.ndarray,
    own_value_by_timestamp: dict[int, float],
    impulse_by_timestamp: dict[int, bool],
    retrain_timestamp_ms: int,
    progress_callback: Callable[[int, int], None] | None = None,
    *, context=None, origin_by_target: dict[int, int] | None = None,
) -> list[dict[str, Any]]:
    if any(int(b) <= int(a) for a, b in zip(target_ts, target_ts[1:])):
        raise ValueError("Duplicate or unordered replay targets")
    if not len(target_ts):
        return []
    quantiles = predict_quantiles(model_key, model_payload["models"], X)
    # Live V6 resets River when a new batch generation is published. Each
    # historical 24-hour generation therefore starts with a clean residual learner.
    river_model = _new_model()
    scores50: deque[float] = deque(maxlen=MAX_ONLINE_CALIBRATION_SAMPLES)
    scores80: deque[float] = deque(maxlen=MAX_ONLINE_CALIBRATION_SAMPLES)
    output: list[dict[str, Any]] = []
    pad50_offline = float(model_payload["pad50_log"])
    pad80_offline = float(model_payload["pad80_log"])
    training_cutoff_ms = int(model_payload["training_cutoff_timestamp_ms"])
    deferred = deque()

    for index, target_raw in enumerate(target_ts):
        target_ms = int(target_raw)
        origin_ms = int((origin_by_target or {}).get(target_ms, target_ms - STEP_MS))
        features = {
            f"f{feature_index}": (
                float(value) if math.isfinite(float(value)) else float("nan")
            )
            for feature_index, value in enumerate(X[index])
        }
        river_features = river_feature_dict(features, config.profile(model_payload["series_id"]).feature_names)
        correction = predict_correction(river_model, river_features)
        q10 = float(quantiles[0.10][index]) + correction
        q25 = float(quantiles[0.25][index]) + correction
        q50 = float(quantiles[0.50][index]) + correction
        q75 = float(quantiles[0.75][index]) + correction
        q90 = float(quantiles[0.90][index]) + correction

        if len(scores50) >= config.profile(model_payload["series_id"]).online_calibration_samples:
            pad50 = _finite_sample_quantile(scores50, 0.50)
            pad80 = _finite_sample_quantile(scores80, 0.80)
        else:
            pad50, pad80 = pad50_offline, pad80_offline

        actual = max(0.0, float(target_actual[index]))
        actual_log = math.log1p(actual)
        expected_log = q50
        sigma = max((q90 - q10) / 2.563, 0.015)
        impulse_excluded = bool(impulse_by_timestamp.get(target_ms, False))
        if context is not None:
            if target_ms in context.blocked:
                impulse_excluded = True
            elif context.decision(target_ms).state in ("EXPECTED_TREND", "RECOVERY"):
                impulse_excluded = False
        naive_actual = own_value_by_timestamp.get(origin_ms)
        if naive_actual is None:
            # Feature rows are only emitted for contiguous own-series slots, so
            # this is a defensive guard and should not be reached for valid rows.
            continue
        naive_expected_log = math.log1p(max(float(naive_actual), 0.0))
        output.append({
            "target_timestamp_ms": target_ms,
            "forecast_origin_ms": origin_ms,
            "expected_log": expected_log,
            "q10_log": q10, "q25_log": q25, "q50_log": q50,
            "q75_log": q75, "q90_log": q90,
            "lower_50_log": q25 - pad50,
            "upper_50_log": q75 + pad50,
            "lower_80_log": q10 - pad80,
            "upper_80_log": q90 + pad80,
            "model_z": (actual_log - expected_log) / sigma,
            "actual": actual,
            "naive_expected_log": naive_expected_log,
            "river_correction_log": correction,
            "river_updated": False,
            "impulse_excluded": impulse_excluded,
            "training_cutoff_timestamp_ms": training_cutoff_ms,
            "retrain_timestamp_ms": int(retrain_timestamp_ms),
            "model_version": MODEL_VERSION,
        })

        # Strict prequential order: score first, then expose the actual to River
        # and conformal calibration. Impulse samples are excluded from both.
        if target_ms - origin_ms == STEP_MS:
            deferred.append((output[-1], river_features, actual_log))
        else:
            output[-1]["river_updated"] = False
        while deferred:
            row, features_at_issue, truth = deferred[0]
            stamp = row["target_timestamp_ms"]
            if context is not None and stamp in context.blocked:
                label = context.label(stamp, target_ms)
                if label == "EXPECTED_TREND":
                    row.update(river_updated=True, impulse_excluded=False)
                elif (label == "SUSPECTED_SHOCK" and context.decision(target_ms).start is not None
                      and context.decision(target_ms).start <= stamp
                      and context.decision(target_ms).age <= DEFER_SLOTS
                      and context.decision(target_ms).state in ("SUSPECTED_SHOCK", "SUSTAINED_CHANGE")):
                    break
            deferred.popleft()
            if not row["impulse_excluded"]:
                learn_residual(river_model, features_at_issue, truth-row["expected_log"]+row["river_correction_log"])
                row["river_updated"] = True
                scores50.append(max(row["q25_log"]-truth, truth-row["q75_log"], 0.))
                scores80.append(max(row["q10_log"]-truth, truth-row["q90_log"], 0.))
        if progress_callback and ((index + 1) % 120 == 0 or index + 1 == len(target_ts)):
            progress_callback(index + 1, len(target_ts))
    return output


def _comparison(item, segment, rows_by_model):
    """Compare frozen formulas on common targets, without updating live artifacts."""
    idx = segment["segment_indices"]
    ts = item["target_ts"][idx]
    actual = item["target_actual"][idx]
    ctx = item["context"]
    train = slice(segment["train_start_index"], segment["train_end_index"])
    origin_map = item.get("origin_by_target") or {}
    old = {}
    if item.get("legacy_X") is not None and item.get("guard_X") is not None:
        old = fit_walkforward_snapshot(item["series_id"], item["legacy_X"][train], item["y"][train],
                                       item["target_ts"][train], segment["checkpoint_ms"],
                                       legacy_guard=item["legacy_guard"])
    predictions = {
        "persistence": np.array([item["own_value_by_timestamp"][int(origin_map.get(int(t), int(t)-STEP_MS))] for t in ts]),
        "last_week": np.expm1(item["X"][idx, FEATURE_INDEX["lag_exact_slot_1w"]].astype(float)),
        "scaled_week": np.expm1([ctx.weekly(int(origin_map.get(int(t), int(t)-STEP_MS))).scaled_last for t in ts]),
        "six_week": np.expm1(item["X"][idx, FEATURE_INDEX["weekly_scaled_expected"]].astype(float)),
    }
    for key in old:
        for variant in ("legacy", "guard"):
            q = predict_quantiles(key, old[key]["models"], item[variant+"_X"][idx])
            predictions[f"{key}_{variant}"] = np.expm1(q[.5])
        predictions[key] = np.array([math.expm1(r["expected_log"]) for r in rows_by_model[key]])
    common = np.isfinite(np.stack(list(predictions.values()))).all(axis=0)
    result = {}
    evaluation = ts > item["evaluation_after"]
    # Define a ramp using only pre-issue evidence. Conditioning on a future
    # increase in the actual would bias reported errors downward for high forecasts.
    from ai_engine.weekly import slot
    morning = np.array([5*60 <= slot(int(t))[1] < 11*60 for t in ts])
    expected_rise = ((item["X"][idx, FEATURE_INDEX["weekly_growth_20m"]] > .02)
                     & (item["X"][idx, FEATURE_INDEX["weekly_confidence"]] >= .6))
    for period, mask in (("development", ~evaluation), ("evaluation", evaluation),
                         ("morning_rise", evaluation & morning & expected_rise)):
        # Store target sums by day, so resuming a replay preserves paired metrics.
        use = common & mask
        result[period] = dict(n=int(use.sum()), eligible=int(mask.sum()), actual=float(actual[use].sum()),
                              errors={k:float(np.abs(v[use]-actual[use]).sum()) for k,v in predictions.items()})
    return result


def _paired_summary(parts):
    result = {}
    for period in ("development", "evaluation", "morning_rise"):
        rows = [part[period] for part in parts]
        total = sum(row["actual"] for row in rows)
        result[period] = dict(n=sum(row["n"] for row in rows), eligible=sum(row["eligible"] for row in rows),
                              wape_pct={k:round(100*sum(r["errors"][k] for r in rows)/total, 4)
                                        for k in rows[0]["errors"]} if total else {})
    return result


def _issued_summary(root, sid, item):
    """Measure archived alternatives separately from simulated tree forecasts."""
    from ai_engine.band_evidence import load
    from ai_engine.compact_metrics import _interval_scores
    start = item["evaluation_after"]+STEP_MS
    end = int(item["target_ts"][-1])
    points, failures, _ = load(root, sid, item["own_rows"], start, end)
    scores = _interval_scores(points, item["own_value_by_timestamp"], config.profile(sid).models)
    scores["unavailable"] = failures
    return scores


def run_walkforward_replay(
    days: int = 100,
    root: Path = ROOT,
    progress_file: Path | None = None,
    *, event_time: bool = False, series_ids=None,
) -> dict[str, Any]:
    from ai_engine.generation_lock import generation_lock
    with generation_lock(Path(root) / "data" / "ai_engine" / "replay"):
        scope = SERIES if series_ids is None else tuple(series_ids)
        if not scope or len(set(scope)) != len(scope) or set(scope) - set(SERIES):
            raise ValueError("Invalid replay series selection")
        return _run_locked(days, root, progress_file, event_time=event_time, scope=scope)


def _run_locked(days, root, progress_file, *, event_time=False, scope=SERIES):
    if not 30 <= int(days) <= 365:
        raise ValueError("days must be between 30 and 365")
    started_ms = int(time.time() * 1000)
    _write_progress(progress_file, status="running", phase="validating_source", percent=1,
                    days=int(days), message="Validating Collector V4 historical source")
    registry = load_v4_registry(root)
    data: dict[str, list[dict[str, Any]]] = {}
    prepared: dict[str, dict[str, Any]] = {}
    for index, sid in enumerate(scope):
        _write_progress(progress_file, status="running", phase="loading_history",
                        percent=2 + index * 4 // len(scope), days=int(days), current_series=sid,
                        message=f"Loading {sid} from Collector V4 read-only")
        try:
            data[sid] = canonical_rows(registry[sid], min(int(days), config.profile(sid).training_window_days), root, bounded_read=True)
        except (KeyError, OSError, ValueError, sqlite3.Error, StorageError) as exc:
            prepared[sid] = dict(series_id=sid, status="source_unavailable", source_rows=0, rows=0,
                                 feature_rows=0, segments=[], reason=f"{type(exc).__name__}: {exc}"[:180])

    for index, sid in enumerate(scope):
        if sid not in data:
            continue
        _write_progress(progress_file, status="running", phase="preparing_features",
                        percent=6 + index * 4 // len(scope), days=int(days), current_series=sid,
                        source_rows=len(data[sid]), message=f"Preparing causal features for {sid}")
        def feature_progress(current: int, total: int, series_id: str = sid, base: float = 6 + index * 4 / len(scope)) -> None:
            _write_progress(
                progress_file, status="running", phase="preparing_features",
                percent=min(10, base + 4 / len(scope) * max(0, min(1, current / max(1, total)))),
                days=int(days), current_series=series_id,
                current_feature_row=int(current), total_feature_rows=int(total),
                source_rows=len(data[series_id]),
                message=f"Building causal historical features for {series_id}: {current:,}/{total:,}",
            )
        prepared[sid] = _prepare_series(
            sid, data[sid], [], min(int(days), config.profile(sid).training_window_days), progress_callback=feature_progress, event_time=event_time
        )

    receipt_policy = ("event-time simulation; assumes on-time availability, including imported observations"
                      if event_time else "history received by warm-up deadline; issue on strictly increasing receipts within six minutes")
    total_segments = sum(len(item["segments"]) for item in prepared.values())
    if total_segments == 0:
        status = "insufficient_history" if data else "source_unavailable"
        report = {
            "status": status, "model_version": MODEL_VERSION, "event_time": event_time,
            "completed_at_ms": int(time.time()*1000),
            "replay_protocol_version": REPLAY_PROTOCOL_VERSION, "training_window_days": int(days),
            "receipt_policy": receipt_policy,
            "series": {sid: dict(item, segments=0) for sid, item in prepared.items()},
        }
        _publish_report(root, report)
        _write_progress(progress_file, status=status, phase="completed", percent=100,
                        days=int(days), message="No replay targets available. See the input report for each signal.",
                        report=report)
        return report

    store = DualStateStore(replay_path(Path(root) / "data" / "ai_engine", event_time, for_write=True))
    replay_reset_for_window_change = False
    completed_segments = 0
    total_predictions = 0
    series_report: dict[str, Any] = {}

    for sid in scope:
        item = prepared[sid]
        if item.get("status") != "ready":
            series_report[sid] = dict(item, segments=0)
            continue
        window = min(int(days), config.profile(sid).training_window_days)
        replay_reset_for_window_change |= store.ensure_walkforward_window(
            window, REPLAY_PROTOCOL_VERSION, series_id=sid)
        segment_count = len(item["segments"])
        inserted_for_series = 0
        skipped_for_series = 0
        predicted_for_series = 0
        comparisons = []
        for segment_number, segment in enumerate(item["segments"], start=1):
            segment_start_ms = int(segment["segment_start_ms"])
            segment_end_ms = int(segment["segment_end_ms"])
            cached = store.replay_comparison(sid, segment["source_fingerprint"])
            if (cached and "morning_rise" in cached and cached.get("evaluation_after") == item["evaluation_after"]
                    and store.has_walkforward_segment(sid, segment_start_ms, segment["source_fingerprint"],
                                                      REPLAY_PROTOCOL_VERSION)
                    and store.walkforward_segment_point_count(sid, segment_start_ms, segment_end_ms,
                                                             REPLAY_PROTOCOL_VERSION) == len(segment["segment_indices"])):
                comparisons.append(cached)
                skipped_for_series += 1
                completed_segments += 1
                reused = len(segment["segment_indices"])
                total_predictions += reused
                predicted_for_series += reused
                _write_progress(
                    progress_file, status="running", phase="reusing_completed_segment",
                    percent=min(99, 10 + completed_segments / max(1, total_segments) * 88),
                    days=int(days), current_series=sid, current_segment=segment_number,
                    total_segments=total_segments, completed_segments=completed_segments,
                    predicted_points=total_predictions,
                    message=f"Reusing unchanged {sid} historical segment {segment_number}/{segment_count}",
                )
                continue

            train_start = int(segment["train_start_index"])
            train_end = int(segment["train_end_index"])
            segment_indices = segment["segment_indices"]
            train_X = item["X"][train_start:train_end]
            train_y = item["y"][train_start:train_end]
            train_ts = item["target_ts"][train_start:train_end]
            checkpoint_ms = int(segment["checkpoint_ms"])
            model_fraction = [0.0]

            def training_progress(model_key: str, state: str, current: int, total: int) -> None:
                model_index = 0 if model_key == "lightgbm" else 1
                local = model_index / 2.0
                if state == "progress" and total > 0:
                    local += 0.48 * max(0.0, min(1.0, current / total))
                elif state == "completed":
                    local += 0.5
                model_fraction[0] = min(0.99, local)
                pct = min(99, 10 + (completed_segments + model_fraction[0]) / max(1, total_segments) * 88)
                _write_progress(
                    progress_file, status="running", phase=f"training_{model_key}",
                    percent=pct, days=int(days), current_series=sid,
                    current_segment=segment_number, total_segments=total_segments,
                    completed_segments=completed_segments, current_model=model_key,
                    current_iteration=int(current), total_iterations=int(total),
                    checkpoint_timestamp_ms=checkpoint_ms,
                    training_rows=len(train_y), predicted_points=total_predictions,
                    message=f"Training {model_key} at historical checkpoint {checkpoint_ms}",
                )

            models = fit_walkforward_snapshot(
                sid, train_X, train_y, train_ts, checkpoint_ms,
                progress_callback=training_progress, context=item["context"],
            )
            rows_by_model: dict[str, list[dict[str, Any]]] = {}
            segment_target_ts = item["target_ts"][segment_indices]
            segment_actual = item["target_actual"][segment_indices]
            segment_X = item["X"][segment_indices]
            for model_index, model_key in enumerate(config.profile(sid).tree_models):
                _write_progress(
                    progress_file, status="running", phase=f"replaying_{model_key}",
                    percent=min(99, 10 + (completed_segments + 0.85 + model_index * 0.05) / max(1, total_segments) * 88),
                    days=int(days), current_series=sid, current_segment=segment_number,
                    total_segments=total_segments, completed_segments=completed_segments,
                    current_model=model_key, checkpoint_timestamp_ms=checkpoint_ms,
                    message=f"Replaying {model_key} one-step forecasts for {sid}",
                )
                def replay_progress(current: int, total: int, key: str = model_key) -> None:
                    local = model_index / 2.0 + 0.45 * current / max(1, total)
                    pct = min(99, 10 + (completed_segments + local) / max(1, total_segments) * 88)
                    _write_progress(
                        progress_file, status="running", phase=f"replaying_{key}",
                        percent=pct, days=int(days), current_series=sid,
                        current_segment=segment_number, total_segments=total_segments,
                        completed_segments=completed_segments, current_model=key,
                        current_iteration=int(current), total_iterations=int(total),
                        checkpoint_timestamp_ms=checkpoint_ms,
                        message=f"Scoring {key} historical predictions: {current:,}/{total:,}",
                    )
                rows_by_model[model_key] = _predict_segment(
                    sid, model_key, models[model_key], segment_X, segment_target_ts,
                    segment_actual, item["own_value_by_timestamp"],
                    item["impulse_by_timestamp"], checkpoint_ms,
                    progress_callback=replay_progress, context=item["context"],
                    origin_by_target=item.get("origin_by_target"),
                )
            comparison = _comparison(item, segment, rows_by_model)
            comparison["evaluation_after"] = item["evaluation_after"]
            comparisons.append(comparison)
            training_cutoff_ms = min(
                int(models[key]["training_cutoff_timestamp_ms"]) for key in config.profile(sid).tree_models
            )
            metadata = {
                "comparison": comparison,
                "retrain_timestamp_ms": checkpoint_ms,
                "training_cutoff_timestamp_ms": training_cutoff_ms,
                "source_fingerprint": segment["source_fingerprint"],
                "expected_slots": int(segment["expected_slots"]),
                "predicted_slots": max((len(rows) for rows in rows_by_model.values()), default=0),
                "model_version": MODEL_VERSION,
                "training_window_days": window,
            }
            inserted = store.replace_walkforward_segment(
                sid, segment_start_ms, segment_end_ms, rows_by_model, metadata,
                REPLAY_PROTOCOL_VERSION,
            )
            inserted_for_series += inserted
            predicted_for_series += metadata["predicted_slots"]
            total_predictions += metadata["predicted_slots"]
            completed_segments += 1
            _write_progress(
                progress_file, status="running", phase="segment_completed",
                percent=min(99, 10 + completed_segments / max(1, total_segments) * 88),
                days=int(days), current_series=sid, current_segment=segment_number,
                total_segments=total_segments, completed_segments=completed_segments,
                predicted_points=total_predictions, segment_predictions=metadata["predicted_slots"],
                checkpoint_timestamp_ms=checkpoint_ms, training_cutoff_timestamp_ms=training_cutoff_ms,
                message=f"Completed {sid} segment {segment_number}/{segment_count}",
            )

        summary = store.walkforward_summary(sid, MODEL_VERSION, REPLAY_PROTOCOL_VERSION)
        series_report[sid] = {
            "status": "completed", "source_rows": item["source_rows"], "rows": item["rows"],
            "feature_rows": item["feature_rows"], "segments": segment_count,
            "warm_until_ms": item["warm_until_ms"],
            "first_prediction_ms": int(item["target_ts"][item["segments"][0]["segment_indices"][0]]),
            "last_prediction_ms": int(item["target_ts"][-1]),
            "segments_reused": skipped_for_series, "segments_recomputed": segment_count - skipped_for_series,
            "rows_written": inserted_for_series, "predicted_points_in_this_run": predicted_for_series,
            "walkforward_summary": summary,
            "late_or_unknown_receipts": item["late_or_unknown_receipts"],
            "rejected_receipts": item["rejected_receipts"],
            "evaluation_after_ms": item["evaluation_after"],
            "paired_comparison": _paired_summary(comparisons),
            "issued_evaluation": _issued_summary(root, sid, item),
            "models": {
                key: store.walkforward_metrics(
                    sid, key, int(summary["first_timestamp_ms"] or 0),
                    int(summary["last_timestamp_ms"] or 0), MODEL_VERSION, REPLAY_PROTOCOL_VERSION,
                ) for key in config.profile(sid).tree_models
            },
        }

    report = {
        "engine": "Shad/Rubika V6 one-step walk-forward replay",
        "status": "completed" if all(item["status"]=="completed" for item in series_report.values()) else "partial",
        "model_version": MODEL_VERSION,
        "replay_protocol_version": REPLAY_PROTOCOL_VERSION,
        "source": "collector_v4_hot_cold_sqlite_read_only",
        "storage": f"data/ai_engine/{store.path.name}", "event_time": event_time,
        "training_window_days": int(days),
        "replay_reset_for_window_change": replay_reset_for_window_change,
        "retrain_interval_hours": RETRAIN_INTERVAL_MS / 3_600_000,
        "forecast_horizon": "strict one-step-ahead at every eligible two-minute target",
        "river_policy": "reset at retrain; update after settlement, defer undecided shocks and replay accepted samples in order",
        "receipt_policy": receipt_policy,
        "comparison_policy": "legacy and guard use the same frozen 44-feature batch fit; current candidates include online correction. Issued shadow scores use archived predictions only.",
        "calibration_policy": "V6 offline calibration pads, replaced by rolling settled non-impulse 7-day conformal pads at the configured sample threshold",
        "anti_leakage_policy": "train/calibration/holdout split is chronological; holdout is never used to fit; prediction features use only timestamps <= forecast origin; actual is revealed only after prediction",
        "series": series_report,
        "elapsed_seconds": round((time.time() * 1000 - started_ms) / 1000, 2),
        "completed_at_ms": int(time.time() * 1000),
    }
    _publish_report(root, report)
    _write_progress(
        progress_file, status=report["status"], phase="completed", percent=100,
        days=int(days), completed_segments=completed_segments, total_segments=total_segments,
        predicted_points=total_predictions,
        elapsed_seconds=report["elapsed_seconds"], message="Walk-forward historical replay completed",
        report=report,
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build strict causal walk-forward replay for Shad/Rubika AI V6"
    )
    parser.add_argument("--days", type=int, default=100)
    parser.add_argument("--root", default=str(ROOT))
    parser.add_argument("--progress-file", default="")
    parser.add_argument("--series", action="append")
    parser.add_argument("--event-time", action="store_true",
                        help="Simulate chronological observations irrespective of delivery time in a separate ledger")
    args = parser.parse_args()
    progress_file = Path(args.progress_file).resolve() if args.progress_file else None
    try:
        report = run_walkforward_replay(args.days, Path(args.root).resolve(), progress_file,
                                        event_time=args.event_time, series_ids=args.series)
        print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    except Exception as exc:
        _write_progress(
            progress_file, status="failed", phase="failed", percent=0,
            days=int(args.days), error=f"{type(exc).__name__}: {exc}",
            message="Walk-forward historical replay failed",
        )
        raise


if __name__ == "__main__":
    main()
