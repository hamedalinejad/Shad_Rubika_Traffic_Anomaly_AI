from __future__ import annotations

import os
from ai_engine.durable import replace as durable_replace
import tempfile
import time
from pathlib import Path
from typing import Any

import joblib

MAX_CORRECTION_LOG = 0.10
MAX_LEARN_RESIDUAL_LOG = 0.15
RIVER_SGD_LR = 0.003
RIVER_L2 = 0.02


def _new_model():
    try:
        from river import linear_model, optim, preprocessing
    except ImportError as exc:
        raise RuntimeError("River is required. Install ai_engine/requirements.txt") from exc
    return preprocessing.StandardScaler() | linear_model.LinearRegression(
        optimizer=optim.SGD(lr=RIVER_SGD_LR), l2=RIVER_L2
    )


def load_model_state(path: Path):
    """Load the durable River learner and its exactly-once update watermark.

    ``last_target_timestamp_ms`` is persisted in the same atomic file replacement
    as the learner itself.  The worker can therefore recover the narrow crash
    window between saving a learned model and acknowledging that sample in
    SQLite without applying the same observation twice.
    """
    if not path.is_file():
        return _new_model(), 0, 0
    # Never silently replace a learned River state after a failed Windows read.
    # Doing so would overwrite a durable learner with a fresh one on the next
    # update, making the dashboard's training history misleading.
    last_error: Exception | None = None
    for attempt in range(4):
        try:
            # Release the Windows file handle before unpickling/decompression.
            from io import BytesIO
            payload = joblib.load(BytesIO(path.read_bytes()))
            # Schema 1 used an incompatible feature vector: its safe and
            # intentional migration path is to begin a new learner.
            if isinstance(payload, dict) and payload.get("schema") == 1:
                return _new_model(), 0, 0
            if not (isinstance(payload, dict) and payload.get("schema") in {2, 3}
                    and payload.get("model") is not None):
                raise ValueError(f"Invalid River model state schema: {path}")
            return (
                payload["model"],
                int(payload.get("updates", 0)),
                int(payload.get("last_target_timestamp_ms", 0)),
            )
        except (PermissionError, OSError) as exc:
            last_error = exc
            if attempt < 3:
                time.sleep(0.10 * (attempt + 1))
        except Exception as exc:
            raise RuntimeError(f"River state could not be loaded safely: {path}") from exc
    raise RuntimeError(f"River state temporarily inaccessible: {path}") from last_error


def load_model(path: Path):
    """Backward-compatible two-value loader for inference-only callers."""
    model, updates, _last_target_timestamp_ms = load_model_state(path)
    return model, updates


def predict_correction(model: Any, features: dict[str, float]) -> float:
    prediction = model.predict_one(features)
    if prediction is None:
        return 0.0
    return max(-MAX_CORRECTION_LOG, min(MAX_CORRECTION_LOG, float(prediction)))


def learn_residual(model: Any, features: dict[str, float], residual_log: float) -> float:
    # Clipping makes online updates robust: a single network spike cannot rewrite the learner.
    target = max(-MAX_LEARN_RESIDUAL_LOG, min(MAX_LEARN_RESIDUAL_LOG, float(residual_log)))
    model.learn_one(features, target)
    return target


def save_model(path: Path, model: Any, updates: int,
               last_target_timestamp_ms: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        joblib.dump({
            "schema": 3,
            "model": model,
            "updates": int(updates),
            "last_target_timestamp_ms": int(last_target_timestamp_ms),
        }, tmp_name, compress=3)
        durable_replace(tmp_name, path)
    finally:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
