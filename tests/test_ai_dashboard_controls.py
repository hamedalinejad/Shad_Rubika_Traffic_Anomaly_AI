from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web-dashboard"
if str(WEB) not in sys.path:
    sys.path.insert(0, str(WEB))

from dashboard_api import ai_engine as api  # noqa: E402


class FakeHandler:
    def __init__(self, payload: dict):
        raw = json.dumps(payload).encode("utf-8")
        self.headers = {"Content-Length": str(len(raw))}
        self.rfile = io.BytesIO(raw)
        self.response = None

    def send_json(self, status_code: int, payload: dict):
        self.response = (status_code, payload)


class FakeProcess:
    pid = 987654


def test_dashboard_train_start_launches_separate_process(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "_OUTPUT", tmp_path)
    monkeypatch.setattr(api, "_TRAIN_PROGRESS", tmp_path / "dual_training_progress.json")
    monkeypatch.setattr(api, "_TRAIN_PROCESS", tmp_path / "dual_training_process.json")
    monkeypatch.setattr(api, "_worker_control", lambda: {"running": False})
    monkeypatch.setattr(api, "_training_control", lambda: {"running": False})
    captured = {}

    def fake_spawn(command, log_path, **kwargs):
        captured["command"] = command
        captured["log_path"] = log_path
        captured["kwargs"] = kwargs
        return FakeProcess()

    monkeypatch.setattr(api, "_spawn", fake_spawn)
    handler = FakeHandler({"days": 100})
    assert api.handle_ai_post(handler, "/api/ai/train/start", None)
    assert handler.response[0] == 202
    assert handler.response[1]["training"]["pid"] == FakeProcess.pid
    assert any("run_ai_training_job.py" in str(part) for part in captured["command"])
    assert "--progress-file" in captured["command"]
    assert captured["kwargs"].get("low_resource") is True
    progress = json.loads((tmp_path / "dual_training_progress.json").read_text(encoding="utf-8"))
    assert progress["status"] == "starting"


def test_dashboard_rejects_training_window_outside_supported_range():
    handler = FakeHandler({"days": 10})
    assert api.handle_ai_post(handler, "/api/ai/train/start", None)
    assert handler.response[0] == 400
    assert "30 and 365" in handler.response[1]["error"]


def test_dashboard_worker_start_requires_complete_model_set(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "_OUTPUT", tmp_path)
    monkeypatch.setattr(api, "_WORKER_PID", tmp_path / "dual_worker.pid.json")
    monkeypatch.setattr(api, "_worker_control", lambda: {"running": False})
    (tmp_path / "dual_training_report.json").write_text(
        json.dumps({"status": "ready_for_shadow", "model_version": api.MODEL_VERSION}), encoding="utf-8"
    )
    for sid in ("SHAD_RUBIKA_TRAFFIC", "SHAD_RUBIKA_SESSIONS"):
        for model in ("lightgbm", "catboost"):
            (tmp_path / f"{sid.lower()}_{model}_v4.joblib").write_bytes(b"model")
    monkeypatch.setattr(api, "_spawn", lambda command, log_path, **kwargs: FakeProcess())
    handler = FakeHandler({"days": 100, "interval": 120})
    assert api.handle_ai_post(handler, "/api/ai/worker/start", None)
    assert handler.response[0] == 202
    assert handler.response[1]["status"] == "starting"
    pid_meta = json.loads((tmp_path / "dual_worker.pid.json").read_text(encoding="utf-8"))
    assert pid_meta["pid"] == FakeProcess.pid


def test_dashboard_worker_start_refuses_missing_model_file(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "_OUTPUT", tmp_path)
    monkeypatch.setattr(api, "_WORKER_PID", tmp_path / "dual_worker.pid.json")
    monkeypatch.setattr(api, "_worker_control", lambda: {"running": False})
    (tmp_path / "dual_training_report.json").write_text(
        json.dumps({"status": "ready_for_shadow", "model_version": api.MODEL_VERSION}), encoding="utf-8"
    )
    handler = FakeHandler({"days": 100, "interval": 120})
    assert api.handle_ai_post(handler, "/api/ai/worker/start", None)
    assert handler.response[0] == 400
    assert "model is missing" in handler.response[1]["error"]


def test_worker_control_exposes_automatic_training_progress(monkeypatch, tmp_path):
    import time

    monkeypatch.setattr(api, "_OUTPUT", tmp_path)
    monkeypatch.setattr(api, "_WORKER_PID", tmp_path / "dual_worker.pid.json")
    monkeypatch.setattr(api, "_pid_alive", lambda _pid: False)
    (tmp_path / "dual_worker.pid.json").write_text(
        json.dumps({"pid": 0, "last_scan_ms": int(time.time() * 1000)}), encoding="utf-8"
    )
    (tmp_path / "dual_worker_training_progress.json").write_text(
        json.dumps({"status": "running", "percent": 47, "current_model": "catboost"}),
        encoding="utf-8",
    )

    result = api._worker_control()
    assert result["auto_training_progress"]["percent"] == 47
    assert result["auto_training_progress"]["current_model"] == "catboost"


def test_model_artifact_status_follows_report_generation_and_river_state(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "_OUTPUT", tmp_path)
    generation = "generation-test"
    generation_dir = tmp_path / "generations" / generation
    generation_dir.mkdir(parents=True)
    report_series = []
    for sid in ("SHAD_RUBIKA_TRAFFIC", "SHAD_RUBIKA_SESSIONS"):
        models = {}
        for model in ("lightgbm", "catboost"):
            filename = f"{sid.lower()}_{model}.joblib"
            (generation_dir / filename).write_bytes(b"artifact")
            models[model] = {"model_file": f"generations/{generation}/{filename}"}
        report_series.append({"series_id": sid, "models": models})
    river_file = tmp_path / "river_shad_rubika_traffic_lightgbm_v5.joblib"
    river_file.write_bytes(b"river-state")

    result = api._model_artifact_status({"model_generation_id": generation, "series": report_series})
    assert result["SHAD_RUBIKA_TRAFFIC"]["lightgbm"]["exists"] is True
    assert result["SHAD_RUBIKA_TRAFFIC"]["river"]["lightgbm"]["exists"] is True
    assert result["SHAD_RUBIKA_SESSIONS"]["river"]["catboost"]["exists"] is False


def test_worker_waits_during_retry_cooldown_when_no_batch_report_exists(tmp_path):
    import time
    from ai_engine.dual_worker import DualAIWorker

    output = tmp_path / "data" / "ai_engine"
    output.mkdir(parents=True)
    worker = DualAIWorker.__new__(DualAIWorker)
    worker.output = output
    worker.report_path = output / "dual_training_report.json"
    worker.days = 100
    worker._load = lambda: {}
    (output / "dual_worker_status.json").write_text(json.dumps({
        "auto_training": {
            "status": "failed",
            "error": "simulated missing dependency",
            "retry_after_ms": int(time.time() * 1000) + 60_000,
        }
    }), encoding="utf-8")

    result = worker.cycle()
    assert result["status"] == "waiting_for_batch_models"
    assert result["auto_training"]["status"] == "failed"
    assert result["auto_training"]["retry_after_ms"] > int(time.time() * 1000)



def _fake_win32(exit_code_value: int):
    class Callable:
        def __init__(self, fn):
            self.fn = fn
        def __call__(self, *args):
            return self.fn(*args)

    class FakeKernel32:
        def __init__(self):
            self.OpenProcess = Callable(lambda access, inherit, pid: 77)
            def get_exit(handle, pointer):
                pointer._obj.value = exit_code_value
                return 1
            self.GetExitCodeProcess = Callable(get_exit)
            self.CloseHandle = Callable(lambda handle: 1)
    return FakeKernel32()


def test_windows_pid_alive_queries_exit_code_without_os_kill(monkeypatch):
    monkeypatch.setattr(api.os, "name", "nt")
    monkeypatch.setattr(api.ctypes, "WinDLL", lambda *args, **kwargs: _fake_win32(259), raising=False)
    monkeypatch.setattr(api.os, "kill", lambda *args: (_ for _ in ()).throw(AssertionError("os.kill must not be used on Windows")))
    assert api._pid_alive(2468) is True


def test_windows_pid_alive_returns_false_for_exited_process(monkeypatch):
    monkeypatch.setattr(api.os, "name", "nt")
    monkeypatch.setattr(api.ctypes, "WinDLL", lambda *args, **kwargs: _fake_win32(0), raising=False)
    assert api._pid_alive(2468) is False


def test_worker_control_detects_stale_source_watch_heartbeat(monkeypatch, tmp_path):
    import time

    monkeypatch.setattr(api, "_OUTPUT", tmp_path)
    monkeypatch.setattr(api, "_WORKER_PID", tmp_path / "dual_worker.pid.json")
    monkeypatch.setattr(api, "_pid_alive", lambda _pid: True)
    now_ms = int(time.time() * 1000)
    (tmp_path / "dual_worker.pid.json").write_text(
        json.dumps({"pid": 12345, "started_at_ms": now_ms - 300_000}), encoding="utf-8"
    )
    (tmp_path / "dual_worker_status.json").write_text(
        json.dumps({
            "timestamp_ms": now_ms - 120_000,
            "heartbeat_timestamp_ms": now_ms - 120_000,
            "auto_training": {"status": "not_due"},
        }), encoding="utf-8"
    )

    result = api._worker_control()
    assert result["running"] is True
    assert result["watcher_stale"] is True
    assert result["status"] == "stalled"
    assert result["heartbeat_age_ms"] >= 120_000
