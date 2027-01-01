from __future__ import annotations

import json
from pathlib import Path

import run_ai_dual_worker as launcher


def test_duplicate_worker_launch_is_not_reported_as_success(tmp_path, monkeypatch, capsys):
    pid_file = tmp_path / "dual_worker.pid.json"
    pid_file.write_text(json.dumps({
        "pid": 987654, "script": str(Path(launcher.__file__).resolve()),
    }), encoding="utf-8")
    monkeypatch.setattr(launcher, "_pid_path", lambda: pid_file)
    monkeypatch.setattr(launcher, "_pid_alive", lambda _pid: True)
    started = []
    monkeypatch.setattr(launcher, "run_worker", lambda: started.append(True))

    result = launcher.main()

    assert result == launcher.DUPLICATE_WORKER_EXIT_CODE == 17
    assert started == []
    assert "no new worker started" in capsys.readouterr().out


def test_stale_or_reused_pid_does_not_block_a_new_worker(tmp_path, monkeypatch):
    pid_file = tmp_path / "dual_worker.pid.json"
    pid_file.write_text(json.dumps({
        "pid": 987654, "script": str(Path(launcher.__file__).resolve()),
    }), encoding="utf-8")
    monkeypatch.setattr(launcher, "_pid_path", lambda: pid_file)
    monkeypatch.setattr(launcher, "_pid_alive", lambda _pid: False)
    started = []
    monkeypatch.setattr(launcher, "run_worker", lambda: started.append(True))

    result = launcher.main()

    assert result == 0
    assert started == [True]
    assert not pid_file.exists()
