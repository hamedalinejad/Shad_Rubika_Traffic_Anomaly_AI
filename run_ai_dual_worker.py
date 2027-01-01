from __future__ import annotations
# Embedded Python may exclude the script directory and installed packages.
import sys, sysconfig
from pathlib import Path
for directory in (str(Path(__file__).resolve().parent), sysconfig.get_path("purelib")):
    if directory not in sys.path:
        sys.path.insert(0, directory)


import json
import os
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from collector_v4.baseline_source import ROOT
from ai_engine.dual_worker import main as run_worker


DUPLICATE_WORKER_EXIT_CODE = 17


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        try:
            command = (
                f"$p = Get-CimInstance Win32_Process -Filter 'ProcessId = {int(pid)}' "
                "-ErrorAction SilentlyContinue; if ($p) { $p.CommandLine }"
            )
            result = subprocess.run(
                ["powershell.exe", "-NoProfile", "-Command", command],
                capture_output=True, text=True, timeout=5, check=False,
            )
            command_line = (result.stdout or "").strip().casefold()
            if result.returncode == 0 and command_line:
                return "run_ai_dual_worker.py" in command_line
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
        try:
            result = subprocess.run(
                ["tasklist.exe", "/FI", f"PID eq {int(pid)}", "/FO", "CSV", "/NH"],
                capture_output=True, text=True, timeout=5, check=False,
            )
            rows = [line.casefold() for line in (result.stdout or "").splitlines()
                    if f'"{int(pid)}"' in line]
            return result.returncode == 0 and any("python.exe" in line for line in rows)
        except (OSError, subprocess.SubprocessError, ValueError):
            return False
    try:
        os.kill(pid, 0)
        return True
    except (OSError, ProcessLookupError):
        return False


def _pid_path() -> Path:
    path = ROOT / "data" / "ai_engine" / "dual_worker.pid.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _write_pid(path: Path, pid: int) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps({
        "pid": pid, "started_at_ms": int(time.time() * 1000),
        "script": str(Path(__file__).resolve()),
    }, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def main() -> int:
    pid_path = _pid_path()
    if pid_path.is_file():
        try:
            existing = json.loads(pid_path.read_text(encoding="utf-8"))
            existing_pid = int(existing.get("pid") or 0)
            existing_script = str(existing.get("script") or "").casefold()
            this_script = str(Path(__file__).resolve()).casefold()
            if existing_script and existing_script != this_script:
                existing_pid = 0
        except (OSError, ValueError, TypeError):
            existing_pid = 0
        if existing_pid != os.getpid() and _pid_alive(existing_pid):
            print(
                f"AI dual worker already running (PID {existing_pid}); "
                f"no new worker started; exit_code={DUPLICATE_WORKER_EXIT_CODE}.",
                flush=True,
            )
            return DUPLICATE_WORKER_EXIT_CODE
    _write_pid(pid_path, os.getpid())
    try:
        run_worker()
    finally:
        try:
            current = json.loads(pid_path.read_text(encoding="utf-8"))
            if int(current.get("pid") or 0) == os.getpid():
                pid_path.unlink(missing_ok=True)
        except (OSError, ValueError, TypeError):
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
