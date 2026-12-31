from __future__ import annotations
# Embedded Python may exclude the script directory and installed packages.
import sys, sysconfig
from pathlib import Path
for directory in (str(Path(__file__).resolve().parent), sysconfig.get_path("purelib")):
    if directory not in sys.path:
        sys.path.insert(0, directory)


# This bootstrap intentionally uses only the Python standard library before it
# writes the first progress record. The dashboard can therefore distinguish
# process startup/import time from an actually queued job.
import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path


def write_progress(path: Path, **values) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"updated_at_ms": int(time.time() * 1000), **values}
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Dashboard-launched Shad/Rubika AI training job")
    parser.add_argument("--days", type=int, required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--progress-file", required=True)
    parser.add_argument("--series", action="append")
    args = parser.parse_args()
    progress = Path(args.progress_file).resolve()
    root = Path(args.root).resolve()
    started = time.time()
    write_progress(progress, status="running", phase="python_startup", percent=1,
                   days=args.days, message="Training process started; importing AI training modules")
    print("[AI Training] Python process started", flush=True)
    print(f"[AI Training] Python: {sys.executable}", flush=True)
    print(f"[AI Training] Project: {root}", flush=True)
    print(f"[AI Training] Window: {args.days} days", flush=True)
    try:
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from system_log import log_event
        try:
            log_event("training_job_started", source="ai_training_job", root=root,
                      message="AI training job started", days=args.days, pid=os.getpid(),
                      series_ids=list(args.series or []), python=sys.executable)
        except Exception:
            pass
        from ai_engine.dual_train import train_all
        write_progress(progress, status="running", phase="modules_loaded", percent=2,
                       days=args.days, message="AI modules loaded; validating Collector V4 history")
        report = train_all(args.days, root, progress, series_ids=args.series)
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
        print(f"[AI Training] Completed in {time.time() - started:.1f}s", flush=True)
        try:
            from system_log import log_event
            log_event("training_job_completed", source="ai_training_job", root=root,
                      message="AI training job completed", days=args.days,
                      elapsed_seconds=round(time.time() - started, 2),
                      generation_id=report.get("model_generation_id"),
                      graph_names=[item.get("graph_name") for item in report.get("series", [])
                                   if item.get("graph_name")])
        except Exception:
            pass
        return 0
    except BaseException as exc:
        detail = f"{type(exc).__name__}: {exc}"
        print("[AI Training] FAILED: " + detail, flush=True)
        traceback.print_exc()
        write_progress(progress, status="failed", phase="failed", percent=0,
                       days=args.days, error=detail, traceback=traceback.format_exc(),
                       message="Training failed; previous published models were retained")
        try:
            root_text = str(root)
            if root_text not in sys.path:
                sys.path.insert(0, root_text)
            from system_log import log_event
            log_event("training_job_failed", source="ai_training_job", level="error",
                      root=root, message=detail[:1000], days=args.days,
                      error_type=type(exc).__name__, series_ids=list(args.series or []))
        except Exception:
            pass
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
