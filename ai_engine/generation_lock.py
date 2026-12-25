"""Serialize batch publication and the worker's online writes across processes."""
from contextlib import contextmanager
import os
from pathlib import Path
import threading
import time

_local = threading.local()


@contextmanager
def generation_lock(output: Path, *, wait_seconds=0.):
    path = output.resolve() / "dual_generation.lock"
    # An automatic retrain is nested inside the same worker cycle.
    held = getattr(_local, "held", ())
    if path in held:
        yield
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + wait_seconds
    with path.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt
            stream.seek(0)
        else:
            import fcntl
        while True:
            try:
                if os.name == "nt":
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as exc:
                if time.monotonic() >= deadline:
                    raise RuntimeError("Another training or online update is active") from exc
                time.sleep(.1)
        _local.held = (*held, path)
        try:
            yield
        finally:
            _local.held = held
            # Closing the descriptor releases the OS lock, also on crashes.
