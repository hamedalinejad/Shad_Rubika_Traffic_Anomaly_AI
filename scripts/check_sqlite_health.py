from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sqlite_support import connect_sqlite  # noqa: E402

DB_SUFFIXES = {".sqlite", ".sqlite3", ".db"}


def sidecar_info(path: Path) -> str:
    parts = []
    for suffix in ("-wal", "-shm"):
        sidecar = Path(str(path) + suffix)
        if sidecar.exists():
            try:
                parts.append(f"{suffix}={sidecar.stat().st_size}B")
            except OSError:
                parts.append(f"{suffix}=unreadable")
    return " ".join(parts) if parts else "no-sidecars"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Read-only SQLite health check. Does not repair or modify databases."
    )
    parser.add_argument(
        "--full", action="store_true",
        help="Run PRAGMA integrity_check instead of the quicker PRAGMA quick_check.",
    )
    args = parser.parse_args()

    data_root = ROOT / "data"
    databases = sorted(
        path for path in data_root.rglob("*")
        if path.is_file() and path.suffix.lower() in DB_SUFFIXES
        and not path.name.endswith(("-wal", "-shm"))
    ) if data_root.exists() else []

    print("SQLite health check (READ ONLY; no repair or writes)")
    print(f"Project: {ROOT}")
    print(f"Mode: {'integrity_check' if args.full else 'quick_check'}")
    print("IMPORTANT: stop Collector, AI Worker and Dashboard before running this check.")
    if not databases:
        print("No SQLite databases found under data/.")
        return 2

    failures = 0
    pragma = "integrity_check" if args.full else "quick_check"
    for path in databases:
        try:
            size = path.stat().st_size
            with connect_sqlite(path, timeout=10, read_only=True) as conn:
                rows = conn.execute(f"PRAGMA {pragma}").fetchall()
            messages = [str(row[0]) for row in rows]
            ok = len(messages) == 1 and messages[0].casefold() == "ok"
            status = "OK" if ok else "CORRUPT/INCONSISTENT"
            if not ok:
                failures += 1
            print(f"[{status}] {path.relative_to(ROOT)} size={size}B {sidecar_info(path)}")
            for message in messages[:20]:
                if message.casefold() != "ok":
                    print(f"    {message}")
        except Exception as exc:
            failures += 1
            print(f"[ERROR] {path.relative_to(ROOT)} {sidecar_info(path)}")
            print(f"    {type(exc).__name__}: {exc}")

    print(f"Summary: {len(databases)} database(s), {failures} problem(s).")
    if failures:
        print("Do not delete or overwrite affected files. Preserve the database and its -wal/-shm sidecars for recovery.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
