"""SQLite helpers that attach the exact database path to database exceptions.

This module deliberately does not repair, recreate, truncate, or replace a
SQLite database. Corruption must remain visible and be handled explicitly.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any


class PathAwareConnection(sqlite3.Connection):
    def __init__(self, *args: Any, database_path: str = "", **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._database_path = database_path

    def _raise_with_path(self, exc: sqlite3.DatabaseError) -> None:
        message = f"{exc} [SQLite database: {self._database_path}]"
        raise type(exc)(message) from exc

    def execute(self, *args: Any, **kwargs: Any):
        try:
            return super().execute(*args, **kwargs)
        except sqlite3.DatabaseError as exc:
            self._raise_with_path(exc)

    def executemany(self, *args: Any, **kwargs: Any):
        try:
            return super().executemany(*args, **kwargs)
        except sqlite3.DatabaseError as exc:
            self._raise_with_path(exc)

    def executescript(self, *args: Any, **kwargs: Any):
        try:
            return super().executescript(*args, **kwargs)
        except sqlite3.DatabaseError as exc:
            self._raise_with_path(exc)


class ClosingConnection(PathAwareConnection):
    """Connection used with ``with connect_sqlite(...) as conn`` that also closes.

    ``sqlite3.Connection.__exit__`` commits or rolls back but keeps the handle
    open. Long-running workers and the dashboard poll status repeatedly, so
    leaving closure to garbage collection keeps Windows file locks alive and
    churns WAL state. Explicit close on every context exit removes that leak.
    """

    def __exit__(self, exc_type, exc, traceback):
        try:
            return super().__exit__(exc_type, exc, traceback)
        finally:
            self.close()


def connect_sqlite(
    path: str | Path,
    *,
    timeout: float = 5.0,
    read_only: bool = False,
    uri: bool = False,
    close_on_exit: bool = False,
) -> sqlite3.Connection:
    """Open SQLite and include its resolved path in all execute-level DB errors."""
    resolved = Path(path).expanduser().resolve()
    if read_only:
        database: str = resolved.as_uri() + "?mode=ro"
        use_uri = True
    else:
        database = str(resolved)
        use_uri = bool(uri)
    connection_type = ClosingConnection if close_on_exit else PathAwareConnection

    def factory(database_arg: str, **kwargs: Any) -> PathAwareConnection:
        return connection_type(database_arg, database_path=str(resolved), **kwargs)

    try:
        return sqlite3.connect(
            database,
            timeout=float(timeout),
            uri=use_uri,
            factory=factory,
        )
    except sqlite3.DatabaseError as exc:
        message = f"{exc} [SQLite database: {resolved}]"
        raise type(exc)(message) from exc
