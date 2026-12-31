"""Per-graph SQLite storage with bounded metadata work and durable chunk recovery."""
from __future__ import annotations

import json
import logging
import math
import os
import tempfile
import threading
import time
from decimal import Decimal, InvalidOperation
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
from pathlib import Path

from sqlite_support import connect_sqlite
from graph_identity import graph_name_for
from system_log import log_event

_timing_lock = threading.Lock()
_timings = {}


def take_snapshot_timings():
    """Drain per-graph lock statistics for this process only, without disk I/O."""
    with _timing_lock:
        result = dict(_timings)
        _timings.clear()
    return result


class StorageError(OSError):
    pass


def write_json_atomic(path: Path, payload: dict) -> None:
    """Durably stage and atomically publish JSON without legacy storage imports."""
    serialized = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    preserve = False
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        delays = (0.05, 0.1, 0.2, 0.4, 0.8, 1.0, 1.0, 1.0)
        for attempt in range(len(delays) + 1):
            try:
                os.replace(temporary, path)
                temporary = None
                break
            except OSError as exc:
                if getattr(exc, "winerror", None) not in {5, 32, 33} or attempt >= len(delays):
                    preserve = True
                    raise StorageError(f"Could not publish {path}; staged file: {temporary}") from exc
                time.sleep(delays[attempt])
    finally:
        if temporary is not None and not preserve:
            try: temporary.unlink(missing_ok=True)
            except OSError: pass

ROOT = Path(__file__).resolve().parents[1]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _same_numeric_value(left, right) -> bool:
    try:
        return Decimal(str(left)) == Decimal(str(right))
    except (InvalidOperation, TypeError, ValueError):
        return str(left) == str(right)


class GraphStore:
    def __init__(self, graph: dict, root: Path | None = None, hot_days: int = 100, *, initialize: bool = True):
        self.graph = graph
        base = Path(root or ROOT / "data" / "graphs")
        store_id = graph["graph_id"]
        legacy = graph.get("legacy_store_id")
        # Reuse an existing raw archive only for its original item. Never
        # move an open SQLite/WAL pair or reuse old AI state under a new ID.
        if legacy and not (base / store_id / "metadata.json").exists():
            if Path(legacy).name != legacy or legacy in (".", ".."):
                raise ValueError("Invalid legacy store id")
            metadata = base / legacy / "metadata.json"
            if metadata.is_file():
                saved = json.loads(metadata.read_text(encoding="utf-8-sig"))
                if str(saved.get("itemid")) != str(graph["itemid"]):
                    raise ValueError(f"{legacy}: itemid mismatch")
                store_id = legacy
        self.root = base / store_id
        self.hot_path = self.root / "hot" / f"{store_id}_hot.sqlite"
        self.cold_path = self.root / "cold" / f"{store_id}_cold.sqlite"
        self.metadata_path = self.root / "metadata.json"
        self.hot_days = int(hot_days)
        self.root.mkdir(parents=True, exist_ok=True)
        if initialize:
            self.initialize()

    def initialize(self) -> None:
        # Serialize schema setup/migrations with every other Hot/Cold writer so
        # a reader can never pin one database mid-migration of the other.
        with self.data_snapshot_lock(wait_seconds=30):
            self._init(self.hot_path)
            self._init(self.cold_path)
        self._init_metadata()

    @contextmanager
    def _named_file_lock(self, filename: str, *, wait_seconds: float = 0.0):
        """Acquire an OS-released per-graph file lock."""
        lock_path = self.root / filename
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        locked = False
        deadline = time.monotonic() + max(0.0, float(wait_seconds))
        handle = None
        # Windows security scanners and short-lived exclusive file handles can
        # deny the initial open itself (before msvcrt.locking is reached). Retry
        # that transient access failure within the same bounded lock deadline.
        open_deadline = min(deadline, time.monotonic() + 8.0)
        while handle is None:
            try:
                handle = open(lock_path, "a+b", buffering=0)
            except OSError as exc:
                winerror = getattr(exc, "winerror", None)
                transient_access = isinstance(exc, PermissionError) or winerror in {5, 32, 33}
                remaining = open_deadline - time.monotonic()
                if not transient_access or remaining <= 0:
                    raise
                time.sleep(min(0.1, remaining))
        try:
            if os.name == "nt":
                import msvcrt
                # A Windows byte lock also prevents ordinary reads of that byte.
                # Locking beyond EOF is supported. Never read/write the lock file.
                while not locked:
                    handle.seek(0)
                    try:
                        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                        locked = True
                    except OSError as exc:
                        if time.monotonic() >= deadline:
                            raise RuntimeError(f"Graph store is busy: {lock_path.name} for {self.graph['graph_id']}") from exc
                        # Desynchronise competing readers without extending the lock deadline.
                        import random
                        time.sleep(min(random.uniform(.012, .038), max(0., deadline-time.monotonic())))
            else:
                import fcntl
                while not locked:
                    try:
                        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                        locked = True
                    except OSError as exc:
                        if time.monotonic() >= deadline:
                            raise RuntimeError(f"Graph store is busy: {lock_path.name} for {self.graph['graph_id']}") from exc
                        time.sleep(0.02)
            yield
        finally:
            if locked:
                try:
                    if os.name == "nt":
                        import msvcrt
                        handle.seek(0)
                        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                    else:
                        import fcntl
                        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass
            handle.close()

    @contextmanager
    def single_instance_lock(self, *, wait_seconds: float = 0.0):
        """Serialize collector/build operations for one graph."""
        with self._named_file_lock(".collector.lock", wait_seconds=wait_seconds):
            yield

    @contextmanager
    def data_snapshot_lock(self, *, wait_seconds: float = 30.0):
        """Serialize graph mutations with the brief Hot/Cold snapshot setup."""
        start = time.monotonic()
        acquired = None
        try:
            with self._named_file_lock(".snapshot.lock", wait_seconds=wait_seconds):
                acquired = time.monotonic()
                yield
        finally:
            end = time.monotonic()
            wait_ms = round(1000 * ((acquired or end) - start), 2)
            held_ms = round(1000 * (end - (acquired or end)), 2)
            with _timing_lock:
                stats = _timings.setdefault(self.graph["graph_id"], dict(
                    attempts=0, failed=0, slow=0, max_wait_ms=0, max_held_ms=0, total_wait_ms=0))
                stats["attempts"] += 1
                stats["failed"] += int(acquired is None)
                stats["slow"] += int(end - start >= 1)
                stats["max_wait_ms"] = max(wait_ms, stats["max_wait_ms"])
                stats["max_held_ms"] = max(held_ms, stats["max_held_ms"])
                stats["total_wait_ms"] = round(stats["total_wait_ms"] + wait_ms, 2)
                if end - start >= 1:
                    logging.getLogger(__name__).warning(
                        "Slow snapshot graph=%s pid=%s acquired=%s wait=%.3fs held=%.3fs",
                        self.graph["graph_id"], os.getpid(), acquired is not None,
                        (acquired or end) - start, end - (acquired or end))
                    try:
                        log_event(
                            "snapshot_lock_slow", graph_name=graph_name_for(self.graph),
                            graph_id=self.graph.get("graph_id"), series_id=self.graph.get("series_id"),
                            level="warning", source="collector_v4_storage",
                            message="Slow snapshot lock", wait_ms=wait_ms, held_ms=held_ms,
                            acquired=acquired is not None, pid=os.getpid(),
                        )
                    except Exception:
                        pass

    @staticmethod
    @contextmanager
    def _connect(path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = connect_sqlite(path, timeout=30)
        try:
            with conn:
                conn.execute("PRAGMA busy_timeout=30000")
                if conn.execute("PRAGMA journal_mode").fetchone()[0].lower() != "wal":
                    conn.execute("PRAGMA journal_mode=WAL")
                # WAL + NORMAL keeps transactions crash-safe with far fewer
                # disk flushes than FULL; every write here is reconstructible
                # telemetry, so this also shortens snapshot-lock hold time.
                conn.execute("PRAGMA synchronous=NORMAL")
                conn.execute("PRAGMA wal_autocheckpoint=2000")
                yield conn
        finally:
            conn.close()

    @contextmanager
    def ledger_write(self):
        # Ledger tables (runs, chunks, conflicts metadata) are not part of the
        # pinned Hot/Cold raw snapshot. SQLite WAL serializes concurrent writers
        # itself, so these writes must not block raw-data snapshot readers.
        with self._connect(self.hot_path) as db:
            db.execute("PRAGMA synchronous=NORMAL")
            with db:
                yield db

    def _init(self, path: Path) -> None:
        with self._connect(path) as conn:
            conn.execute(
                """CREATE TABLE IF NOT EXISTS raw_points(
                    timestamp_ms INTEGER PRIMARY KEY,
                    value REAL NOT NULL,
                    collected_at_utc TEXT NOT NULL,
                    source_lag_seconds REAL,
                    grid_status TEXT NOT NULL DEFAULT 'unknown',
                    query_hash TEXT NOT NULL DEFAULT ''
                )"""
            )
            columns = {row[1] for row in conn.execute("PRAGMA table_info(raw_points)")}
            if "value_raw" not in columns:
                conn.execute("ALTER TABLE raw_points ADD COLUMN value_raw TEXT")
                # Legacy REAL rows cannot be made source-exact retroactively.
                conn.execute("UPDATE raw_points SET value_raw=CAST(value AS TEXT) WHERE value_raw IS NULL")
            # timestamp_ms is INTEGER PRIMARY KEY (the rowid alias); a second
            # B-tree on the same column only adds write and storage overhead.
            conn.execute("DROP INDEX IF EXISTS idx_points_ts")
            conn.execute(
                """CREATE TABLE IF NOT EXISTS conflicts(
                    timestamp_ms INTEGER NOT NULL,
                    old_value REAL NOT NULL,
                    new_value REAL NOT NULL,
                    observed_at_utc TEXT NOT NULL,
                    PRIMARY KEY(timestamp_ms, observed_at_utc)
                )"""
            )
            # Replay fingerprints must follow raw telemetry changes only.
            # Operational collection_runs/chunks writes must not invalidate a
            # multi-week causal replay on every collection cycle.
            conn.execute(
                """CREATE TABLE IF NOT EXISTS raw_data_revision(
                    id INTEGER PRIMARY KEY CHECK(id=1),
                    revision INTEGER NOT NULL
                )"""
            )
            conn.execute(
                "INSERT OR IGNORE INTO raw_data_revision(id,revision) VALUES(1,0)"
            )
            for event in ("INSERT", "DELETE"):
                trigger_name = f"trg_raw_points_revision_{event.casefold()}"
                conn.execute(
                    f"""CREATE TRIGGER IF NOT EXISTS {trigger_name}
                        AFTER {event} ON raw_points
                        BEGIN
                          UPDATE raw_data_revision SET revision=revision+1 WHERE id=1;
                        END"""
                )
            old_update_trigger = "trg_raw_points_revision_update"
            if conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='trigger' AND name=?",
                (old_update_trigger,),
            ).fetchone():
                conn.execute(f"DROP TRIGGER {old_update_trigger}")
            conn.execute(
                """CREATE TRIGGER IF NOT EXISTS trg_raw_points_revision_update_v2
                   AFTER UPDATE OF timestamp_ms,value,value_raw,grid_status ON raw_points
                   BEGIN
                     UPDATE raw_data_revision SET revision=revision+1 WHERE id=1;
                   END"""
            )
            # Replay only depends on the set of conflicted timestamps, not on
            # every repeated conflict observation stored for the same timestamp.
            # Remove the earlier row-level conflict triggers once, then track
            # transitions into/out of that set instead.
            legacy_conflict_triggers = (
                "trg_conflicts_revision_insert",
                "trg_conflicts_revision_update",
                "trg_conflicts_revision_delete",
            )
            for trigger_name in legacy_conflict_triggers:
                if conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='trigger' AND name=?",
                    (trigger_name,),
                ).fetchone():
                    conn.execute(f"DROP TRIGGER {trigger_name}")
            conn.execute(
                """CREATE TRIGGER IF NOT EXISTS trg_conflicts_revision_insert_v2
                   AFTER INSERT ON conflicts
                   WHEN (SELECT COUNT(*) FROM conflicts WHERE timestamp_ms=NEW.timestamp_ms)=1
                   BEGIN
                     UPDATE raw_data_revision SET revision=revision+1 WHERE id=1;
                   END"""
            )
            conn.execute(
                """CREATE TRIGGER IF NOT EXISTS trg_conflicts_revision_delete_v2
                   AFTER DELETE ON conflicts
                   WHEN NOT EXISTS (SELECT 1 FROM conflicts WHERE timestamp_ms=OLD.timestamp_ms)
                   BEGIN
                     UPDATE raw_data_revision SET revision=revision+1 WHERE id=1;
                   END"""
            )
            conn.execute(
                """CREATE TRIGGER IF NOT EXISTS trg_conflicts_revision_update_v2
                   AFTER UPDATE OF timestamp_ms ON conflicts
                   WHEN OLD.timestamp_ms != NEW.timestamp_ms
                    AND (
                      NOT EXISTS (SELECT 1 FROM conflicts WHERE timestamp_ms=OLD.timestamp_ms)
                      OR (SELECT COUNT(*) FROM conflicts WHERE timestamp_ms=NEW.timestamp_ms)=1
                    )
                   BEGIN
                     UPDATE raw_data_revision SET revision=revision+1 WHERE id=1;
                   END"""
            )
            conflict_columns = {row[1] for row in conn.execute("PRAGMA table_info(conflicts)")}
            if "old_value_raw" not in conflict_columns:
                conn.execute("ALTER TABLE conflicts ADD COLUMN old_value_raw TEXT")
            if "new_value_raw" not in conflict_columns:
                conn.execute("ALTER TABLE conflicts ADD COLUMN new_value_raw TEXT")
            conn.execute(
                """CREATE TABLE IF NOT EXISTS collection_runs(
                    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    started_at_utc TEXT NOT NULL,
                    finished_at_utc TEXT,
                    mode TEXT NOT NULL,
                    requested_from_ms INTEGER,
                    requested_to_ms INTEGER,
                    points_received INTEGER DEFAULT 0,
                    points_inserted INTEGER DEFAULT 0,
                    status TEXT NOT NULL,
                    error TEXT
                )"""
            )
            # Persist failed historical ranges so a later successful tail fetch
            # cannot hide a hole left by an earlier failed chunk.
            conn.execute(
                """CREATE TABLE IF NOT EXISTS collection_chunks(
                    start_ms INTEGER NOT NULL,
                    end_ms INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    historical_backfill INTEGER NOT NULL DEFAULT 0,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    points_received INTEGER NOT NULL DEFAULT 0,
                    points_inserted INTEGER NOT NULL DEFAULT 0,
                    points_existing INTEGER NOT NULL DEFAULT 0,
                    conflicts INTEGER NOT NULL DEFAULT 0,
                    invalid_points INTEGER NOT NULL DEFAULT 0,
                    expected_points INTEGER NOT NULL DEFAULT 0,
                    missing_points INTEGER NOT NULL DEFAULT 0,
                    off_grid_points INTEGER NOT NULL DEFAULT 0,
                    missing_ranges_json TEXT NOT NULL DEFAULT '[]',
                    last_error TEXT,
                    updated_at_utc TEXT NOT NULL,
                    PRIMARY KEY(start_ms, end_ms)
                )"""
            )
            chunk_columns = {row[1] for row in conn.execute("PRAGMA table_info(collection_chunks)")}
            if "historical_backfill" not in chunk_columns:
                conn.execute(
                    "ALTER TABLE collection_chunks ADD COLUMN historical_backfill INTEGER NOT NULL DEFAULT 0"
                )
                # Before this column existed, non-success ledger entries
                # originated from the initial historical backfill.
                conn.execute(
                    "UPDATE collection_chunks SET historical_backfill=1 WHERE status!='success'"
                )
            for column, declaration in (
                ("expected_points", "INTEGER NOT NULL DEFAULT 0"),
                ("missing_points", "INTEGER NOT NULL DEFAULT 0"),
                ("off_grid_points", "INTEGER NOT NULL DEFAULT 0"),
                ("missing_ranges_json", "TEXT NOT NULL DEFAULT '[]'"),
            ):
                if column not in chunk_columns:
                    conn.execute(f"ALTER TABLE collection_chunks ADD COLUMN {column} {declaration}")

        # Per-database counters are maintained by SQLite triggers, so metadata
        # refresh does not COUNT or UNION the lifetime Cold history each cycle.
        with self._connect(path) as conn:
            conn.execute(
                """CREATE TABLE IF NOT EXISTS store_stats(
                    id INTEGER PRIMARY KEY CHECK(id=1),
                    total_points INTEGER NOT NULL,
                    eligible_points INTEGER NOT NULL,
                    first_timestamp_ms INTEGER,
                    last_timestamp_ms INTEGER
                )"""
            )
            if conn.execute("SELECT 1 FROM store_stats WHERE id=1").fetchone() is None:
                count, eligible, first, last = conn.execute(
                    "SELECT COUNT(*),SUM(CASE WHEN grid_status!='future_timestamp' THEN 1 ELSE 0 END),"
                    "MIN(CASE WHEN grid_status!='future_timestamp' THEN timestamp_ms END),"
                    "MAX(CASE WHEN grid_status!='future_timestamp' THEN timestamp_ms END) FROM raw_points"
                ).fetchone()
                conn.execute(
                    "INSERT INTO store_stats VALUES(1,?,?,?,?)",
                    (int(count or 0), int(eligible or 0), first, last),
                )
            conn.execute(
                """CREATE TRIGGER IF NOT EXISTS trg_raw_points_stats_insert
                   AFTER INSERT ON raw_points BEGIN
                     UPDATE store_stats SET
                       total_points=total_points+1,
                       eligible_points=eligible_points+CASE WHEN NEW.grid_status!='future_timestamp' THEN 1 ELSE 0 END,
                       first_timestamp_ms=CASE
                         WHEN NEW.grid_status='future_timestamp' THEN first_timestamp_ms
                         WHEN first_timestamp_ms IS NULL THEN NEW.timestamp_ms
                         ELSE MIN(first_timestamp_ms,NEW.timestamp_ms) END,
                       last_timestamp_ms=CASE
                         WHEN NEW.grid_status='future_timestamp' THEN last_timestamp_ms
                         WHEN last_timestamp_ms IS NULL THEN NEW.timestamp_ms
                         ELSE MAX(last_timestamp_ms,NEW.timestamp_ms) END
                     WHERE id=1;
                   END"""
            )
            conn.execute(
                """CREATE TRIGGER IF NOT EXISTS trg_raw_points_stats_delete
                   AFTER DELETE ON raw_points BEGIN
                     UPDATE store_stats SET
                       total_points=MAX(0,total_points-1),
                       eligible_points=MAX(0,eligible_points-CASE WHEN OLD.grid_status!='future_timestamp' THEN 1 ELSE 0 END)
                     WHERE id=1;
                   END"""
            )
            conn.execute(
                """CREATE TRIGGER IF NOT EXISTS trg_raw_points_stats_quality_update
                   AFTER UPDATE OF grid_status ON raw_points BEGIN
                     UPDATE store_stats SET
                       eligible_points=MAX(0,eligible_points
                         + CASE WHEN NEW.grid_status!='future_timestamp' THEN 1 ELSE 0 END
                         - CASE WHEN OLD.grid_status!='future_timestamp' THEN 1 ELSE 0 END),
                       first_timestamp_ms=(
                         SELECT MIN(timestamp_ms) FROM raw_points
                         WHERE grid_status!='future_timestamp'
                       ),
                       last_timestamp_ms=(
                         SELECT MAX(timestamp_ms) FROM raw_points
                         WHERE grid_status!='future_timestamp'
                       )
                     WHERE id=1;
                   END"""
            )

        # Dedicated lookup indexes keep recovery and ledger cleanup bounded.
        with self._connect(self.hot_path) as conn:
            conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_status_updated ON collection_chunks(status, updated_at_utc)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_runs_finished ON collection_runs(finished_at_utc)")

    def _init_metadata(self) -> None:
        if not self.metadata_path.exists():
            self._write_metadata({
                "schema_version": 1,
                "graph_name": graph_name_for(self.graph),
                "graph_id": self.graph["graph_id"],
                "display_name": self.graph.get("display_name") or graph_name_for(self.graph),
                "series_id": self.graph["series_id"],
                "query_file": self.graph["query_file"],
                "itemid": self.graph["itemid"],
                "initial_collection": {
                    "requested_days": None,
                    "requested_from_ms": None,
                    "requested_to_ms": None,
                    "actual_from_ms": None,
                    "actual_to_ms": None,
                    "status": "not_started",
                },
                "coverage": {
                    "first_timestamp_ms": None,
                    "last_timestamp_ms": None,
                    "total_points": 0,
                    "hot_points": 0,
                    "cold_points": 0,
                    "coverage_days": 0,
                    "coverage_ratio": 0.0,
                    "coverage_percent": 0.0,
                },
                "last_successful_collection_utc": None,
                "last_collection_status": "not_started",
            })

    def _write_metadata(self, data: dict) -> None:
        try:
            data["graph_name"] = graph_name_for(self.graph)
        except (ValueError, TypeError, KeyError):
            pass
        data["updated_at_utc"] = utc_now()
        write_json_atomic(self.metadata_path, data)

    def _extreme(self, func: str):
        values = []
        for path in (self.hot_path, self.cold_path):
            with self._connect(path) as conn:
                value = conn.execute(f"SELECT {func}(timestamp_ms) FROM raw_points WHERE grid_status!='future_timestamp'").fetchone()[0]
                if value is not None:
                    values.append(int(value))
        if not values:
            return None
        return max(values) if func == "MAX" else min(values)

    def latest_timestamp(self):
        return self._extreme("MAX")

    def first_timestamp(self):
        return self._extreme("MIN")

    def insert_points(
        self, points, query_hash: str, *, historical_backfill: bool = False,
        max_source_lag_seconds: float = 1800.0, future_tolerance_seconds: float = 120.0,
    ) -> dict:
        return self._insert_points_unlocked(
            points, query_hash, historical_backfill=historical_backfill,
            max_source_lag_seconds=max_source_lag_seconds,
            future_tolerance_seconds=future_tolerance_seconds, acquire_lock=True,
        )

    def _insert_points_unlocked(
        self, points, query_hash: str, *, historical_backfill: bool = False,
        max_source_lag_seconds: float = 1800.0, future_tolerance_seconds: float = 120.0,
        acquire_lock: bool = False,
    ) -> dict:
        """Insert a batch with bounded SQL round-trips and explicit duplicate accounting.

        The original source timestamps are preserved exactly. Repeated observations
        with the same timestamp/value are counted as already present; differing
        values are recorded as conflicts and remain excluded from baseline building.
        """
        grouped: dict[int, list[tuple[float, str]]] = {}
        received = 0
        invalid = 0
        for item in points:
            received += 1
            try:
                raw_ts, raw_value = item
                timestamp_ms = int(raw_ts)
                raw_text = format(Decimal(str(raw_value).strip()), "f")
                value = float(raw_text)
            except (InvalidOperation, TypeError, ValueError, OverflowError):
                invalid += 1
                continue
            if timestamp_ms <= 0 or not math.isfinite(value) or value < 0:
                invalid += 1
                continue
            grouped.setdefault(timestamp_ms, []).append((value, raw_text))

        if not grouped:
            return {
                "received": received,
                "inserted": 0,
                "already_present": 0,
                "duplicates_in_batch": 0,
                "conflicts": 0,
                "invalid": invalid,
            }

        timestamps = list(grouped)
        existing: dict[int, tuple[float, str, str]] = {}
        stored_conflicts: set[int] = set()
        to_insert = []
        conflict_rows = []
        already_present = 0
        duplicates_in_batch = 0
        conflict_count = 0

        # Open and close WAL handles outside the cross-store critical section.
        # Repair callers already hold the same lock for their read/modify/write.
        lock = self.data_snapshot_lock(wait_seconds=30) if acquire_lock else nullcontext()
        with self._connect(self.hot_path) as hot, self._connect(self.cold_path) as cold, lock:
            now = utc_now()
            received_ms = datetime.now(timezone.utc).timestamp() * 1000
            hot.execute("BEGIN IMMEDIATE")

            # SQLite builds commonly retain the conservative 999 bind-variable
            # limit. Query in batches rather than issuing two SELECTs per point.
            for offset in range(0, len(timestamps), 400):
                batch = timestamps[offset:offset + 400]
                placeholders = ",".join("?" for _ in batch)
                params = tuple(batch)
                for row in hot.execute(
                    f"SELECT timestamp_ms,value,value_raw,grid_status FROM raw_points WHERE timestamp_ms IN ({placeholders})",
                    params,
                ):
                    existing[int(row[0])] = (
                        float(row[1]), str(row[2] if row[2] is not None else row[1]), str(row[3] or "unknown")
                    )
                for row in cold.execute(
                    f"SELECT timestamp_ms,value,value_raw,grid_status FROM raw_points WHERE timestamp_ms IN ({placeholders})",
                    params,
                ):
                    ts = int(row[0])
                    candidate = (float(row[1]), str(row[2] if row[2] is not None else row[1]), str(row[3] or "unknown"))
                    if ts in existing and not _same_numeric_value(existing[ts][1], candidate[1]):
                        stored_conflicts.add(ts)
                    else:
                        existing.setdefault(ts, candidate)

            for timestamp_ms, values in grouped.items():
                original = existing.get(timestamp_ms)
                distinct_values = {Decimal(raw).normalize() for _number, raw in values}
                # Count repeated observations in this response regardless of
                # whether the timestamp was already present in either store.
                duplicates_in_batch += max(0, len(values) - 1)
                if original is not None:
                    original_number, original_raw, original_quality = original
                    matching = sum(1 for _number, raw in values if _same_numeric_value(raw, original_raw))
                    already_present += matching
                    mismatch_values = [(number, raw) for number, raw in values if not _same_numeric_value(raw, original_raw)]
                    if mismatch_values or timestamp_ms in stored_conflicts:
                        conflict_count += 1
                        new_number, new_raw = mismatch_values[0] if mismatch_values else values[0]
                        conflict_rows.append((timestamp_ms, original_number, new_number, now, original_raw, new_raw))
                    # Reclassify old stale/future labels when the source point is
                    # observed again. A future timestamp may become valid after
                    # clock skew is corrected; a stale point may become accepted
                    # or historical_backfill depending on its current source lag.
                    source_lag = (received_ms - timestamp_ms) / 1000.0
                    if matching and not mismatch_values and timestamp_ms not in stored_conflicts and original_quality in {"stale", "future_timestamp"}:
                        repaired_quality = (
                            "future_timestamp"
                            if source_lag < -max(0.0, float(future_tolerance_seconds))
                            else "historical_backfill"
                            if historical_backfill
                            else "stale"
                            if source_lag > max(0.0, float(max_source_lag_seconds))
                            else "accepted"
                        )
                        if repaired_quality != original_quality:
                            for database in (hot, cold):
                                database.execute(
                                    "UPDATE raw_points SET grid_status=?,collected_at_utc=?,source_lag_seconds=? "
                                    "WHERE timestamp_ms=? AND grid_status=?",
                                    (repaired_quality, now, source_lag, timestamp_ms, original_quality),
                                )
                    continue

                # Late arrivals are kept as usable historical observations.
                # Source lag remains separate and still drives freshness diagnostics.
                first_value, first_raw = values[0]
                source_lag = (received_ms - timestamp_ms) / 1000.0
                quality = (
                    "future_timestamp" if source_lag < -max(0.0, float(future_tolerance_seconds)) else
                    "historical_backfill" if historical_backfill else
                    "stale" if source_lag > max(0.0, float(max_source_lag_seconds)) else
                    "accepted"
                )
                to_insert.append((
                    timestamp_ms,
                    first_value,
                    first_raw,
                    now,
                    source_lag,
                    quality,
                    query_hash,
                ))
                if len(distinct_values) > 1:
                    conflict_count += 1
                    other_value, other_raw = next(value for value in values if not _same_numeric_value(value[1], first_raw))
                    conflict_rows.append((timestamp_ms, first_value, other_value, now, first_raw, other_raw))

            if to_insert:
                hot.executemany(
                    "INSERT OR IGNORE INTO raw_points(timestamp_ms,value,value_raw,collected_at_utc,source_lag_seconds,grid_status,query_hash) VALUES(?,?,?,?,?,?,?)",
                    to_insert,
                )
            if conflict_rows:
                hot.executemany(
                    "INSERT OR IGNORE INTO conflicts(timestamp_ms,old_value,new_value,observed_at_utc,old_value_raw,new_value_raw) VALUES(?,?,?,?,?,?)",
                    conflict_rows,
                )
            hot.commit()
            # Quality repairs may also have updated an existing Cold point.
            cold.commit()

        return {
            "received": received,
            "inserted": len(to_insert),
            "already_present": already_present,
            "duplicates_in_batch": duplicates_in_batch,
            "conflicts": conflict_count,
            "invalid": invalid,
        }

    def record_chunk(
        self,
        start_ms: int,
        end_ms: int,
        status: str,
        *,
        historical_backfill: bool = False,
        attempts: int = 1,
        stats: dict | None = None,
        error: str | None = None,
    ) -> None:
        stats = stats or {}
        with self.ledger_write() as conn:
            conn.execute(
                """INSERT INTO collection_chunks(
                    start_ms,end_ms,status,historical_backfill,attempts,points_received,points_inserted,
                    points_existing,conflicts,invalid_points,expected_points,missing_points,
                    off_grid_points,missing_ranges_json,last_error,updated_at_utc
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(start_ms,end_ms) DO UPDATE SET
                    status=excluded.status,
                    historical_backfill=MAX(collection_chunks.historical_backfill,excluded.historical_backfill),
                    attempts=collection_chunks.attempts+excluded.attempts,
                    points_received=excluded.points_received,
                    points_inserted=excluded.points_inserted,
                    points_existing=excluded.points_existing,
                    conflicts=CASE WHEN excluded.status='in_progress' THEN collection_chunks.conflicts ELSE excluded.conflicts END,
                    invalid_points=CASE WHEN excluded.status='in_progress' THEN collection_chunks.invalid_points ELSE excluded.invalid_points END,
                    expected_points=CASE WHEN excluded.status='in_progress' THEN collection_chunks.expected_points ELSE excluded.expected_points END,
                    missing_points=CASE WHEN excluded.status='in_progress' THEN collection_chunks.missing_points ELSE excluded.missing_points END,
                    off_grid_points=CASE WHEN excluded.status='in_progress' THEN collection_chunks.off_grid_points ELSE excluded.off_grid_points END,
                    missing_ranges_json=CASE WHEN excluded.status='in_progress' THEN collection_chunks.missing_ranges_json ELSE excluded.missing_ranges_json END,
                    last_error=excluded.last_error,
                    updated_at_utc=excluded.updated_at_utc""",
                (
                    int(start_ms), int(end_ms), str(status), int(bool(historical_backfill)), max(0, int(attempts)),
                    int(stats.get("received", 0)), int(stats.get("inserted", 0)),
                    int(stats.get("already_present", 0)), int(stats.get("conflicts", 0)),
                    int(stats.get("invalid", 0)), int(stats.get("expected_points", 0)),
                    int(stats.get("missing_points", 0)), int(stats.get("off_grid_points", 0)),
                    json.dumps(stats.get("missing_ranges", []), separators=(",", ":")),
                    str(error)[:1000] if error else None, utc_now(),
                ),
            )

    def track_incremental_slots(self, missing, present):
        """A rolling overlap is an audit, not a new retry identity."""
        stamp = utc_now()
        with self.ledger_write() as conn:
            conn.executemany("""INSERT OR IGNORE INTO collection_chunks
                    (start_ms,end_ms,status,historical_backfill,attempts,expected_points,
                     missing_points,last_error,updated_at_utc)
                    VALUES(?,?,'partial',1,1,1,1,'Coverage incomplete: incremental slot',?)""",
                [(slot-59999,slot+60001,stamp) for slot in missing])
            conn.executemany("""UPDATE collection_chunks SET status='success',missing_points=0,
                missing_ranges_json='[]',last_error=NULL,updated_at_utc=?
                WHERE start_ms=? AND end_ms=? AND status IN ('partial','exhausted')""",
                [(stamp,slot-59999,slot+60001) for slot in present])

    def has_chunk_history(self) -> bool:
        with self._connect(self.hot_path) as conn:
            return conn.execute(
                "SELECT 1 FROM collection_chunks LIMIT 1"
            ).fetchone() is not None

    def pending_chunk_records(self, limit: int = 2, *, count_only=False):
        """Return retryable work, backing off stable historical-coverage gaps.

        A partial chunk caused only by a small number of missing source slots
        was previously fetched again every two-minute collector cycle. When
        Grafana keeps returning the same already-stored rows, that loop repeats
        redundant records without repairing the gap. Keep transport failures
        capped at 12 attempts; defer coverage-only retries for 15 minutes,
        1 hour, then every 6 hours so a temporary upstream gap cannot become
        permanently unrecoverable after the initial retry budget.
        """
        limit = max(1, min(100, int(limit)))
        with self._connect(self.hot_path) as conn:
            source = """ FROM collection_chunks
                   WHERE status IN ('failed','in_progress','partial')
                     AND (
                         (
                             COALESCE(last_error,'') NOT LIKE 'Coverage incomplete:%'
                             AND attempts < 12
                         )
                         OR (
                             (status='partial' OR attempts<12)
                             AND COALESCE(last_error,'') LIKE 'Coverage incomplete:%'
                             AND (
                                 (
                                     attempts <= 1
                                     AND julianday(updated_at_utc) <= julianday('now','-15 minutes')
                                 )
                                 OR (
                                     attempts BETWEEN 2 AND 3
                                     AND julianday(updated_at_utc) <= julianday('now','-1 hour')
                                 )
                                 OR (
                                     attempts >= 4
                                     AND julianday(updated_at_utc) <= julianday('now','-6 hours')
                                 )
                             )
                         )
                     )
                   """
            if count_only:
                return int(conn.execute("SELECT COUNT(*)"+source).fetchone()[0])
            rows = conn.execute("SELECT start_ms,end_ms,historical_backfill"+source+
                                " ORDER BY updated_at_utc ASC, start_ms ASC LIMIT ?", (limit,)).fetchall()
        return [(int(start), int(end), bool(historical)) for start, end, historical in rows]

    def pending_chunks(self, limit: int = 2) -> list[tuple[int, int]]:
        return [(start, end) for start, end, _historical in self.pending_chunk_records(limit)]

    def ensure_initial_backfill_chunks(self, ranges) -> int:
        """Fill missing ledger rows for a persisted initial-backfill range."""
        values = [
            (
                int(start), int(end), utc_now(),
                "Recovered interrupted initial backfill from metadata bounds",
            )
            for start, end in ranges if int(end) > int(start)
        ]
        if not values:
            return 0
        with self.ledger_write() as conn:
            before = conn.total_changes
            conn.executemany(
                """INSERT OR IGNORE INTO collection_chunks(
                    start_ms,end_ms,status,historical_backfill,attempts,last_error,updated_at_utc
                ) VALUES(?,?,'failed',1,0,?,?)""",
                [(start, end, error, updated) for start, end, updated, error in values],
            )
            return int(conn.total_changes - before)

    def mark_initial_collection_started(
        self, start_ms: int, end_ms: int, *, chunk_days: int = 5
    ) -> None:
        """Persist the initial-backfill attempt and its chunking contract before network work."""
        meta = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        initial = dict(meta.get("initial_collection") or {})
        if str(initial.get("status") or "").casefold() in {"success", "success_with_quality_warnings"}:
            return
        initial.update({
            "requested_days": self.hot_days,
            "requested_from_ms": int(start_ms),
            "requested_to_ms": int(end_ms),
            "chunk_days": max(1, int(chunk_days)),
            "status": "initial_backfill",
            "ledger_seeded": False,
            "started_at_utc": utc_now(),
        })
        meta["initial_collection"] = initial
        self._write_metadata(meta)

    def record_run(
        self, mode, start, end, received, inserted, status,
        error=None, started=None, quality=None,
    ):
        started = started or utc_now()
        with self.ledger_write() as conn:
            conn.execute(
                """INSERT INTO collection_runs(
                    started_at_utc,finished_at_utc,mode,requested_from_ms,requested_to_ms,
                    points_received,points_inserted,status,error
                ) VALUES(?,?,?,?,?,?,?,?,?)""",
                (started, utc_now(), mode, start, end, received, inserted, status, error),
            )
        meta = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        initial = meta.get("initial_collection") or {}
        if mode == "initial":
            initial = {
                "requested_days": self.hot_days,
                "requested_from_ms": start,
                "requested_to_ms": end,
                "chunk_days": initial.get("chunk_days"),
                "actual_from_ms": self.first_timestamp(),
                "actual_to_ms": self.latest_timestamp(),
                "status": status,
                "quality": quality or {},
            }
        elif initial.get("status") in {"partial_history", "initial_backfill", "partial", "error"} and status in {"success", "success_with_quality_warnings"}:
            # A successful incremental tail does not prove the original
            # historical import is complete. Promote only when the durable
            # chunk ledger contains no failed, conflicted or invalid work.
            with self._connect(self.hot_path) as conn:
                unresolved = conn.execute(
                    """SELECT COUNT(*) FROM collection_chunks
                       WHERE status NOT IN ('success','exhausted','delegated')"""
                ).fetchone()[0]
                chunk_count = conn.execute("SELECT COUNT(*) FROM collection_chunks").fetchone()[0]
                warning_counts = conn.execute(
                    "SELECT COALESCE(SUM(conflicts),0),COALESCE(SUM(invalid_points),0) "
                    "FROM collection_chunks"
                ).fetchone()
            audit = (quality or {}).get("repair") or {}
            if (chunk_count or audit.get("expected")) and not unresolved and not audit.get("remaining"):
                has_quality_warnings = bool(
                    warning_counts and (int(warning_counts[0] or 0) > 0 or int(warning_counts[1] or 0) > 0)
                )
                initial["status"] = (
                    "success_with_quality_warnings" if has_quality_warnings else "success"
                )
                initial["actual_from_ms"] = self.first_timestamp()
                initial["actual_to_ms"] = self.latest_timestamp()
                initial["recovered_at_utc"] = utc_now()
                initial["recovery_quality"] = quality or {}
        if initial:
            # Once a recovery pass has reconciled the initial ledger and persisted
            # the slot inventory, pruning completed chunks must not recreate them.
            if mode == "recovery" and (quality or {}).get("repair") and initial.get("chunk_days"):
                initial["ledger_seeded"] = True
            meta["initial_collection"] = initial
        meta["last_collection_status"] = status
        meta["last_collection_attempt_utc"] = utc_now()
        if quality is not None:
            meta["last_collection_quality"] = quality
        # A partial run may have inserted useful points, but it is not a
        # successful completion of the requested collection/recovery work.
        if status in ("success", "success_with_quality_warnings"):
            meta["last_successful_collection_utc"] = utc_now()
        # Metadata coverage is refreshed once by the collector after the batch,
        # not once here and again after each maintenance operation.
        self._write_metadata(meta)

    def refresh_metadata(self):
        """Refresh coverage with SQL-side ordering; do not materialize all timestamps in Python."""
        with self._connect(self.hot_path) as conn:
            conn.execute("ATTACH DATABASE ? AS cold_db", (str(self.cold_path),))
            hot_stats = conn.execute(
                "SELECT total_points,eligible_points,first_timestamp_ms,last_timestamp_ms FROM store_stats WHERE id=1"
            ).fetchone()
            cold_stats = conn.execute(
                "SELECT total_points,eligible_points,first_timestamp_ms,last_timestamp_ms FROM cold_db.store_stats WHERE id=1"
            ).fetchone()
            hot_points = int(hot_stats[0]) if hot_stats else 0
            cold_points = int(cold_stats[0]) if cold_stats else 0
            total = (int(hot_stats[1]) if hot_stats else 0) + (int(cold_stats[1]) if cold_stats else 0)
            first_values = [int(x) for x in (hot_stats[2] if hot_stats else None, cold_stats[2] if cold_stats else None) if x is not None]
            last_values = [int(x) for x in (hot_stats[3] if hot_stats else None, cold_stats[3] if cold_stats else None) if x is not None]
            first = min(first_values) if first_values else None
            last = max(last_values) if last_values else None

            # Read at most 10,001 indexed timestamps from each store, then merge
            # the bounded tails in Python. Never UNION/sort lifetime Cold data.
            hot_recent = [int(row[0]) for row in conn.execute(
                "SELECT timestamp_ms FROM raw_points WHERE grid_status!='future_timestamp' ORDER BY timestamp_ms DESC LIMIT 10001"
            ).fetchall()]
            cold_recent = [int(row[0]) for row in conn.execute(
                "SELECT timestamp_ms FROM cold_db.raw_points WHERE grid_status!='future_timestamp' ORDER BY timestamp_ms DESC LIMIT 10001"
            ).fetchall()]
            recent = sorted(set(hot_recent + cold_recent))[-10001:]
            deltas = [right - left for left, right in zip(recent, recent[1:]) if right > left]
            cadence_ms = float(sorted(deltas)[len(deltas) // 2]) if deltas else None

        expected = (
            int(round((last - first) / cadence_ms)) + 1
            if first is not None and last is not None and cadence_ms and cadence_ms > 0
            else total
        )
        coverage_ratio = min(1.0, total / expected) if expected > 0 else 0.0
        meta = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        meta.update({key: self.graph[key] for key in ("graph_id", "series_id", "display_name", "query_file") if key in self.graph})
        meta["graph_name"] = graph_name_for(self.graph)
        meta["coverage"] = {
            "first_timestamp_ms": first,
            "last_timestamp_ms": last,
            "total_points": total,
            "hot_points": hot_points,
            "cold_points": cold_points,
            "coverage_days": round((last - first) / 86400000, 3) if first is not None and last is not None else 0,
            "inferred_cadence_seconds": cadence_ms / 1000.0 if cadence_ms else None,
            "expected_points_estimate": expected,
            "coverage_ratio": round(coverage_ratio, 6),
            "coverage_percent": round(coverage_ratio * 100, 2),
            "storage_coverage_ratio": round(coverage_ratio, 6),
            "storage_coverage_percent": round(coverage_ratio * 100, 2),
            "coverage_type": "storage_presence_estimate_not_model_readiness",
            "coverage_basis": (
                "unique non-future stored timestamps / expected timestamps from SQL median observed interval; "
                "estimate only, no fixed phase; includes stale and conflicted storage and is not model-usable coverage"
            ),
        }
        self._write_metadata(meta)
        return meta["coverage"]

    def prune_ledgers(self, retention_days: int = 30) -> dict:
        """Bound operational ledger growth while preserving unresolved recovery work."""
        cutoff = datetime.now(timezone.utc).timestamp() - max(7, int(retention_days)) * 86400
        cutoff_utc = datetime.fromtimestamp(cutoff, timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
        with self.ledger_write() as conn:
            conn.execute("""UPDATE collection_chunks SET status='exhausted'
                         WHERE status='partial' AND attempts>=12
                         AND last_error LIKE 'Coverage incomplete:%'""")
            exhausted = conn.execute("SELECT COUNT(*) FROM collection_chunks WHERE status='exhausted'").fetchone()[0]
            expired = conn.execute("DELETE FROM collection_chunks WHERE status='exhausted' AND updated_at_utc<?",
                                   (cutoff_utc,)).rowcount
            runs = conn.execute("DELETE FROM collection_runs WHERE finished_at_utc < ?", (cutoff_utc,)).rowcount
            # A successful chunk is resolved even when its audit counters contain
            # quality warnings. Keep it for the configured retention, then prune
            # it; unresolved/blocked recovery work is never removed.
            chunks = conn.execute(
                """DELETE FROM collection_chunks
                   WHERE status IN ('success','delegated') AND updated_at_utc < ?""",
                (cutoff_utc,),
            ).rowcount
            # Preserve one conflict marker per timestamp forever (the marker is
            # needed to exclude an ambiguous raw value), but compact repeated
            # observations after retention so a persistent conflict cannot grow
            # this table without bound.
            compacted_conflicts = conn.execute(
                """DELETE FROM conflicts
                   WHERE observed_at_utc < ?
                     AND rowid NOT IN (
                       SELECT MAX(rowid) FROM conflicts GROUP BY timestamp_ms
                     )""",
                (cutoff_utc,),
            ).rowcount
        return {
            "runs_deleted": max(0, int(runs)), "exhausted_gaps": exhausted, "expired_gap_records": expired,
            "successful_chunks_deleted": max(0, int(chunks)),
            "conflict_observations_compacted": max(0, int(compacted_conflicts)),
        }

    def retry_exhausted_chunks(self) -> int:
        """Explicitly re-queue blocked chunks and failures at the automatic retry ceiling."""
        with self.ledger_write() as conn:
            return max(0, int(conn.execute(
                """UPDATE collection_chunks
                   SET status='failed', attempts=0,
                       last_error=substr(COALESCE(last_error,'') || ' | manually re-queued',1,1000),
                       updated_at_utc=?
                   WHERE status IN ('blocked','exhausted') OR
                         (status IN ('failed','in_progress','partial') AND attempts>=12)""",
                (utc_now(),),
            ).rowcount or 0))

    def move_expired(self, now_ms=None, *, refresh: bool = True, batch_size: int = 400):
        """Release the cross-store lock after each verified migration batch."""
        now_ms = now_ms or int(datetime.now(timezone.utc).timestamp() * 1000)
        cutoff = now_ms - self.hot_days * 86400000
        batch_size = max(50, min(2000, int(batch_size)))
        moved_total = 0

        # Open the Hot handle before taking the mutation lock so connection and
        # WAL setup never extend the critical section. Cold is opened lazily only
        # when there is actually a batch to migrate.
        with self._connect(self.hot_path) as hot:
            while True:
                with self.data_snapshot_lock(wait_seconds=30):
                    rows = hot.execute(
                        "SELECT * FROM raw_points WHERE timestamp_ms<? ORDER BY timestamp_ms LIMIT ?",
                        (cutoff, batch_size),
                    ).fetchall()
                    if not rows:
                        break
                    timestamps = [int(row[0]) for row in rows]
                    with self._connect(self.cold_path) as cold:
                        cold.execute("BEGIN IMMEDIATE")
                        cold.executemany(
                            "INSERT OR IGNORE INTO raw_points("
                            "timestamp_ms,value,collected_at_utc,source_lag_seconds,grid_status,query_hash,value_raw"
                            ") VALUES(?,?,?,?,?,?,?)",
                            rows,
                        )
                        verified = {}
                        for offset in range(0, len(timestamps), 400):
                            part = timestamps[offset:offset + 400]
                            placeholders = ",".join("?" for _ in part)
                            query = (
                                "SELECT timestamp_ms,value,value_raw,collected_at_utc,source_lag_seconds,grid_status,query_hash "
                                "FROM raw_points "
                                f"WHERE timestamp_ms IN ({placeholders})"
                            )
                            for item in cold.execute(query, part):
                                verified[int(item[0])] = tuple(item)
                        for row in rows:
                            stored = verified.get(int(row[0]))
                            expected = tuple(row)
                            exact_match = stored is not None and len(expected) >= 7 and len(stored) == 7
                            if exact_match:
                                # Verify every persisted field, not just the metric value.
                                # If a pre-existing Cold row has different quality or
                                # provenance, keep the Hot copy and fail safely.
                                exact_match = (
                                    int(stored[0]) == int(expected[0])
                                    and _same_numeric_value(stored[1], expected[1])
                                    and str(stored[2] or "") == str(expected[6] or "")
                                    and str(stored[3] or "") == str(expected[2] or "")
                                    and (
                                        stored[4] is None and expected[3] is None
                                        or stored[4] is not None and expected[3] is not None
                                        and abs(float(stored[4]) - float(expected[3])) <= 1e-9
                                    )
                                    and str(stored[5] or "") == str(expected[4] or "")
                                    and str(stored[6] or "") == str(expected[5] or "")
                                )
                            if not exact_match:
                                cold.rollback()
                                raise RuntimeError("Cold-store full-row verification failed; Hot rows retained")
                        cold.commit()

                    # Delete only after the verified Cold transaction has committed.
                    hot.execute("BEGIN IMMEDIATE")
                    hot.executemany(
                        "DELETE FROM raw_points WHERE timestamp_ms=?",
                        ((timestamp_ms,) for timestamp_ms in timestamps),
                    )
                    hot.execute(
                        """UPDATE store_stats SET
                             first_timestamp_ms=(SELECT MIN(timestamp_ms) FROM raw_points WHERE grid_status!='future_timestamp'),
                             last_timestamp_ms=(SELECT MAX(timestamp_ms) FROM raw_points WHERE grid_status!='future_timestamp')
                           WHERE id=1"""
                    )
                    hot.commit()
                    moved_total += len(rows)

                if len(rows)<batch_size:
                    break
                time.sleep(.015)

        if refresh:
            self.refresh_metadata()
        return moved_total
