"""SQLite persistence for collector samples."""

from datetime import datetime, timezone
import math
from pathlib import Path
import sqlite3
import time
from typing import Dict, Optional, Union


SAMPLE_COLUMNS = ("tempF", "humid", "flueF", "sttF")


class ManagedConnection(sqlite3.Connection):
    """SQLite connection whose context manager also closes the handle."""

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            return super().__exit__(exc_type, exc_value, traceback)
        finally:
            self.close()


def connect(path: Union[str, Path], *, create: bool = True) -> sqlite3.Connection:
    p = Path(path)
    if create:
        p.parent.mkdir(parents=True, exist_ok=True)
    target = p if create else p.resolve().as_uri() + "?mode=rw"
    conn = sqlite3.connect(target, uri=not create, timeout=10, factory=ManagedConnection)
    conn.execute("PRAGMA busy_timeout=10000")
    conn.execute("PRAGMA synchronous=NORMAL")
    return conn


def _sample_epoch(timestamp: str) -> float:
    if timestamp.endswith("Z"):
        timestamp = timestamp[:-1] + "+00:00"
    return datetime.fromisoformat(timestamp).timestamp()


def _legacy_epoch(timestamp: Optional[str]) -> Optional[float]:
    try:
        return _sample_epoch(timestamp) if timestamp else None
    except (TypeError, ValueError, OverflowError, OSError):
        # Preserve unreadable historical rows for inspection.
        return None


def _migrate_samples(conn: sqlite3.Connection) -> None:
    existing = {entry[1] for entry in conn.execute("PRAGMA table_info(stove_room)")}
    for column in SAMPLE_COLUMNS:
        flag = f"{column}_ok"
        if flag not in existing:
            conn.execute(f"ALTER TABLE stove_room ADD COLUMN {flag} INTEGER NOT NULL DEFAULT 0")
            conn.execute(f"UPDATE stove_room SET {flag} = 1 WHERE {column} IS NOT NULL")
    if "sampled_at" not in existing:
        conn.execute("ALTER TABLE stove_room ADD COLUMN sampled_at REAL")
        conn.create_function("legacy_sample_epoch", 1, _legacy_epoch)
        try:
            conn.execute("UPDATE stove_room SET sampled_at = legacy_sample_epoch(datetime)")
        finally:
            conn.create_function("legacy_sample_epoch", 1, None)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_stove_room_sampled_at ON stove_room(sampled_at)")


def _enable_wal(conn: sqlite3.Connection) -> None:
    # Changing journal mode can return BUSY before SQLite's busy timeout.
    deadline = time.monotonic() + 10
    while True:
        try:
            conn.execute("PRAGMA journal_mode=WAL").fetchone()
            return
        except sqlite3.OperationalError as exc:
            if "locked" not in str(exc) or time.monotonic() >= deadline:
                raise
            time.sleep(0.05)



def _migrate_threshold_alerts(conn: sqlite3.Connection) -> None:
    pending = {row[1] for row in conn.execute("PRAGMA table_info(threshold_pending)")}
    if "episode" not in pending:
        conn.execute("ALTER TABLE threshold_pending RENAME TO threshold_pending_legacy")
        conn.execute("""
            CREATE TABLE threshold_pending (
                id INTEGER PRIMARY KEY, rule TEXT NOT NULL, message TEXT NOT NULL,
                observed_at REAL NOT NULL, episode INTEGER NOT NULL DEFAULT 0,
                first_value REAL, peak_value REAL, UNIQUE(rule, episode)
            )
        """)
        for rule, message, observed_at in conn.execute(
            "SELECT rule, message, observed_at FROM threshold_pending_legacy"
        ):
            try:
                value = float(message.rsplit(": ", 1)[-1])
                if not math.isfinite(value):
                    value = None
            except ValueError:
                value = None
            conn.execute(
                "INSERT INTO threshold_pending(rule, message, observed_at, first_value, peak_value) "
                "VALUES (?, ?, ?, ?, ?)",
                (rule, message, observed_at, value, value),
            )
        conn.execute("DROP TABLE threshold_pending_legacy")
    cooldown = {row[1] for row in conn.execute("PRAGMA table_info(threshold_cooldown)")}
    if "episode" not in cooldown:
        conn.execute("ALTER TABLE threshold_cooldown ADD COLUMN episode INTEGER NOT NULL DEFAULT 0")

def initialize(conn: sqlite3.Connection) -> None:
    _enable_wal(conn)
    try:
        # Serialize startup across the collector and dashboard, including schema inspection.
        conn.executescript("""
            BEGIN IMMEDIATE;
            CREATE TABLE IF NOT EXISTS stove_room (
                id INTEGER PRIMARY KEY,
                datetime TEXT NOT NULL,
                sampled_at REAL NOT NULL,
                tempF REAL, humid REAL, flueF REAL, sttF REAL,
                tempF_ok INTEGER NOT NULL DEFAULT 0,
                humid_ok INTEGER NOT NULL DEFAULT 0,
                flueF_ok INTEGER NOT NULL DEFAULT 0,
                sttF_ok INTEGER NOT NULL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS idx_stove_room_datetime ON stove_room(datetime);
            CREATE TABLE IF NOT EXISTS settings (
                sampleFreq INTEGER NOT NULL, dataHist INTEGER NOT NULL,
                graphRange INTEGER NOT NULL, rateDenominator INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS watchDog (
                id INTEGER PRIMARY KEY CHECK (id = 1), emailtimelastsent TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS sensor_status (
                sensor TEXT PRIMARY KEY,
                stuck INTEGER NOT NULL DEFAULT 0,
                changed_at TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS threshold_cooldown (
                rule TEXT PRIMARY KEY,
                sent_at REAL NOT NULL,
                episode INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS threshold_pending (
                id INTEGER PRIMARY KEY, rule TEXT NOT NULL, message TEXT NOT NULL,
                observed_at REAL NOT NULL, episode INTEGER NOT NULL DEFAULT 0,
                first_value REAL, peak_value REAL, UNIQUE(rule, episode)
            );
            CREATE TABLE IF NOT EXISTS threshold_state (
                rule TEXT PRIMARY KEY, episode INTEGER NOT NULL, active INTEGER NOT NULL,
                clear_count INTEGER NOT NULL, sampled_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS telegram_delivery (
                category TEXT PRIMARY KEY,
                sent_at REAL NOT NULL
            );
            INSERT INTO settings(sampleFreq, dataHist, graphRange, rateDenominator)
            SELECT 5, 7, 12, 60 WHERE NOT EXISTS (SELECT 1 FROM settings);
            INSERT INTO watchDog (emailtimelastsent)
            SELECT NULL WHERE NOT EXISTS (SELECT 1 FROM watchDog);
        """)
        _migrate_samples(conn)
        _migrate_threshold_alerts(conn)
        conn.commit()
    except Exception:
        conn.rollback()
        raise


def latest_sample_epoch(conn: sqlite3.Connection, *, now: Optional[float] = None) -> Optional[float]:
    if now is None:
        return conn.execute("SELECT MAX(sampled_at) FROM stove_room").fetchone()[0]
    # A backwards clock correction can leave an older sample dated in the future.
    return conn.execute(
        "SELECT COALESCE((SELECT MAX(sampled_at) FROM stove_room WHERE sampled_at <= ?), "
        "(SELECT MIN(sampled_at) FROM stove_room))",
        (now,),
    ).fetchone()[0]


def stale_after(sample_period: float) -> float:
    return max(30.0, 3 * sample_period)


def diagnose(conn: sqlite3.Connection) -> dict[str, object]:
    """Return non-secret health information for an operator diagnostic."""
    count = conn.execute("SELECT COUNT(*) FROM stove_room").fetchone()[0]
    latest = latest_sample_epoch(conn)
    journal = conn.execute("PRAGMA journal_mode").fetchone()[0]
    integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
    return {
        "rows": count,
        "latest": datetime.fromtimestamp(latest).isoformat(" ") if latest is not None else None,
        "journal_mode": journal,
        "integrity": integrity,
    }


def insert_sample(
    conn: sqlite3.Connection, values: Dict[str, Optional[float]],
    timestamp: Optional[str] = None, *, commit: bool = True,
) -> None:
    sampled_at = time.time() if timestamp is None else _sample_epoch(timestamp)
    # An explicit UTC timestamp also works with legacy datetime primary keys.
    timestamp = datetime.fromtimestamp(sampled_at, timezone.utc).isoformat(" ", timespec="microseconds")
    valid = {column: values.get(column) is not None for column in SAMPLE_COLUMNS}
    conn.execute(
        "INSERT INTO stove_room "
        "(datetime,sampled_at,tempF,humid,flueF,sttF,tempF_ok,humid_ok,flueF_ok,sttF_ok) "
        "VALUES (?,?,?,?,?,?,?,?,?,?)",
        (timestamp, sampled_at, *(values.get(column) for column in SAMPLE_COLUMNS),
         *(int(valid[column]) for column in SAMPLE_COLUMNS)),
    )
    if commit:
        conn.commit()


def delete_older_than(
    conn: sqlite3.Connection, history_days: int, *, now: Optional[datetime] = None
) -> int:
    cutoff = (time.time() if now is None else now.timestamp()) - history_days * 86400
    cursor = conn.execute("DELETE FROM stove_room WHERE sampled_at < ?", (cutoff,))
    conn.commit()
    return cursor.rowcount


def settings(conn: sqlite3.Connection, default_interval: float = 5.0, default_history: int = 7) -> tuple[float, int]:
    row = conn.execute("SELECT sampleFreq, dataHist FROM settings LIMIT 1").fetchone()
    if not row:
        return default_interval, default_history
    try:
        interval = float(row[0])
        if not math.isfinite(interval) or interval <= 0:
            interval = default_interval
    except (TypeError, ValueError):
        interval = default_interval
    try:
        history = max(1, int(row[1] or default_history))
    except (TypeError, ValueError, OverflowError):
        history = default_history
    return interval, history


def rate_window_seconds(conn: sqlite3.Connection) -> int:
    row = conn.execute("SELECT rateDenominator FROM settings LIMIT 1").fetchone()
    try:
        return max(1, int(row[0])) if row else 60
    except (TypeError, ValueError, OverflowError):
        return 60


def sync_runtime_settings(
    conn: sqlite3.Connection,
    sample_interval: Optional[float] = None,
    history_days: Optional[int] = None,
) -> tuple[float, int]:
    """Apply explicit overrides; preserve valid settings already in the database."""
    saved_interval, saved_history = settings(conn)
    interval = saved_interval if sample_interval is None else sample_interval
    if not math.isfinite(interval):
        raise ValueError("Sample interval must be finite")
    interval = max(2.0, interval)
    history = saved_history if history_days is None else max(1, int(history_days))
    conn.execute(
        "UPDATE settings SET sampleFreq=?, dataHist=? WHERE sampleFreq IS NOT ? OR dataHist IS NOT ?",
        (interval, history, interval, history),
    )
    conn.commit()
    return interval, history
