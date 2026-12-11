"""Database-backed current and rate metrics shared by the app and watchdog."""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, Union
import sqlite3
import time

from database import connect, initialize, latest_sample_epoch, rate_window_seconds, settings, stale_after

METRIC_COLUMNS = (
    ("flueF", "Flue (F)"),
    ("sttF", "STT (F)"),
    ("tempF", "Room (F)"),
    ("humid", "Humidity (%)"),
)


def _number(value: Any) -> Optional[float]:
    return None if value is None else float(value)


def _rounded(value: Optional[float]) -> Optional[float]:
    return None if value is None else round(value, 1)


@dataclass(frozen=True)
class MetricSnapshot:
    rows: list[dict]
    last_sample: Optional[str]
    age_seconds: Optional[float]
    fresh: bool
    sampled_at: Optional[float] = None


def get_metric_snapshot(
    db_path: Union[str, Path], ensure_schema: bool = True, *, now: Optional[datetime] = None
) -> MetricSnapshot:
    """Return dashboard metrics without importing Dash or pandas."""
    with connect(db_path) as conn:
        if ensure_schema:
            initialize(conn)
        conn.execute("BEGIN")
        return read_metric_snapshot(conn, now=now)


def read_metric_snapshot(
    conn: sqlite3.Connection, *, now: Optional[datetime] = None,
) -> MetricSnapshot:
    """Read metrics in the caller's transaction, including any pending sample."""
    sample_period, _ = settings(conn)
    rate_window = rate_window_seconds(conn)
    current_epoch = time.time() if now is None else now.timestamp()
    latest = latest_sample_epoch(conn, now=current_epoch)
    age_seconds = current_epoch - latest if latest is not None else None
    fresh = age_seconds is not None and 0 <= age_seconds <= stale_after(sample_period)
    rows = []
    if fresh:
        cursor = conn.execute(
            "SELECT sampled_at, flueF, sttF, tempF, humid FROM stove_room "
            "WHERE sampled_at BETWEEN ? AND ? ORDER BY sampled_at DESC, rowid DESC",
            (latest - rate_window, latest),
        )
        cursor.row_factory = sqlite3.Row
        rows = cursor.fetchall()

    current: dict[str, Optional[float]] = {label: None for _, label in METRIC_COLUMNS}
    rates: dict[str, Optional[float]] = {label: None for _, label in METRIC_COLUMNS}
    last_sample = (
        datetime.fromtimestamp(latest).isoformat(" ", timespec="seconds") if latest is not None else None
    )
    if rows:
        for column, label in METRIC_COLUMNS:
            newest = _number(rows[0][column])
            current[label] = newest
            if newest is None:
                continue
            previous = latest
            for row in rows[1:]:
                older = row["sampled_at"]
                if older == previous:
                    continue
                value = _number(row[column])
                if value is None or previous - older > 3 * sample_period:
                    break
                rates[label] = (newest - value) * 60 / (latest - older)
                previous = older

    values = [
        {"Data-Type": "Current Values", **{k: _rounded(v) for k, v in current.items()}},
        {"Data-Type": "Rate/minute", **{k: _rounded(v) for k, v in rates.items()}},
    ]
    return MetricSnapshot(values, last_sample, age_seconds, fresh, latest)


def get_metrics(
    db_path: Union[str, Path], ensure_schema: bool = True, *, now: Optional[datetime] = None
) -> list[dict]:
    return get_metric_snapshot(db_path, ensure_schema=ensure_schema, now=now).rows
