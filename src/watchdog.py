import logging
import os
import sqlite3
import threading
import time
from collections import deque
from datetime import datetime
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Dict, List, Tuple, Set, Optional, Deque

from telegramalert import record_telegram_delivery, send_message

from metrics import read_metric_snapshot
from database import connect, initialize
from paths import get_db_path

logger = logging.getLogger("ws-monitor.watchdog")

# === Config ===
FAIL_THRESHOLD = 12                 # consecutive bad reads before alert
ALERT_COOLDOWN_SEC = 2.5 * 60        # per-sensor cooldown in sensor_health_check
REPORT_RECOVERY = True              # send "[RECOVERY]" when sensor becomes OK

ALERT_DELAY_SEC = int(2.5 * 60)     # main watchdog message min spacing

DB_NAME = str(get_db_path())

# Stuck-sensor detection: a channel reporting the exact same value for this
# long while at least one other channel is moving is treated as frozen.
STUCK_WINDOW_S = max(30.0, float(os.getenv("WSM_STUCK_WINDOW_S", "300")))
STUCK_PEER_DELTA_F = max(0.1, float(os.getenv("WSM_STUCK_PEER_DELTA_F", "1.0")))

STUCK_SENSORS = ("flueF", "sttF")

# Metrics keys used by update_metrics()
# metrics[0] = current; metrics[1] = rate/min
K_FLUE = "Flue (F)"
K_STT = "STT (F)"
K_ROOM = "Room (F)"
K_HUM  = "Humidity (%)"


# === State for sensor_health_check ===
failure_counts: Dict[str, int] = {'tempF': 0, 'humid': 0, 'flueF': 0, 'sttF': 0}
last_alert_time: Dict[str, float] = {k: float("-inf") for k in failure_counts}
in_failure_state: Dict[str, bool] = {k: False for k in failure_counts}

# === State for stuck_sensor_check ===
_stuck_windows: Dict[str, Deque[Tuple[float, Optional[float]]]] = {k: deque() for k in STUCK_SENSORS}
_stuck_in_alert: Dict[str, bool] = {k: False for k in STUCK_SENSORS}
_stuck_last_alert_time: Dict[str, float] = {k: float("-inf") for k in STUCK_SENSORS}
_stuck_persisted: Dict[str, bool] = {}
_stuck_value: Dict[str, Optional[float]] = {k: None for k in STUCK_SENSORS}

_monotonic = time.monotonic  # localize for tiny perf win


# ---------- DB helpers ----------
_db_initialized: Set[str] = set()
_ensure_lock = threading.Lock()


def _ensure_database(path: str) -> None:
    """Initialize a database's schema once per path (thread-safe)."""
    key = str(Path(path).resolve())
    if key in _db_initialized:
        return
    with _ensure_lock:
        if key in _db_initialized:
            return
        with connect(key) as conn:
            initialize(conn)
        _db_initialized.add(key)


class AlertDelivery:
    """One in-flight Telegram request per alert type, with no sample backlog."""

    def __init__(self) -> None:
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="telegram")
        self._pending: dict[str, tuple[Future, Optional[Callable[[], None]]]] = {}

    def submit(
        self, category: str, message: str, on_success: Callable[[], None],
        *, record_in_worker: bool = False,
    ) -> bool:
        if category in self._pending:
            return False

        def deliver() -> bool:
            delivered = send_message(message)
            if delivered and record_in_worker:
                on_success()
            return delivered

        self._pending[category] = (
            self._worker.submit(deliver), None if record_in_worker else on_success,
        )
        return True

    def collect(self) -> None:
        """Apply delivery results on the same thread that updates alert state."""
        for category, (future, on_success) in list(self._pending.items()):
            if future.done():
                del self._pending[category]
                try:
                    if future.result() and on_success is not None:
                        on_success()
                except Exception:
                    logger.exception("unable to send or record %s alert", category)

    def close(self) -> None:
        self._worker.shutdown(wait=True)
        self.collect()


def _deliver(
    delivery: Optional[AlertDelivery], category: str, message: str,
    on_success: Callable[[], None], db_path: Optional[str], *, record_in_worker: bool = False,
) -> bool:
    def record() -> None:
        on_success()
        if db_path is not None:
            record_telegram_delivery(db_path, category)

    if delivery is not None:
        return delivery.submit(category, message, record, record_in_worker=record_in_worker)
    if send_message(message):
        record()
    return True


# ---------- Message generation ----------
def _fmt(v) -> str:
    """Format numeric values as ints if they look integral, else 1 decimal."""
    try:
        if abs(v - int(v)) < 1e-9:
            return str(int(v))
        return f"{v:.1f}"
    except Exception:
        return str(v)


def _threshold_messages(metrics: Tuple[dict, dict]) -> Dict[str, str]:
    current, rate = metrics
    rules = (
        ("flue_high", current, K_FLUE, ">=", 425, "Flue High Temperature"),
        ("flue_rising", rate, K_FLUE, ">=", 25, "Flue High Rate of Temperature Increase"),
        ("stove_high", current, K_STT, ">=", 675, "Stove High Temperature"),
        ("stove_rising", rate, K_STT, ">=", 25, "Stove High Rate of Temperature Increase"),
        ("room_low", current, K_ROOM, "<=", 65, "Room Temperature Below Limit"),
        ("room_high", current, K_ROOM, ">=", 85, "Room Temperature Above Limit"),
        ("humid_high", current, K_HUM, ">=", 65, "Room High Humidity"),
        ("humid_low", current, K_HUM, "<=", 20, "Room Low Humidity"),
    )

    messages = {}
    for rule, source, key, comparator, threshold, label in rules:
        value = source.get(key)
        if value is not None and (
            (comparator == ">=" and value >= threshold)
            or (comparator == "<=" and value <= threshold)
        ):
            messages[rule] = f"{label}: {_fmt(value)}"
    return messages


def queue_threshold_observations(conn: sqlite3.Connection) -> Dict[str, str]:
    """Save due alerts alongside the sample that produced them."""
    snapshot = read_metric_snapshot(conn)
    messages = _threshold_messages(tuple(snapshot.rows))
    if messages:
        last_sent = dict(conn.execute("SELECT rule, sent_at FROM threshold_cooldown"))
        now = time.time()
        conn.executemany(
            "INSERT INTO threshold_pending(rule, message, observed_at) VALUES (?, ?, ?) "
            "ON CONFLICT(rule) DO NOTHING",
            ((rule, message, snapshot.sampled_at) for rule, message in messages.items()
             if rule not in last_sent or not 0 <= now - last_sent[rule] < ALERT_DELAY_SEC),
        )
    return messages


def watchdog(
    db_path: Optional[str] = None, *, delivery: Optional[AlertDelivery] = None,
    observed_messages: Optional[Dict[str, str]] = None,
) -> None:
    """Send observations saved in the outbox, including across restarts."""
    path = db_path or DB_NAME
    try:
        _ensure_database(path)
        now = time.time()
        with connect(path) as conn:
            if observed_messages is None:
                conn.execute("BEGIN IMMEDIATE")
                observed_messages = queue_threshold_observations(conn)
            pending = conn.execute(
                "SELECT rule, message, observed_at FROM threshold_pending ORDER BY observed_at, rowid"
            ).fetchall()
        if not pending:
            return

        def record_threshold_delivery() -> None:
            sent_at = time.time()
            with connect(path) as conn:
                conn.executemany(
                    "INSERT INTO threshold_cooldown(rule, sent_at) VALUES (?, ?) "
                    "ON CONFLICT(rule) DO UPDATE SET sent_at=excluded.sent_at",
                    ((rule, sent_at) for rule, _, _ in pending),
                )
                conn.executemany("DELETE FROM threshold_pending WHERE rule = ?",
                                 ((rule,) for rule, _, _ in pending))
                conn.execute("UPDATE watchDog SET emailtimelastsent = datetime('now','localtime')")

        lines = []
        for rule, message, observed_at in pending:
            if observed_messages.get(rule) != message or now - observed_at >= 10:
                observed = datetime.fromtimestamp(observed_at).astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
                message = f"{message} (observed {observed})"
            lines.append(message)
        _deliver(
            delivery, "threshold", "\n".join(lines), record_threshold_delivery, path,
            record_in_worker=True,
        )
    except Exception:
        logger.exception("unable to evaluate or record threshold alert")


def sensor_health_check(
    bad_sensors: Set[str], *, skipped_sensors: Optional[Set[str]] = None,
    delivery: Optional[AlertDelivery] = None, db_path: Optional[str] = None,
) -> None:
    """Update consecutive failure counts and reconcile them with delivered alerts."""
    now = _monotonic()
    messages: List[str] = []
    reported: Dict[str, bool] = {}

    for sensor in failure_counts:
        if skipped_sensors and sensor in skipped_sensors:
            continue
        if sensor in bad_sensors:
            failure_counts[sensor] += 1
            if (failure_counts[sensor] >= FAIL_THRESHOLD
                    and now - last_alert_time[sensor] >= ALERT_COOLDOWN_SEC):
                messages.append(f"[ALERT] {sensor} failed {FAIL_THRESHOLD} consecutive reads.")
                reported[sensor] = True
        else:
            failure_counts[sensor] = 0
            if in_failure_state[sensor]:
                if REPORT_RECOVERY:
                    messages.append(f"[RECOVERY] {sensor} is reading again.")
                    reported[sensor] = False
                else:
                    in_failure_state[sensor] = False

    def record_sensor_delivery() -> None:
        for sensor, failed in reported.items():
            in_failure_state[sensor] = failed
            if failed:
                last_alert_time[sensor] = _monotonic()

    if messages:
        _deliver(delivery, "sensor health", "\n".join(messages), record_sensor_delivery, db_path)


def _sensor_frozen(sensor: str, now: float) -> bool:
    """True if the channel has held the exact same value for STUCK_WINDOW_S."""
    window = _stuck_windows[sensor]
    if len(window) < 2 or now - window[0][0] < STUCK_WINDOW_S:
        return False
    first = window[0][1]
    return all(value == first for _, value in window)


def _peer_active(sensor: str, now: float) -> bool:
    """True if any other channel moved by >= STUCK_PEER_DELTA_F recently."""
    for peer in STUCK_SENSORS:
        if peer == sensor:
            continue
        window = _stuck_windows[peer]
        values = [value for ts, value in window if now - ts <= STUCK_WINDOW_S]
        if len(values) >= 2 and (max(values) - min(values)) >= STUCK_PEER_DELTA_F:
            return True
    return False


def _set_stuck_status(db_path: Optional[str], sensor: str, stuck: bool) -> bool:
    """Persist the freeze flag for the dashboard tile indicator."""
    try:
        path = db_path or DB_NAME
        _ensure_database(path)
        with connect(path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO sensor_status(sensor, stuck, changed_at) "
                "VALUES (?, ?, datetime('now','localtime'))",
                (sensor, 1 if stuck else 0),
            )
        return True
    except Exception:
        logger.exception("unable to persist stuck status for %s", sensor)
        return False


def stuck_sensor_check(
    values: Dict[str, Optional[float]], db_path: Optional[str] = None, *, delivery: Optional[AlertDelivery] = None
) -> None:
    """Update per-channel freeze detection and route alerts via Telegram.

    A channel is 'stuck' when it reports the exact same value across the full
    STUCK_WINDOW_S window while at least one other channel moved by >=
    STUCK_PEER_DELTA_F in that window. A flat but healthy cold stove never
    triggers (no peer movement); a channel frozen mid-burn does.
    """
    now = _monotonic()
    for sensor in STUCK_SENSORS:
        window = _stuck_windows[sensor]
        if window and now - window[-1][0] > STUCK_WINDOW_S:
            window.clear()
        # Keep the last reading at or before the cutoff to establish coverage.
        while len(window) > 1 and now - window[1][0] >= STUCK_WINDOW_S:
            window.popleft()
        value = values.get(sensor)
        if value is not None:
            window.append((now, value))

    messages: List[str] = []
    reported: Dict[str, bool] = {}

    for sensor in STUCK_SENSORS:
        value = values.get(sensor)
        ref = _stuck_value[sensor]
        if ref is not None and value is not None and value != ref:
            ref = None
        freezing = value is not None and _sensor_frozen(sensor, now) and _peer_active(sensor, now)
        if ref is None and freezing:
            ref = _stuck_windows[sensor][0][1]
        _stuck_value[sensor] = ref

        stuck = ref is not None
        if stuck != _stuck_persisted.get(sensor) and _set_stuck_status(db_path, sensor, stuck):
            _stuck_persisted[sensor] = stuck

        if freezing and not _stuck_in_alert[sensor] and now - _stuck_last_alert_time[sensor] >= ALERT_COOLDOWN_SEC:
            messages.append(
                f"[ALERT] {sensor} appears stuck: identical for {int(STUCK_WINDOW_S)}s "
                "while another channel is moving"
            )
            reported[sensor] = True
        elif not stuck and _stuck_in_alert[sensor]:
            messages.append(f"[RECOVERY] {sensor} is no longer stuck (value changed)")
            reported[sensor] = False

    def record_stuck_delivery() -> None:
        _stuck_in_alert.update(reported)

    if messages and _deliver(delivery, "stuck sensor", "\n".join(messages), record_stuck_delivery, db_path or DB_NAME):
        for sensor, stuck in reported.items():
            if stuck:
                _stuck_last_alert_time[sensor] = now
