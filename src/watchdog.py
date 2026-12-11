import logging
import os
import sqlite3
import threading
import time
from collections import deque
from datetime import datetime
from dataclasses import dataclass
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

ALERT_DELAY_SEC = 150                # reminders within the same event
REARM_READS = 2
STOVE_ALERTS_PER_RULE = 2
AMBIENT_ALERTS_PER_GROUP = 6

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
        self._stove_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="telegram-stove")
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

        worker = self._stove_worker if category == "threshold" else self._worker
        self._pending[category] = (
            worker.submit(deliver), None if record_in_worker else on_success,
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
        self._stove_worker.shutdown(wait=True)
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


@dataclass(frozen=True)
class ThresholdRule:
    name: str
    metric: str
    limit: float
    label: str
    rate: bool = False
    low: bool = False
    probe: Optional[str] = None

    def triggered(self, value: float) -> bool:
        return value <= self.limit if self.low else value >= self.limit

    def message(self, value: float) -> str:
        return f"{self.label}: {_fmt(value)}"


FLUE_LIMIT_F = 425
STOVE_LIMIT_F = 675
RULES = (
    ThresholdRule("flue_high", K_FLUE, FLUE_LIMIT_F, "Flue High Temperature"),
    ThresholdRule("flue_rising", K_FLUE, 25, "Flue High Rate of Temperature Increase", rate=True),
    ThresholdRule("stove_high", K_STT, STOVE_LIMIT_F, "Stove High Temperature"),
    ThresholdRule("stove_rising", K_STT, 25, "Stove High Rate of Temperature Increase", rate=True),
    ThresholdRule("room_low", K_ROOM, 65, "Room Temperature Below Limit", low=True),
    ThresholdRule("room_high", K_ROOM, 85, "Room Temperature Above Limit"),
    ThresholdRule("humid_high", K_HUM, 65, "Room High Humidity"),
    ThresholdRule("humid_low", K_HUM, 20, "Room Low Humidity", low=True),
    ThresholdRule("flue_suspect", K_FLUE, FLUE_LIMIT_F,
                  "[ALERT] Flue rejected reading (°F). Possible over-temperature or probe fault", probe="flueF"),
    ThresholdRule("stove_suspect", K_STT, STOVE_LIMIT_F,
                  "[ALERT] Stove-top rejected reading (°F). Possible over-temperature or probe fault", probe="sttF"),
)
RULES_BY_NAME = {rule.name: rule for rule in RULES}


def queue_threshold_observations(
    conn: sqlite3.Connection, *, suspect_readings: Optional[Dict[str, float]] = None,
) -> Dict[str, str]:
    """Save threshold episodes and peak values alongside the sample."""
    snapshot = read_metric_snapshot(conn)
    if not snapshot.fresh or snapshot.sampled_at is None:
        return {}
    current, rate = snapshot.rows
    sampled_at = snapshot.sampled_at
    state = {row[0]: row[1:] for row in conn.execute(
        "SELECT rule, episode, active, clear_count, sampled_at FROM threshold_state"
    )}
    receipts = {row[0]: row[1:] for row in conn.execute(
        "SELECT rule, episode, sent_at FROM threshold_cooldown"
    )}
    prior_pending = set()
    if len(state) < len(RULES):
        prior_pending = {row[0] for row in conn.execute("SELECT DISTINCT rule FROM threshold_pending")}
    now = time.time()
    messages = {}
    for rule in RULES:
        value = (rate if rule.rate else current).get(rule.metric)
        if rule.probe is not None:
            suspect = (suspect_readings or {}).get(rule.probe)
            # A fresh valid reading establishes clearance of the rejected-reading condition.
            value = suspect if suspect is not None else (0.0 if value is not None else None)
        active_now = value is not None and rule.triggered(value)
        if active_now:
            messages[rule.name] = rule.message(value)
        episode, active, clear_count, last_sample = state.get(
            rule.name, (0, rule.name in receipts or rule.name in prior_pending, 0, None)
        )
        if sampled_at == last_sample:
            continue
        if active_now:
            active = True
            clear_count = 0
            sent_episode, sent_at = receipts.get(rule.name, (-1, 0))
            if episode != sent_episode or not 0 <= now - sent_at < ALERT_DELAY_SEC:
                peak = "MIN" if rule.low else "MAX"
                conn.execute(
                    f"INSERT INTO threshold_pending(rule, message, observed_at, episode, first_value, peak_value) "
                    f"VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(rule, episode) DO UPDATE SET "
                    f"peak_value = {peak}(COALESCE(threshold_pending.peak_value, excluded.peak_value), "
                    "excluded.peak_value)",
                    (rule.name, messages[rule.name], sampled_at, episode, value, value),
                )
        elif value is not None and active:
            clear_count += 1
            if clear_count >= REARM_READS:
                episode += 1
                active = False
                clear_count = 0
        else:
            clear_count = 0
        conn.execute(
            "INSERT INTO threshold_state(rule, episode, active, clear_count, sampled_at) "
            "VALUES (?, ?, ?, ?, ?) ON CONFLICT(rule) DO UPDATE SET episode=excluded.episode, "
            "active=excluded.active, clear_count=excluded.clear_count, sampled_at=excluded.sampled_at",
            (rule.name, episode, active, clear_count, sampled_at),
        )
    return messages


def watchdog(
    db_path: Optional[str] = None, *, delivery: Optional[AlertDelivery] = None,
    observed_messages: Optional[Dict[str, str]] = None,
) -> None:
    """Send saved alert episodes on separate stove and ambient delivery lanes."""
    path = db_path or DB_NAME
    try:
        _ensure_database(path)
        now = time.time()
        with connect(path) as conn:
            if observed_messages is None:
                conn.execute("BEGIN IMMEDIATE")
                observed_messages = queue_threshold_observations(conn)
            select_pending = (
                "SELECT id, rule, message, observed_at, episode, first_value, peak_value "
                "FROM threshold_pending WHERE rule GLOB ? ORDER BY id LIMIT ?"
            )
            stove_pending = [
                row for rule in RULES if rule.name.startswith(("flue_", "stove_"))
                for row in conn.execute(select_pending, (rule.name, STOVE_ALERTS_PER_RULE))
            ]
            ambient_pending = [
                row for pattern in ("room_*", "humid_*")
                for row in conn.execute(select_pending, (pattern, AMBIENT_ALERTS_PER_GROUP))
            ]
            unknown = conn.execute(
                "SELECT id, rule, message, observed_at, episode, first_value, peak_value "
                "FROM threshold_pending WHERE rule NOT GLOB 'flue_*' AND rule NOT GLOB 'stove_*' "
                "AND rule NOT GLOB 'room_*' AND rule NOT GLOB 'humid_*' ORDER BY id LIMIT ?",
                (AMBIENT_ALERTS_PER_GROUP,),
            ).fetchall()

        def deliver_batch(category: str, pending: list) -> None:
            if not pending:
                return

            def record_threshold_delivery() -> None:
                sent_at = time.time()
                with connect(path) as conn:
                    conn.executemany(
                        "INSERT INTO threshold_cooldown(rule, sent_at, episode) VALUES (?, ?, ?) "
                        "ON CONFLICT(rule) DO UPDATE SET sent_at=excluded.sent_at, episode=excluded.episode "
                        "WHERE excluded.episode >= threshold_cooldown.episode",
                        ((rule, sent_at, episode) for _, rule, _, _, episode, _, _ in pending),
                    )
                    conn.executemany("DELETE FROM threshold_pending WHERE id = ?",
                                     ((row[0],) for row in pending))
                    conn.execute("UPDATE watchDog SET emailtimelastsent = datetime('now','localtime')")

            lines = []
            for _, rule, message, observed_at, _, first, peak in sorted(pending):
                details = []
                has_new_peak = first is not None and peak is not None and peak != first
                if observed_messages.get(rule) != message or now - observed_at >= 10 or has_new_peak:
                    observed = datetime.fromtimestamp(observed_at).astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
                    details.append(f"observed {observed}")
                if has_new_peak:
                    lowest = RULES_BY_NAME.get(rule) and RULES_BY_NAME[rule].low
                    details.append(f"{'lowest' if lowest else 'peak'} {_fmt(peak)}")
                lines.append(f"{message} ({'; '.join(details)})" if details else message)
            _deliver(delivery, category, "\n".join(lines), record_threshold_delivery, path,
                     record_in_worker=True)

        deliver_batch("threshold", stove_pending)
        deliver_batch("ambient threshold", ambient_pending + unknown)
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
