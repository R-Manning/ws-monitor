"""Standalone, fault-tolerant stove-room collector."""

import argparse
import math
import signal
import time
from typing import Any, Dict, List, Optional

from config import load_config
from database import connect, delete_older_than, diagnose as diagnose_database, initialize, insert_sample, sync_runtime_settings
from logging_setup import configure_logging
from sensors import create_reader
from service_watchdog import ServiceWatchdog

def _c_to_f(value: Any, low: float, high: float) -> Optional[float]:
    if not isinstance(value, (int, float)):
        return None
    value = float(value)
    if not math.isfinite(value):
        return None
    return round(min(high, max(low, value * 1.8 + 32)), 1)


def convert_reading(raw: Dict[str, Any]) -> Dict[str, Optional[float]]:
    humidity = raw.get("humid")
    valid_humidity = isinstance(humidity, (int, float)) and math.isfinite(humidity)
    return {
        "tempF": _c_to_f(raw.get("tempC"), 10, 125),
        "humid": round(min(100, max(5, humidity)), 1) if valid_humidity else None,
        "flueF": _c_to_f(raw.get("flueC"), 0, 1000),
        "sttF": _c_to_f(raw.get("sttC"), 0, 1000),
    }


def read_with_retries(reader: Any, retries: int, logger: Any) -> Dict[str, Optional[float]]:
    for attempt in range(retries + 1):
        try:
            return convert_reading(reader.read())
        except Exception as exc:
            logger.warning("sensor read failed (attempt %d/%d): %s", attempt + 1, retries + 1, exc)
            if attempt < retries:
                time.sleep(0.25 * (2 ** min(attempt, 3)))
    return convert_reading({})


def run(config: Any, samples: Optional[int] = None, once: bool = False, diagnose: bool = False) -> int:
    # The CLI loads .env before run(), including settings read by the watchdog.
    from telegramalert import telegram_configured
    from watchdog import AlertDelivery, queue_threshold_observations, sensor_health_check, stuck_sensor_check, watchdog

    logger = configure_logging(config.log_level)
    reader = create_reader(config.sensor_mode)
    conn = connect(config.db_path)
    delivery = None
    try:
        initialize(conn)
        if diagnose:
            print({"db_path": str(config.db_path), **diagnose_database(conn),
                   "sensor_mode": type(reader).__name__, "sensors": reader.diagnose()})
            return 0
        interval, history = sync_runtime_settings(conn, config.sample_interval, config.history_days)
        delete_older_than(conn, history)
        count = 0
        stopped = False

        def stop(_signum: int, _frame: Any) -> None:
            nonlocal stopped
            stopped = True

        signal.signal(signal.SIGINT, stop)
        signal.signal(signal.SIGTERM, stop)
        last_retention_cleanup = time.monotonic()
        telegram_configured(warn=True)
        heartbeat = ServiceWatchdog(interval)
        delivery = AlertDelivery()
        next_tick = time.monotonic()
        while not stopped and (samples is None or count < samples) and not (once and count):
            values = read_with_retries(reader, config.retries, logger)
            insert_sample(conn, values, commit=False)
            conn.execute("SAVEPOINT threshold_observations")
            try:
                suspect = getattr(reader, "extreme_readings", {})
                observed_messages = (queue_threshold_observations(conn, suspect_readings=suspect)
                                     if suspect else queue_threshold_observations(conn))
            except Exception:
                conn.execute("ROLLBACK TO threshold_observations")
                logger.exception("unable to queue threshold observations")
                observed_messages = {}
            conn.execute("RELEASE threshold_observations")
            conn.commit()
            heartbeat.sample_committed()
            delivery.collect()
            try:
                watchdog(str(config.db_path), delivery=delivery, observed_messages=observed_messages)
            except Exception:
                logger.exception("threshold alert failed")
            try:
                skipped = {"tempF" if field == "tempC" else field for field in getattr(reader, "skipped_fields", ())}
                sensor_health_check(
                    {name for name, value in values.items() if value is None},
                    skipped_sensors=skipped, delivery=delivery, db_path=str(config.db_path),
                )
            except Exception:
                logger.exception("sensor health alert failed")
            try:
                stuck_sensor_check(values, str(config.db_path), delivery=delivery)
            except Exception:
                logger.exception("stuck-sensor check failed")
            logger.info("sample %d: %s", count + 1, values)
            count += 1
            if time.monotonic() - last_retention_cleanup >= 86400.0:
                delete_older_than(conn, history)
                last_retention_cleanup = time.monotonic()
            next_tick += interval
            if next_tick < time.monotonic():
                next_tick = time.monotonic() + interval
            if not stopped and not once and (samples is None or count < samples):
                time.sleep(max(0.0, next_tick - time.monotonic()))
        return 0
    finally:
        conn.close()
        if delivery is not None:
            delivery.close()


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, help="number of samples, then exit")
    parser.add_argument("--once", action="store_true", help="collect one sample, then exit")
    parser.add_argument("--diagnose", action="store_true", help="read sensors and print their status")
    parser.add_argument("--sensor-mode", choices=("auto", "hardware", "simulated"), default=None)
    parser.add_argument("--db-path", default=None)
    args = parser.parse_args(argv)
    if args.samples is not None and args.samples < 1:
        parser.error("--samples must be positive")
    return run(load_config(args.db_path, args.sensor_mode), args.samples, args.once, args.diagnose)


if __name__ == "__main__":
    raise SystemExit(main())
