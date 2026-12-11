"""Check collector freshness independently of the collector and dashboard."""

import argparse
from contextlib import closing
from dataclasses import asdict, dataclass
import json
import logging
import math
import os
from pathlib import Path
import sqlite3
import tempfile
import time
from typing import Optional

from config import load_config
from database import latest_sample_epoch, settings, stale_after
from telegramalert import record_telegram_delivery, send_message

logger = logging.getLogger("ws-monitor.collector-health")


@dataclass(frozen=True)
class AlertState:
    unavailable_since: Optional[float] = None
    outage_alerted: bool = False


def load_state(path: Path) -> AlertState:
    try:
        state = AlertState(**json.loads(path.read_text()))
        if not isinstance(state.outage_alerted, bool) or (
            state.unavailable_since is not None and not math.isfinite(state.unavailable_since)
        ):
            raise ValueError("invalid alert state")
        return state
    except FileNotFoundError:
        return AlertState()
    except (TypeError, ValueError):
        logger.warning("Invalid collector health state, starting a new check")
        return AlertState()


def save_state(path: Path, state: AlertState) -> None:
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(asdict(state), handle)
            handle.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def read_collector_health(db_path: Path, default_period: float, now: float) -> tuple[Optional[float], float, str]:
    period = default_period
    latest = None
    try:
        uri = db_path.resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True, timeout=5)) as conn:
            period, _ = settings(conn, default_interval=default_period)
            latest = latest_sample_epoch(conn, now=now)
        reason = "the sample table is empty"
    except sqlite3.Error as exc:
        logger.warning("Unable to read collector database (%s)", type(exc).__name__)
        reason = "the sample database is unavailable"

    return latest, period, reason


def check(
    db_path: Path, state_path: Path, default_period: float = 5.0, *, now: Optional[float] = None
) -> None:
    previous = load_state(state_path)
    now = time.time() if now is None else now
    latest, period, reason = read_collector_health(db_path, default_period, now)

    age = now - latest if latest is not None else None
    limit = stale_after(period)

    def send_status(message: str) -> bool:
        if not send_message(message):
            return False
        if db_path.is_file():
            record_telegram_delivery(db_path, "collector health")
        return True

    if age is not None and 0 <= age <= limit:
        state = AlertState()
        if previous.outage_alerted and not send_status("[RECOVERY] Stove monitor collector is writing samples again."):
            state = AlertState(outage_alerted=True)
    else:
        since = previous.unavailable_since
        if since is None or since > now:
            since = now
        alerted = previous.outage_alerted
        if not alerted and (age is not None or now - since >= limit):
            if age is not None:
                reason = "the latest sample is dated in the future" if age < 0 else f"last sample was {age:.0f}s ago"
            logger.warning("Stove monitor collector unavailable: %s", reason)
            alerted = send_status(f"[ALERT] Stove monitor collector data unavailable ({reason}).")
        state = AlertState(since, alerted)

    if state != previous:
        save_state(state_path, state)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state-file", type=Path, help="path for collector outage alert state")
    args = parser.parse_args()
    state_path = args.state_file
    if state_path is None:
        state_directory = os.getenv("STATE_DIRECTORY")
        if not state_directory:
            parser.error("--state-file is required outside systemd")
        state_path = Path(state_directory) / "alerts.json"
    config = load_config()
    logging.basicConfig(level=config.log_level)
    check(config.db_path, state_path, config.sample_interval or 5.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
