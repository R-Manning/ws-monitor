"""Ping an external HTTPS heartbeat monitor when collection is fresh."""

import logging
import os
import time

from collector_health import read_collector_health
from config import load_config
from database import stale_after
from telegramalert import send_heartbeat

logger = logging.getLogger("ws-monitor.external-heartbeat")


def main() -> int:
    config = load_config()
    logging.basicConfig(level=config.log_level)
    url = os.getenv("WSM_HEARTBEAT_URL")
    if not url:
        logger.warning("External heartbeat is disabled (missing WSM_HEARTBEAT_URL)")
        return 0
    now = time.time()
    latest, period, _ = read_collector_health(config.db_path, config.sample_interval or 5.0, now)
    if latest is None or not 0 <= now - latest <= stale_after(period):
        logger.warning("External heartbeat skipped because collector samples are stale or unavailable")
        return 0
    return 0 if send_heartbeat(url) else 1


if __name__ == "__main__":
    raise SystemExit(main())
