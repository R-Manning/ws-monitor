import logging
import os
from pathlib import Path
import time
from threading import Lock

from database import connect

try:
    import requests
except ImportError:  # Telegram is an optional alerting integration.
    requests = None

session = requests.Session() if requests is not None else None
logger = logging.getLogger("ws-monitor.telegram")
_config_lock = Lock()
_config_warning_logged = False

# urllib3 debug records can contain the request path, including the bot token.
logging.getLogger("urllib3.connectionpool").setLevel(logging.INFO)
logging.getLogger("urllib3.util.retry").setLevel(logging.INFO)


def telegram_configured(*, warn: bool = False) -> bool:
    global _config_warning_logged
    missing = [key for key in ("TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID") if not os.getenv(key)]
    configured = session is not None and not missing
    if warn and not configured:
        with _config_lock:
            if not _config_warning_logged:
                reason = "missing " + ", ".join(missing) if missing else "requests is unavailable"
                logger.warning("Telegram notifications are disabled (%s)", reason)
                _config_warning_logged = True
    return configured


def record_telegram_delivery(db_path: str | Path, category: str) -> None:
    """Record Telegram acceptance without changing the outcome of the send."""
    try:
        with connect(db_path, create=False) as conn:
            conn.execute(
                "INSERT INTO telegram_delivery(category, sent_at) VALUES (?, ?) "
                "ON CONFLICT(category) DO UPDATE SET sent_at=excluded.sent_at",
                (category, time.time()),
            )
    except Exception:
        logger.warning("Unable to record Telegram delivery (%s)", category)


def send_message(message: str, verification: bool = True) -> bool:
    """Send a message via Telegram bot."""
    if not telegram_configured(warn=True):
        return False
    bot_token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")
    try:
        resp = session.post(
            f"https://api.telegram.org/bot{bot_token}/sendMessage",
            json={"chat_id": chat_id, "text": message},
            verify=verification,
            timeout=float(os.getenv("TELEGRAM_REQUEST_TIMEOUT_SECONDS", "10")),
        )
        resp.raise_for_status()
        if resp.json().get("ok") is not True:
            logger.warning("Telegram did not acknowledge delivery")
            return False
        return True
    except requests.HTTPError as exc:
        if exc.response is not None:
            logger.warning("Telegram delivery failed (HTTP %d)", exc.response.status_code)
        else:
            logger.warning("Telegram delivery failed (HTTP error)")
        return False
    except Exception as exc:
        logger.warning("Telegram delivery failed (%s)", type(exc).__name__)
        return False
