import json
import logging
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from threading import Lock
from urllib.parse import urlsplit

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


def _request_timeout() -> float:
    try:
        seconds = float(os.getenv("TELEGRAM_REQUEST_TIMEOUT_SECONDS", "10"))
        if math.isfinite(seconds) and seconds > 0:
            return seconds
    except ValueError:
        pass
    logger.warning("Invalid Telegram request timeout. Using 10 seconds")
    return 10.0


def _run_request(mode: str, payload: dict, deadline: float) -> bool:
    """Run the HTTP attempt in a process that can be stopped at the deadline."""
    try:
        result = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), mode],
            input=json.dumps(payload), text=True, timeout=deadline, check=False,
        )
    except subprocess.TimeoutExpired:
        logger.warning("%s request exceeded the %.1f-second deadline", mode, deadline)
        return False
    except OSError as exc:
        logger.warning("Unable to start %s request (%s)", mode, type(exc).__name__)
        return False
    return result.returncode == 0


def send_message(message: str, verification: bool = True) -> bool:
    """Send a message with a hard end-to-end attempt deadline."""
    if not telegram_configured(warn=True):
        return False
    deadline = _request_timeout()
    return _run_request("telegram", {"message": message, "verification": verification, "timeout": deadline}, deadline)


def send_heartbeat(url: str, *, deadline: float = 8.0) -> bool:
    try:
        parts = urlsplit(url)
        valid = parts.scheme == "https" and parts.hostname and parts.username is None
    except ValueError:
        valid = False
    if not valid:
        logger.warning("Heartbeat URL must be an HTTPS URL without embedded credentials")
        return False
    if session is None:
        logger.warning("Heartbeat sender is unavailable (requests is missing)")
        return False
    return _run_request("heartbeat", {"url": url, "timeout": deadline}, deadline)


def _send_message(message: str, verification: bool = True, timeout: float = 10.0) -> bool:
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
            timeout=timeout,
            allow_redirects=False,
        )
        resp.raise_for_status()
        if not 200 <= resp.status_code < 300 or resp.json().get("ok") is not True:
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



def _send_heartbeat(url: str, timeout: float) -> bool:
    try:
        response = session.get(url, timeout=timeout, allow_redirects=False)
        if 200 <= response.status_code < 300:
            return True
        logger.warning("Heartbeat delivery failed (HTTP %d)", response.status_code)
    except Exception as exc:
        logger.warning("Heartbeat delivery failed (%s)", type(exc).__name__)
    return False


if __name__ == "__main__":
    # Credentials and payload never appear in the process command line.
    handler = {"telegram": _send_message, "heartbeat": _send_heartbeat}[sys.argv[1]]
    raise SystemExit(0 if handler(**json.load(sys.stdin)) else 1)
