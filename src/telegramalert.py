import logging
import os

try:
    import requests
except ImportError:  # Telegram is an optional alerting integration.
    requests = None

session = requests.Session() if requests is not None else None
logger = logging.getLogger("ws-monitor.telegram")

# urllib3 debug records can contain the request path, including the bot token.
logging.getLogger("urllib3.connectionpool").setLevel(logging.INFO)
logging.getLogger("urllib3.util.retry").setLevel(logging.INFO)


def send_message(message: str, verification: bool = True) -> bool:
    """Send a message via Telegram bot."""
    bot_token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")
    if session is None or not bot_token or not chat_id:
        return False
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
