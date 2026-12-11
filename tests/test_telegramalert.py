import logging
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import telegramalert


class TelegramAlertTests(unittest.TestCase):
    def setUp(self):
        self.token = "test-token"
        self.chat = "test-chat"
        self.message = "test-alert"
        self.url = f"https://api.telegram.org/bot{self.token}/sendMessage"
        patcher = patch.dict(os.environ, TELEGRAM_BOT_TOKEN=self.token, TELEGRAM_CHAT_ID=self.chat)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_credentials_can_be_loaded_after_import(self):
        response = requests.Response()
        response.status_code = 200
        response._content = b'{"ok":true}'
        with patch.dict(os.environ, TELEGRAM_BOT_TOKEN="", TELEGRAM_CHAT_ID=""), \
                patch.object(telegramalert.session, "post", return_value=response) as post:
            self.assertFalse(telegramalert._send_message(self.message))
            post.assert_not_called()
            os.environ.update(TELEGRAM_BOT_TOKEN=self.token, TELEGRAM_CHAT_ID=self.chat)
            self.assertTrue(telegramalert._send_message(self.message))
            self.assertEqual(post.call_args.args, (self.url,))

    def test_missing_configuration_is_logged_once(self):
        with patch.dict(os.environ, TELEGRAM_BOT_TOKEN="", TELEGRAM_CHAT_ID=""), \
                patch.object(telegramalert, "_config_warning_logged", False):
            with self.assertLogs("ws-monitor.telegram", level="WARNING") as captured:
                self.assertFalse(telegramalert._send_message(self.message))
                self.assertFalse(telegramalert._send_message(self.message))
            self.assertEqual(len(captured.output), 1)
            self.assertIn("TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID", captured.output[0])

    def test_delivery_logging_does_not_recreate_an_unavailable_database(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "missing.db"
            with self.assertLogs("ws-monitor.telegram", level="WARNING"):
                telegramalert.record_telegram_delivery(path, "collector health")
            self.assertFalse(path.exists())

    def test_http_error_logs_only_status_and_sends_json_body(self):
        response = requests.Response()
        response.status_code = 429
        response.reason = "Too Many Requests"
        response.url = f"{self.url}?chat_id={self.chat}&text={self.message}"
        with patch.object(telegramalert.session, "post", return_value=response) as post:
            with self.assertLogs("ws-monitor.telegram", level="WARNING") as captured:
                self.assertFalse(telegramalert._send_message(self.message))

        self.assertEqual(captured.output, ["WARNING:ws-monitor.telegram:Telegram delivery failed (HTTP 429)"])
        self.assertEqual(post.call_args.args, (self.url,))
        self.assertEqual(post.call_args.kwargs["json"], {"chat_id": self.chat, "text": self.message})
        self.assertNotIn("params", post.call_args.kwargs)

    def test_connection_failure_logs_exception_type_only(self):
        with patch.object(telegramalert.session, "post", side_effect=requests.ConnectionError(self.url)):
            with self.assertLogs("ws-monitor.telegram", level="WARNING") as captured:
                self.assertFalse(telegramalert._send_message(self.message))
        self.assertEqual(captured.output, ["WARNING:ws-monitor.telegram:Telegram delivery failed (ConnectionError)"])

    def test_success_returns_true(self):
        response = requests.Response()
        response.status_code = 200
        response._content = b'{"ok":true}'
        with patch.object(telegramalert.session, "post", return_value=response):
            self.assertTrue(telegramalert._send_message(self.message))

    def test_http_success_without_api_acknowledgment_is_not_delivery(self):
        response = requests.Response()
        response.status_code = 200
        for payload in (b'{"ok":false}', b'{"unexpected":true}', b'not JSON'):
            with self.subTest(payload=payload):
                response._content = payload
                with patch.object(telegramalert.session, "post", return_value=response):
                    self.assertFalse(telegramalert._send_message(self.message))

    def test_send_has_hard_deadline_even_if_worker_never_returns(self):
        with tempfile.TemporaryDirectory() as tmp:
            worker = Path(tmp) / "blocked.py"
            worker.write_text("import time\ntime.sleep(60)\n")
            started = time.monotonic()
            with patch.dict(os.environ, TELEGRAM_REQUEST_TIMEOUT_SECONDS="0.2"), \
                    patch.object(telegramalert, "__file__", str(worker)), \
                    self.assertLogs("ws-monitor.telegram", level="WARNING") as logs:
                self.assertFalse(telegramalert.send_message(self.message))
            self.assertLess(time.monotonic() - started, 3)
            self.assertIn("deadline", logs.output[0])

    def test_http_library_debug_logging_is_disabled(self):
        root_logger = logging.getLogger()
        self.addCleanup(root_logger.setLevel, root_logger.level)
        root_logger.setLevel(logging.DEBUG)
        for name in ("urllib3.connectionpool", "urllib3.util.retry"):
            self.assertFalse(logging.getLogger(name).isEnabledFor(logging.DEBUG))
