import asyncio
import contextlib
import importlib
import io
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@unittest.skipUnless(
    all(importlib.util.find_spec(package) for package in ("aiortc", "dash", "dash_mantine_components")),
    "dashboard dependencies are required",
)
class WebRTCErrorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.directory.cleanup)
        database = str(Path(cls.directory.name) / "samples.db")
        with patch.dict(os.environ, {"WSM_DB_PATH": database}):
            cls.dashboard = importlib.import_module("dashwebapp")
        cls.client = cls.dashboard.server.test_client()

    def setUp(self):
        from av.error import FileNotFoundError as CameraOpenError

        self.camera_url = "rtsp://test-user:test-password@example.invalid/ch0"
        self.error = CameraOpenError(2, "Unable to open camera", self.camera_url)

    def test_camera_startup_error_is_safe_in_response_and_log(self):
        log = io.StringIO()
        with patch.object(self.dashboard, "CAMERA_ENABLED", True):
            with patch.object(self.dashboard, "_ensure_webrtc_running", side_effect=self.error):
                with contextlib.redirect_stdout(log):
                    response = self.client.get("/webrtc/offer")
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.get_data(as_text=True), "Camera connection failed")
        self.assertIn("FileNotFoundError", log.getvalue())
        self.assertNotIn(self.camera_url, log.getvalue())

    def test_camera_restart_error_logs_type_only(self):
        log = io.StringIO()
        with patch.multiple(self.dashboard, _webrtc_player=None, _webrtc_relay=None):
            with patch.object(self.dashboard, "MediaPlayer", side_effect=self.error):
                with contextlib.redirect_stdout(log):
                    asyncio.run(self.dashboard._restart_player())
        self.assertIn("FileNotFoundError", log.getvalue())
        self.assertNotIn(self.camera_url, log.getvalue())

    def test_webrtc_answer_failure_is_safe_in_response_and_log(self):
        def fail_signaling(coroutine, _loop):
            coroutine.close()
            raise RuntimeError(self.camera_url)

        log = io.StringIO()
        with patch.object(self.dashboard, "_webrtc_loop", object()):
            with patch.object(self.dashboard.asyncio, "run_coroutine_threadsafe", side_effect=fail_signaling):
                with contextlib.redirect_stdout(log):
                    response = self.client.post("/webrtc/answer", json={
                        "sdp": "v=0", "type": "answer", "pc_id": "test-peer",
                    })
        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json, {"error": "WebRTC answer failed"})
        self.assertIn("RuntimeError", log.getvalue())
        self.assertNotIn(self.camera_url, log.getvalue())

    def test_webrtc_answer_rejects_malformed_input(self):
        response = self.client.post("/webrtc/answer", json={"type": self.camera_url})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json, {"error": "Invalid WebRTC answer"})

    def test_failed_peer_does_not_schedule_shutdown_with_another_viewer(self):
        class Peer:
            def __init__(self):
                self.connectionState = "new"

            def on(self, _name):
                def register(callback):
                    self.callback = callback
                    return callback
                return register

            def addTrack(self, _track):
                pass

            async def createOffer(self):
                return SimpleNamespace(sdp="test", type="offer")

            async def setLocalDescription(self, offer):
                self.localDescription = offer
                self.iceGatheringState = "complete"

            async def close(self):
                if self.connectionState != "closed":
                    self.connectionState = "closed"
                    await self.callback()

        loop = asyncio.new_event_loop()
        thread = threading.Thread(target=loop.run_forever)
        thread.start()
        try:
            with patch.multiple(
                self.dashboard,
                CAMERA_ENABLED=True,
                RTCPeerConnection=Peer,
                _webrtc_loop=loop,
                _webrtc_player=SimpleNamespace(video=object()),
                _webrtc_relay=SimpleNamespace(subscribe=lambda video: video),
                _active_peer_connections=set(),
                _pending_peer_connections={},
                _pc_started={},
            ), patch.object(self.dashboard, "_schedule_stop_if_idle") as idle:
                offers = [self.client.get("/webrtc/offer").json for _ in range(2)]
                pending = self.dashboard._pending_peer_connections
                failed = pending[offers[0]["pc_id"]][0]
                survivor = pending[offers[1]["pc_id"]][0]

                async def disconnect(peer):
                    peer.connectionState = "failed"
                    await peer.callback()

                asyncio.run_coroutine_threadsafe(disconnect(failed), loop).result(timeout=5)
                self.assertEqual(self.dashboard._active_peer_connections, {survivor})
                self.assertNotIn(offers[0]["pc_id"], pending)
                idle.assert_not_called()

                asyncio.run_coroutine_threadsafe(disconnect(survivor), loop).result(timeout=5)
                self.assertFalse(self.dashboard._active_peer_connections)
                self.assertFalse(pending)
                idle.assert_called_once()
        finally:
            loop.call_soon_threadsafe(loop.stop)
            thread.join(timeout=5)
            loop.close()
