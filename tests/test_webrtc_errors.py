import asyncio
import contextlib
import importlib
import io
import os
import sys
import tempfile
import threading
import unittest
from collections import deque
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
                    response = self.client.post("/webrtc/offer")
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

    def test_local_peers_complete_ice_and_dtls_handshake(self):
        from aiortc import RTCConfiguration, RTCPeerConnection

        async def exchange():
            config = RTCConfiguration(iceServers=[])
            sender, receiver = RTCPeerConnection(config), RTCPeerConnection(config)
            received = asyncio.get_running_loop().create_future()
            channel = sender.createDataChannel("loopback")

            @receiver.on("datachannel")
            def register(remote):
                @remote.on("message")
                def on_message(message):
                    if not received.done():
                        received.set_result(message)

            @channel.on("open")
            def send():
                channel.send("connected")

            try:
                await sender.setLocalDescription(await sender.createOffer())
                await receiver.setRemoteDescription(sender.localDescription)
                await receiver.setLocalDescription(await receiver.createAnswer())
                await sender.setRemoteDescription(receiver.localDescription)
                self.assertEqual(await asyncio.wait_for(received, timeout=5), "connected")
            finally:
                await asyncio.gather(sender.close(), receiver.close())

        with patch("aioice.ice.get_host_addresses", return_value=["127.0.0.1"]):
            asyncio.run(exchange())

    def test_releasing_camera_ends_a_relay_waiting_for_packets(self):
        from aiortc.mediastreams import MediaStreamError

        async def check():
            receiving = asyncio.Event()

            async def blocked_recv():
                receiving.set()
                await asyncio.Event().wait()

            video = self.dashboard.RelayVideoTrack(SimpleNamespace(recv=blocked_recv))
            with patch.multiple(
                self.dashboard, _webrtc_video=video, _webrtc_player=None, _webrtc_relay=self.dashboard.MediaRelay()
            ):
                proxy = self.dashboard._webrtc_relay.subscribe(video)
                packet = asyncio.create_task(proxy.recv())
                await asyncio.wait_for(receiving.wait(), timeout=2)
                relay_task = self.dashboard._release_player()
                await asyncio.wait_for(relay_task, timeout=2)
                with self.assertRaises(MediaStreamError):
                    await asyncio.wait_for(packet, timeout=2)

        asyncio.run(check())

    def test_offer_does_not_attach_to_camera_while_it_is_restarting(self):
        loop = asyncio.new_event_loop()
        thread = threading.Thread(target=loop.run_forever)
        thread.start()
        closing = threading.Event()
        release = asyncio.Event()

        async def close_peer(_peer):
            closing.set()
            await release.wait()

        try:
            with patch.multiple(
                self.dashboard, CAMERA_ENABLED=True, _webrtc_loop=loop,
                _active_peer_connections={object()}, _offer_attempts=deque(),
                _close_peer=close_peer,
            ), patch.object(self.dashboard, "_release_player"), \
                    patch.object(self.dashboard, "_init_player_if_missing"), \
                    patch.object(self.dashboard, "RTCPeerConnection") as peer:
                restart = asyncio.run_coroutine_threadsafe(self.dashboard._restart_player(), loop)
                try:
                    self.assertTrue(closing.wait(2))
                    response = self.client.post("/webrtc/offer")
                    self.assertEqual(response.status_code, 503)
                    self.assertEqual(response.json, {"error": "Camera is reconnecting"})
                    peer.assert_not_called()
                finally:
                    loop.call_soon_threadsafe(release.set)
                    restart.result(timeout=2)
        finally:
            loop.call_soon_threadsafe(loop.stop)
            thread.join(timeout=2)
            loop.close()

    def test_sweep_survives_concurrent_peer_cleanup(self):
        class Peer:
            connectionState = "new"

        class NextSweep(Exception):
            pass

        async def check():
            peers = {Peer(), Peer()}
            first, second = list(peers)
            started = {id(peer): -1000 for peer in peers}
            slept = False
            closed = []

            async def sleep(_seconds):
                nonlocal slept
                if slept:
                    raise NextSweep
                slept = True

            async def close_peer(peer):
                closed.append(peer)
                peers.clear()
                # The second connection can still say "new" while its close awaits I/O.
                started.clear()

            with patch.multiple(
                self.dashboard, _active_peer_connections=peers,
                _pc_started=started, _pending_peer_connections={}, _close_peer=close_peer,
            ), patch.object(self.dashboard.asyncio, "sleep", sleep):
                with self.assertRaises(NextSweep):
                    await self.dashboard._sweep_stale_peers()
            self.assertEqual(closed, [first])
            self.assertEqual(second.connectionState, "new")

        asyncio.run(check())

    def test_failed_peer_does_not_schedule_shutdown_with_another_viewer(self):
        class Peer:
            def __init__(self, configuration):
                assert configuration.iceServers == []
                self.connectionState = "new"

            def on(self, _name):
                def register(callback):
                    self.callback = callback
                    return callback
                return register

            def addTransceiver(self, _track, *, direction):
                return SimpleNamespace(setCodecPreferences=lambda _codecs: None)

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
                MAX_WEBRTC_PEERS=2,
                RTCPeerConnection=Peer,
                _webrtc_loop=loop,
                _webrtc_player=SimpleNamespace(video=object()),
                _webrtc_video=None,
                _webrtc_relay=SimpleNamespace(subscribe=lambda video: video),
                _active_peer_connections=set(),
                _pending_peer_connections={},
                _pc_started={},
            ), patch.object(self.dashboard, "_schedule_stop_if_idle") as idle:
                offers = [self.client.post("/webrtc/offer").json for _ in range(2)]
                self.assertEqual(self.client.post("/webrtc/offer").status_code, 503)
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
