# dash_app.py
import os
import hmac
import time
import threading
import sqlite3
import math
import json
import asyncio
import uuid
from collections import deque
from contextlib import closing
from datetime import datetime, timezone
from typing import Tuple, List, Dict, Any, Optional

from dotenv import load_dotenv
from paths import get_db_path, project_root

env_path = project_root() / ".env"
if env_path.exists():
    load_dotenv(env_path)

import signal, sys
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import dash_mantine_components as dmc
from dash import Dash, dash_table, dcc, html, Input, Output
from dash.dependencies import ClientsideFunction
from flask import Response, request
from werkzeug.exceptions import RequestEntityTooLarge
from database import connect, initialize, rate_window_seconds, settings
from metrics import MetricSnapshot, get_metric_snapshot
from telegramalert import record_telegram_delivery, send_message
from threading import Lock

from aiortc import MediaStreamTrack, RTCConfiguration, RTCPeerConnection, RTCRtpSender, RTCSessionDescription
from aiortc.contrib.media import MediaPlayer, MediaRelay
from aiortc.mediastreams import MediaStreamError

# Track viewers and manage the WebRTC session lazily
_idle_stop_timer = None
IDLE_GRACE_S = 10  # wait this long after last viewer disconnects before stopping the stream


# ──────────────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────────────
DB_PATH = str(get_db_path())
with connect(DB_PATH) as _conn:
    initialize(_conn)

DATA_TABLE = "stove_room"
MAX_POINTS = 2000
GRAPH_INTERVAL_S = 15

# Column order we expect from stove_room for plotting/metrics
DATA_COLS = ["datetime", "flueF", "sttF", "tempF", "humid"]

# Example Wyze RTSP URL pattern (adjust for your camera):
# rtsp://username:password@CAMERA_IP/live
RTSP_URL = os.getenv("WYZE_RTSP_URL")
CAMERA_ENABLED = os.getenv("WSM_CAMERA_ENABLED", "true").lower() in {"1", "true", "yes", "on"}
CAMERA_ENABLED = CAMERA_ENABLED and bool(RTSP_URL)
DASHBOARD_BIND = os.getenv("WSM_DASHBOARD_BIND", "0.0.0.0")
DASHBOARD_PORT = int(os.getenv("WSM_DASHBOARD_PORT", "8050"))
if not 1 <= DASHBOARD_PORT <= 65535:
    raise ValueError("WSM_DASHBOARD_PORT must be between 1 and 65535")
MAX_WEBRTC_PEERS = max(1, int(os.getenv("WSM_WEBRTC_MAX_PEERS", "4")))
OFFER_WINDOW_S = 30
OFFER_LIMIT_PER_IP = 6
OFFER_LIMIT_TOTAL = 32
_offer_attempts = deque()
_offer_limit_lock = Lock()
DASHBOARD_USERNAME = os.getenv("WSM_DASHBOARD_USERNAME", "stove")
DASHBOARD_PASSWORD = os.getenv("WSM_DASHBOARD_PASSWORD", "")
_test_alert_lock = Lock()
_next_test_alert = float("-inf")

RECONNECT_DELAY_S = float(os.getenv("RECONNECT_DELAY_S", "3"))

# =========================
# WebRTC shared state
# =========================
_webrtc_player = None       # aiortc MediaPlayer — single RTSP connection
_webrtc_relay = None        # aiortc MediaRelay — fan-out to multiple viewers
_webrtc_video = None        # cancellable source shared by the relay and health probe
_webrtc_lock = Lock()
_webrtc_loop = None         # asyncio event loop for aiortc
_webrtc_thread = None       # daemon thread running the event loop
_webrtc_supervisors = []
_camera_restarting = False
_active_peer_connections = set()
_pending_peer_connections = {}
_pc_started: Dict[int, float] = {}       # id(pc) -> creation time, for stale cleanup

# Hanging-chad / stale-connection protection
PENDING_PEER_TTL_S = 30.0    # offer handed out but browser never answered
STUCK_PEER_TTL_S = 60.0      # PC stuck in new/connecting this long gets closed
SWEEP_INTERVAL_S = 15.0

# Camera self-heal
HEALTH_CHECK_INTERVAL_S = 10.0
HEALTH_RECV_TIMEOUT_S = 5.0
HEALTH_MAX_MISSES = 2

# ──────────────────────────────────────────────────────────────────────────────
# Settings cache (re-reads DB at most once per minute)
# ──────────────────────────────────────────────────────────────────────────────
_settings_cache: Optional[Tuple[float, Tuple[float, int]]] = None
_SETTINGS_CACHE_TTL = 60.0


def get_settings_cached() -> Tuple[float, int]:
    """Return (sample_period_s, rate_window_s) from settings table, cached for 60s."""
    global _settings_cache
    now = time.monotonic()
    if _settings_cache is not None:
        cached_at, cached_val = _settings_cache
        if now - cached_at < _SETTINGS_CACHE_TTL:
            return cached_val
    _settings_cache = (now, _get_settings_raw())
    return _settings_cache[1]


def _get_settings_raw() -> Tuple[float, int]:
    with connect(DB_PATH) as conn:
        sample_period, _ = settings(conn)
        return max(1.0, sample_period), rate_window_seconds(conn)


# ──────────────────────────────────────────────────────────────────────────────
# Graph cache (avoids rebuilding Plotly figure every tick)
# ──────────────────────────────────────────────────────────────────────────────
_graph_cache: Optional[Tuple[Tuple, float, go.Figure]] = None


def _sql_rows(sql: str, params: tuple) -> List[Dict[str, Any]]:
    """Run a read query and return a list of dicts (replaces pandas.read_sql_query)."""
    with connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(row) for row in conn.execute(sql, params).fetchall()]


def get_downsampled(timeframe_minutes: int) -> List[Dict[str, Any]]:
    """AVG-downsampled data covering the full window (<= MAX_POINTS rows)."""
    window_s = max(60, int(timeframe_minutes) * 60)
    sample_period_s, _ = get_settings_cached()
    sample_period_s = max(1, math.ceil(sample_period_s))
    bucket_s = max(sample_period_s, math.ceil(window_s / (MAX_POINTS - 1)))

    sql = f"""
    WITH bucketed AS (
        SELECT
            (CAST(sampled_at AS INTEGER) / ?) * ? AS bucket_epoch,
            sampled_at, flueF, sttF, tempF, humid
        FROM "{DATA_TABLE}"
        WHERE sampled_at BETWEEN ? AND ?
    )
    SELECT
        MIN(sampled_at) AS t_epoch,
        AVG(flueF) AS flueF, AVG(sttF) AS sttF,
        AVG(tempF) AS tempF, AVG(humid) AS humid
    FROM bucketed
    GROUP BY bucket_epoch
    ORDER BY bucket_epoch ASC;
    """
    now = time.time()
    return _sql_rows(sql, (bucket_s, bucket_s, now - window_s, now))


# ──────────────────────────────────────────────────────────────────────────────
# App logic
# ──────────────────────────────────────────────────────────────────────────────
import plotly.io as pio

# Precompute colorway once (avoids template lookup on every tick)
_COLORWAY = pio.templates["plotly_dark"].layout.colorway or [
    "#636EFA", "#EF553B", "#00CC96", "#AB63FA"
]

_SERIES = ["flueF", "sttF", "tempF", "humid"]
_DISPLAY_NAMES = {"flueF": "Flue", "sttF": "STT", "tempF": "Room", "humid": "Humidity"}
_COLOR_MAP = {var: _COLORWAY[i % len(_COLORWAY)] for i, var in enumerate(_SERIES)}


def _rgba_from_hex(h: str, a: float) -> str:
    h = h.strip()
    if h.startswith("#") and len(h) == 7:
        r = int(h[1:3], 16); g = int(h[3:5], 16); b = int(h[5:7], 16)
        return f"rgba({r},{g},{b},{a})"
    if h.startswith("rgba("):
        base = h[:h.rfind(",")]
        return f"{base}, {a})"
    if h.startswith("rgb("):
        return h.replace("rgb(", "rgba(").replace(")", f", {a})")
    return f"rgba(255,255,255,{a})"


def update_graph(timeframe_minutes: int = 360, compact: bool = True) -> go.Figure:
    """Build chart figure, served from cache when inputs haven't changed."""
    global _graph_cache
    now = time.monotonic()
    cache_key = (timeframe_minutes, compact)

    if _graph_cache is not None:
        prev_key, prev_time, prev_fig = _graph_cache
        if prev_key == cache_key and (now - prev_time) < GRAPH_INTERVAL_S:
            return prev_fig

    fig = _build_figure(timeframe_minutes, compact)
    _graph_cache = (cache_key, now, fig)
    return fig


def _build_figure(timeframe_minutes: int, compact: bool) -> go.Figure:
    rows = get_downsampled(timeframe_minutes)

    if not rows:
        fig = go.Figure()
        fig.add_annotation(
            x=0.5, y=0.5, text="Waiting for data...", showarrow=False,
            font=dict(size=16), xref="paper", yref="paper"
        )
        fig.update_layout(template="plotly_dark",
                          margin=dict(l=8, r=8, t=8, b=8))
        return fig

    datetimes = [datetime.fromtimestamp(row["t_epoch"], timezone.utc) for row in rows]
    local_times = [
        timestamp.astimezone().strftime("%Y-%m-%d %H:%M:%S %Z") for timestamp in datetimes
    ]
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.10,
        specs=[[{}], [{"secondary_y": True}]],
    )

    for var in _SERIES:
        ambient = var in {"tempF", "humid"}
        unit = "% RH" if var == "humid" else "°F"
        fig.add_trace(go.Scatter(
            x=datetimes, y=[r[var] for r in rows],
            customdata=local_times,
            hovertemplate=f"%{{y}} {unit} (%{{customdata}})",
            mode="lines",
            name=_DISPLAY_NAMES[var],
            line=dict(color=_COLOR_MAP[var], width=2),
        ), row=2 if ambient else 1, col=1, secondary_y=(var == "humid"))

    fig.update_layout(
        template="plotly_dark",
        hovermode="x unified",
        hoverlabel=dict(font_size=10),
        uirevision="fixed",
        margin=dict(l=34, r=34, t=10, b=40) if compact else dict(l=52, r=50, t=16, b=48),
        legend=dict(orientation="h", x=0.5, xanchor="center", y=1.02, yanchor="bottom"),
    )
    fig.update_yaxes(title_text="Stove °F" if not compact else "°F", row=1, col=1)
    fig.update_yaxes(title_text="Room °F" if not compact else "°F", row=2, col=1, secondary_y=False)
    fig.update_yaxes(title_text="Humidity %" if not compact else "%", row=2, col=1,
                     secondary_y=True, showgrid=False)
    if compact:
        fig.update_xaxes(tickfont=dict(size=10), nticks=4, tickformat="%H:%M UTC", automargin=True)
        fig.update_yaxes(tickfont=dict(size=10), nticks=4, automargin=True)
    else:
        fig.update_xaxes(title_text="Date and time (UTC)", row=2, col=1)

    return fig


_STUCK_SENSOR_MAP = {
    "Flue (F)": "flueF",
    "STT (F)": "sttF",
}


def _stuck_sensors() -> set:
    """Sensors currently flagged frozen by the watchdog (for the ⚠ tile mark)."""
    try:
        with connect(DB_PATH) as conn:
            rows = conn.execute("SELECT sensor FROM sensor_status WHERE stuck = 1").fetchall()
        return {row[0] for row in rows}
    except Exception:
        return set()


def update_metrics(snapshot: Optional[MetricSnapshot] = None) -> list[dict]:
    """Return current values and rate/min rows without pandas."""
    snapshot = snapshot or get_metric_snapshot(DB_PATH, ensure_schema=False)
    rows = snapshot.rows
    stuck = _stuck_sensors()
    if stuck and rows:
        for label, sensor in _STUCK_SENSOR_MAP.items():
            value = rows[0].get(label)
            if sensor in stuck and isinstance(value, (int, float)):
                rows[0][label] = f"{value} ⚠"
    return [
        {key: ("Unavailable" if value is None else value) for key, value in row.items()}
        for row in rows
    ]


def sample_status_message(snapshot: MetricSnapshot) -> str:
    if snapshot.last_sample is None:
        return "Waiting for sensor readings."
    if not snapshot.fresh:
        return f"Sensor readings unavailable. Last sample {snapshot.last_sample}."
    unavailable = [name for label, name in (("Flue (F)", "Flue"), ("STT (F)", "Stove-top"))
                   if snapshot.rows[0][label] is None]
    if unavailable:
        return f"Collector is updating. {' and '.join(unavailable)} probe readings unavailable."
    return f"Last sample {int(snapshot.age_seconds)} seconds ago."


# ──────────────────────────────────────────────────────────────────────────────
# WebRTC camera pipeline
# ──────────────────────────────────────────────────────────────────────────────

class RelayVideoTrack(MediaStreamTrack):
    """Wake a relay waiting for camera packets when its source is stopped."""

    kind = "video"

    def __init__(self, source):
        super().__init__()
        self.source = source
        self.receiving_task = None

    async def recv(self):
        if self.readyState != "live":
            raise MediaStreamError
        self.receiving_task = asyncio.current_task()
        try:
            return await self.source.recv()
        except asyncio.CancelledError:
            if self.readyState == "ended":
                raise MediaStreamError from None
            raise
        finally:
            self.receiving_task = None

    def stop(self):
        super().stop()
        if self.receiving_task is not None:
            self.receiving_task.cancel()


def _stop_player_tracks(player):
    """Stop the underlying camera tracks and release the RTSP connection."""
    track = getattr(player, "video", None)
    if track is not None:
        try:
            track.stop()
        except Exception:
            pass
    audio = getattr(player, "audio", None)
    if audio is not None:
        try:
            audio.stop()
        except Exception:
            pass


def _ensure_webrtc_running():
    """Start the asyncio loop once. Peer and player state stays on that loop."""
    global _webrtc_loop, _webrtc_thread

    with _webrtc_lock:
        if _webrtc_loop is not None:
            return
        loop = _webrtc_loop = asyncio.new_event_loop()
        loop.call_soon(_start_supervisors)
        _webrtc_thread = threading.Thread(target=loop.run_forever, daemon=True)
        _webrtc_thread.start()


def _init_player_if_missing():
    global _webrtc_player, _webrtc_relay, _webrtc_video
    if _webrtc_player is None:
        _webrtc_player = MediaPlayer(RTSP_URL, decode=False, timeout=(5, 5))
    if _webrtc_relay is None:
        _webrtc_relay = MediaRelay()
    if _webrtc_video is None and _webrtc_player.video is not None:
        _webrtc_video = RelayVideoTrack(_webrtc_player.video)


def _release_player():
    global _webrtc_player, _webrtc_relay, _webrtc_video

    receiving_task = None
    if _webrtc_video is not None:
        receiving_task = _webrtc_video.receiving_task
        _webrtc_video.stop()
    _stop_player_tracks(_webrtc_player)
    _webrtc_player = None
    _webrtc_relay = None
    _webrtc_video = None
    return receiving_task


def _cancel_pending_stop():
    global _idle_stop_timer
    if _idle_stop_timer is not None:
        _idle_stop_timer.cancel()
        _idle_stop_timer = None


def _schedule_stop_if_idle():
    global _idle_stop_timer
    _cancel_pending_stop()

    def stop_if_idle():
        _cancel_pending_stop()
        if not _active_peer_connections:
            _release_player()

    _idle_stop_timer = asyncio.get_running_loop().call_later(IDLE_GRACE_S, stop_if_idle)


async def _close_peer(pc):
    """Unregister before closing so subsequent state events cannot close it twice."""
    if pc not in _active_peer_connections:
        return
    _active_peer_connections.remove(pc)
    _pc_started.pop(id(pc), None)
    for pc_id, (pending_peer, _) in list(_pending_peer_connections.items()):
        if pending_peer is pc:
            del _pending_peer_connections[pc_id]
    if not _active_peer_connections:
        _schedule_stop_if_idle()
    try:
        await pc.close()
    except Exception as exc:
        print(f"WEBRTC: peer cleanup failed: {type(exc).__name__}", flush=True)


def _teardown_webrtc():
    """Stop the camera and supervisors before closing the WebRTC event loop."""
    global _webrtc_loop, _webrtc_thread

    async def shutdown():
        for task in _webrtc_supervisors:
            task.cancel()
        await asyncio.gather(*_webrtc_supervisors, return_exceptions=True)
        _webrtc_supervisors.clear()
        for pc in list(_active_peer_connections):
            await _close_peer(pc)
        _cancel_pending_stop()
        receiving_task = _release_player()
        if receiving_task is not None:
            await receiving_task

    with _webrtc_lock:
        loop, thread = _webrtc_loop, _webrtc_thread
        if loop is None:
            return
        try:
            asyncio.run_coroutine_threadsafe(shutdown(), loop).result(timeout=8)
        finally:
            loop.call_soon_threadsafe(loop.stop)
            thread.join(timeout=2)
            if not thread.is_alive():
                loop.close()
                _webrtc_loop = _webrtc_thread = None


# ──────────────────────────────────────────────────────────────────────────────
# WebRTC supervisors (camera self-heal + stale-connection cleanup)
# ──────────────────────────────────────────────────────────────────────────────

def _start_supervisors():
    """Track the camera-health and stale-peer tasks so shutdown can await them."""
    _webrtc_supervisors.extend((
        asyncio.create_task(_monitor_player_health()),
        asyncio.create_task(_sweep_stale_peers()),
    ))


async def _restart_player():
    """Close existing peers and reopen the camera for reconnecting browsers."""
    global _camera_restarting
    _camera_restarting = True
    try:
        for pc in list(_active_peer_connections):
            await _close_peer(pc)
        _release_player()
        _init_player_if_missing()
    except Exception as exc:
        print(f"WEBRTC: player restart failed: {type(exc).__name__}", flush=True)
    finally:
        _camera_restarting = False


async def _monitor_player_health():
    """Periodically verify the camera is producing frames and restart the
    pipeline in-place if it has stalled."""
    misses = 0
    while True:
        await asyncio.sleep(HEALTH_CHECK_INTERVAL_S)
        if not _active_peer_connections:
            misses = 0
            continue
        player = _webrtc_player
        relay = _webrtc_relay
        video = _webrtc_video
        if player is None or relay is None or video is None:
            misses += 1
            if misses >= HEALTH_MAX_MISSES:
                print("WEBRTC: camera pipeline unavailable; restarting player", flush=True)
                await _restart_player()
                misses = 0
            continue
        probe = None
        try:
            probe = relay.subscribe(video)
            await asyncio.wait_for(probe.recv(), timeout=HEALTH_RECV_TIMEOUT_S)
            misses = 0
        except Exception:
            misses += 1
        finally:
            if probe is not None:
                try:
                    probe.stop()
                except Exception:
                    pass
        if player is not _webrtc_player or not _active_peer_connections:
            misses = 0
            continue
        if misses >= HEALTH_MAX_MISSES:
            print("WEBRTC: camera pipeline stalled; restarting player", flush=True)
            await _restart_player()
            misses = 0


async def _sweep_stale_peers():
    """Close orphaned / half-open peer connections (hanging-chad guard).

    Handles two leaks: offered PCs the browser never answered, and active PCs
    stuck in new/connecting that can never reach a usable state on their own.
    """
    while True:
        await asyncio.sleep(SWEEP_INTERVAL_S)
        now = time.monotonic()
        for pc_id, (pc, offered_at) in list(_pending_peer_connections.items()):
            if pc_id in _pending_peer_connections and now - offered_at > PENDING_PEER_TTL_S:
                await _close_peer(pc)
        for pc in list(_active_peer_connections):
            started = _pc_started.get(id(pc))
            if (started is not None and pc.connectionState in ("new", "connecting")
                    and now - started > STUCK_PEER_TTL_S):
                await _close_peer(pc)


# ──────────────────────────────────────────────────────────────────────────────
# Dash App & WebRTC signaling
# ──────────────────────────────────────────────────────────────────────────────

app = Dash(__name__, title="Wood Stove Monitor", update_title=None,
           suppress_callback_exceptions=True)
server = app.server  # <-- get the Flask app from Dash


@server.before_request
def protect_dashboard():
    if not DASHBOARD_PASSWORD:
        return None
    # The bundled systemd liveness probe accesses the dashboard over loopback.
    if request.path == "/_healthz" and request.remote_addr in {"127.0.0.1", "::1"}:
        return None
    auth = request.authorization
    if auth is not None and auth.type == "basic":
        username_ok = hmac.compare_digest((auth.username or "").encode(), DASHBOARD_USERNAME.encode())
        password_ok = hmac.compare_digest((auth.password or "").encode(), DASHBOARD_PASSWORD.encode())
        if username_ok and password_ok:
            return None
    return Response("Dashboard login required", status=401,
                    headers={"WWW-Authenticate": 'Basic realm="Wood Stove Monitor", charset="UTF-8"'})


def _take_offer_slot(address: str) -> bool:
    now = time.monotonic()
    with _offer_limit_lock:
        while _offer_attempts and now - _offer_attempts[0][0] >= OFFER_WINDOW_S:
            _offer_attempts.popleft()
        if (len(_offer_attempts) >= OFFER_LIMIT_TOTAL
                or sum(peer == address for _, peer in _offer_attempts) >= OFFER_LIMIT_PER_IP):
            return False
        _offer_attempts.append((now, address))
        return True


@server.route("/webrtc/offer", methods=["POST", "GET"])
def webrtc_offer():
    """Create a PC with a video track and return an SDP offer."""
    if request.method != "POST":
        # Dash's catch-all otherwise serves HTML to old GET callers.
        return {"error": "Use POST to request a WebRTC offer"}, 405, {"Allow": "POST"}
    if not CAMERA_ENABLED:
        return Response("Camera unavailable", status=503, mimetype="text/plain")
    if not _take_offer_slot(request.remote_addr or ""):
        return {"error": "Too many camera offers"}, 429, {"Retry-After": str(OFFER_WINDOW_S)}

    try:
        _ensure_webrtc_running()
    except Exception as exc:
        print(f"WEBRTC: camera startup failed: {type(exc).__name__}", flush=True)
        return Response("Camera connection failed", status=503, mimetype="text/plain")

    async def _handle():
        if _camera_restarting:
            return "Camera is reconnecting"
        if len(_active_peer_connections) >= MAX_WEBRTC_PEERS:
            return "Camera viewer limit reached"
        pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        _active_peer_connections.add(pc)
        _pc_started[id(pc)] = time.monotonic()
        _cancel_pending_stop()

        @pc.on("connectionstatechange")
        async def on_connectionstatechange():
            if pc.connectionState in ("failed", "closed", "disconnected"):
                await _close_peer(pc)

        try:
            _init_player_if_missing()
            if _webrtc_video is None:
                raise RuntimeError("Camera source has no video")
            track = _webrtc_relay.subscribe(_webrtc_video)
            transceiver = pc.addTransceiver(track, direction="sendonly")
            # The relay passes through H.264 packets from the camera.
            transceiver.setCodecPreferences([
                codec for codec in RTCRtpSender.getCapabilities("video").codecs
                if codec.mimeType in {"video/H264", "video/rtx"}
            ])
            await pc.setLocalDescription(await pc.createOffer())

            if pc not in _active_peer_connections:
                raise RuntimeError("Camera peer closed before offer was ready")
            pc_id = uuid.uuid4().hex
            _pending_peer_connections[pc_id] = (pc, time.monotonic())
            return {
                "sdp": pc.localDescription.sdp,
                "type": pc.localDescription.type,
                "pc_id": pc_id,
            }
        except (Exception, asyncio.CancelledError):
            await _close_peer(pc)
            raise

    future = None
    try:
        future = asyncio.run_coroutine_threadsafe(_handle(), _webrtc_loop)
        result = future.result(timeout=15)
    except Exception as exc:
        if future is not None:
            future.cancel()
        print(f"WEBRTC: offer failed: {type(exc).__name__}", flush=True)
        return Response(
            json.dumps({"error": "WebRTC offer failed"}),
            status=500,
            mimetype="application/json",
        )

    if isinstance(result, str):
        return {"error": result}, 503, {"Retry-After": "10"}

    return Response(
        json.dumps(result),
        mimetype="application/json",
        headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
    )


@server.route("/webrtc/answer", methods=["POST"])
def webrtc_answer():
    """Receive the browser's SDP answer to complete signaling."""
    request.max_content_length = 65536
    try:
        params = request.get_json(silent=True)
    except RequestEntityTooLarge:
        return {"error": "WebRTC answer is too large"}, 413
    if (
        not isinstance(params, dict)
        or params.get("type") != "answer"
        or not isinstance(params.get("sdp"), str)
        or not isinstance(params.get("pc_id"), str)
        or not params["sdp"].strip()
    ):
        return Response(
            json.dumps({"error": "Invalid WebRTC answer"}),
            status=400,
            mimetype="application/json",
        )
    answer = RTCSessionDescription(sdp=params["sdp"], type="answer")
    pc_id = params["pc_id"]

    async def _handle():
        entry = _pending_peer_connections.pop(pc_id, None)
        if entry is None:
            return False
        pc = entry[0]
        try:
            await pc.setRemoteDescription(answer)
        except (Exception, asyncio.CancelledError):
            await _close_peer(pc)
            raise
        return True

    if _webrtc_loop is None:
        return Response(json.dumps({"error": "Unknown PC"}), status=404, mimetype="application/json")
    future = None
    try:
        future = asyncio.run_coroutine_threadsafe(_handle(), _webrtc_loop)
        applied = future.result(timeout=5)
    except Exception as exc:
        if future is not None:
            future.cancel()
        print(f"WEBRTC: answer failed: {type(exc).__name__}", flush=True)
        return Response(
            json.dumps({"error": "WebRTC answer failed"}),
            status=500,
            mimetype="application/json",
        )

    if not applied:
        return Response(json.dumps({"error": "Unknown PC"}), status=404, mimetype="application/json")

    return Response(
        json.dumps({"ok": True}),
        mimetype="application/json",
    )


@server.route("/_healthz", methods=["GET"])
def healthz():
    """Liveness probe for the external watchdog.

    Returns 200 while Flask can serve requests at all; the state payload is
    for humans/forensics, not gating.
    """
    return Response(
        json.dumps({
            "status": "ok",
            "webrtc_player": _webrtc_player is not None,
            "webrtc_loop_alive": bool(_webrtc_loop is not None and _webrtc_loop.is_running()),
            "viewers": len(_active_peer_connections),
            "active_peers": len(_active_peer_connections),
        }),
        mimetype="application/json",
    )


@server.route("/_readyz", methods=["GET"])
def readyz():
    """Report whether the collector has written a recent sample."""
    try:
        snapshot = get_metric_snapshot(DB_PATH, ensure_schema=False)
    except sqlite3.Error:
        return {"status": "unavailable"}, 503
    probe_status = {
        "flue": "available" if snapshot.fresh and snapshot.rows[0]["Flue (F)"] is not None else "unavailable",
        "stove_top": "available" if snapshot.fresh and snapshot.rows[0]["STT (F)"] is not None else "unavailable",
    }
    return {
        "status": "fresh" if snapshot.fresh else "stale",
        "last_sample": snapshot.last_sample,
        "age_seconds": snapshot.age_seconds,
        "probes": probe_status,
        "probe_status": "healthy" if all(status == "available" for status in probe_status.values()) else "degraded",
    }, 200 if snapshot.fresh else 503


# ──────────────────────────────────────────────────────────────────────────────
# Dash App
# ──────────────────────────────────────────────────────────────────────────────

app.layout = dmc.MantineProvider(
    theme={"colorScheme": "dark"},
    withGlobalStyles=True,
    withNormalizeCSS=True,
    children=[
        dmc.Container(
            fluid=True,
            style={"minHeight": "100vh"},
            children=[
                dmc.Title("Wood Stove Monitor", color="white", size="h2", align="center"),
                dmc.Grid(
                    [
                        dmc.Col(
                            [
                                html.Div(
                                    id="sample-status",
                                    role="status",
                                    style={"textAlign": "center", "fontSize": "13px", "padding": "4px"},
                                ),
                                dash_table.DataTable(
                                    id="metrics",
                                    tooltip_header={
                                        "Flue (F)": "Telegram high alert at 425°F. Red at 450°F.",
                                    },
                                    data=update_metrics(),
                                    page_size=6,

                                    # NEW: make the table fill its container and not overflow horizontally
                                    fill_width=True,
                                    style_table={"width": "100%", "minWidth": "0", "overflowX": "hidden"},

                                    # NEW: fixed layout with ellipsis so long text/numbers don't push width
                                    css=[
                                        {"selector": "table", "rule": "table-layout: fixed; width: 100%;"},
                                        {"selector": ".dash-cell div.dash-cell-value", "rule": "white-space: nowrap; overflow: hidden; text-overflow: ellipsis;"},
                                    ],

                                    # Shrink padding/fonts + allow wrapping in headers
                                    style_cell={
                                        "textAlign": "center",   # keep your alignment style key consistent with your app
                                        "padding": "4px 6px",
                                        "fontSize": 12,
                                        "minWidth": "0px",
                                    },
                                    style_header={
                                        "backgroundColor": "rgb(15, 15, 15)",
                                        "color": "white",
                                        "whiteSpace": "normal",
                                        "height": "auto",
                                        "width": "auto",
                                        "fontWeight": "bold",
                                        "fontSize": 12,          # smaller header on mobile too
                                        "padding": "4px 6px",
                                    },

                                    # NEW: tighten specific columns so five columns fit on small screens
                                    style_cell_conditional=[
                                        # Data-Type gets a bit more room but can wrap/ellipsis
                                        {"if": {"column_id": "Data-Type"}, "minWidth": "80px", "width": "90px", "maxWidth": "140px", "whiteSpace": "normal"},
                                        # Numeric columns: narrow
                                        {"if": {"column_id": "Flue (F)"},     "minWidth": "56px", "width": "1%", "maxWidth": "80px"},
                                        {"if": {"column_id": "STT (F)"},      "minWidth": "56px", "width": "1%", "maxWidth": "80px"},
                                        {"if": {"column_id": "Room (F)"},     "minWidth": "56px", "width": "1%", "maxWidth": "80px"},
                                        {"if": {"column_id": "Humidity (%)"}, "minWidth": "56px", "width": "1%", "maxWidth": "80px"},
                                    ],

                                    # keep your existing style_data/style_data_conditional below …
                                    style_data={"backgroundColor": "rgb(30, 30, 30)", "color": "white"},
                                    style_data_conditional=[
                                        # Data-Type column header styling
                                        {
                                            "if": {"column_id": "Data-Type"},
                                            "backgroundColor": "rgb(15, 15, 15)",
                                            "color": "white",
                                            "fontWeight": "bold",
                                        },
                                        # Humidity thresholds
                                        {
                                            "if": {
                                                "filter_query": "{Humidity (%)} >= 50",
                                                "column_id": "Humidity (%)",
                                                "row_index": 0,
                                            },
                                            "backgroundColor": "dodgerblue",
                                            "color": "white",
                                        },
                                        {
                                            "if": {
                                                "filter_query": "{Humidity (%)} <= 20",
                                                "column_id": "Humidity (%)",
                                                "row_index": 0,
                                            },
                                            "backgroundColor": "tomato",
                                            "color": "white",
                                        },
                                        {
                                            "if": {
                                                "filter_query": "{Humidity (%)} > 20 && {Humidity (%)} < 50",
                                                "column_id": "Humidity (%)",
                                                "row_index": 0,
                                            },
                                            "backgroundColor": "rgb(30, 30, 30)",
                                            "color": "white",
                                        },
                                        {
                                            "if": {
                                                "filter_query": "{Humidity (%)} >= 1 || {Humidity (%)} <= -1",
                                                "column_id": "Humidity (%)",
                                                "row_index": 1,
                                            },
                                            "backgroundColor": "tomato",
                                            "color": "white",
                                        },
                                        {
                                            "if": {
                                                "filter_query": "{Humidity (%)} > -1 && {Humidity (%)} < 1",
                                                "column_id": "Humidity (%)",
                                                "row_index": 1,
                                            },
                                            "backgroundColor": "rgb(30, 30, 30)",
                                            "color": "white",
                                        },
                                        # Flue thresholds
                                        {
                                            "if": {
                                                "filter_query": "{Flue (F)} >= 450",
                                                "column_id": "Flue (F)",
                                                "row_index": 0,
                                            },
                                            "backgroundColor": "tomato",
                                            "color": "white",
                                        },
                                        {
                                            "if": {
                                                "filter_query": "{Flue (F)} <= 250",
                                                "column_id": "Flue (F)",
                                                "row_index": 0,
                                            },
                                            "backgroundColor": "dodgerblue",
                                            "color": "white",
                                        },
                                        {
                                            "if": {
                                                "filter_query": "{Flue (F)} > 250 && {Flue (F)} < 450",
                                                "column_id": "Flue (F)",
                                                "row_index": 0,
                                            },
                                            "backgroundColor": "rgb(30, 30, 30)",
                                            "color": "white",
                                        },
                                        {
                                            "if": {
                                                "filter_query": "{Flue (F)} >= 25 || {Flue (F)} <= -25",
                                                "column_id": "Flue (F)",
                                                "row_index": 1,
                                            },
                                            "backgroundColor": "tomato",
                                            "color": "white",
                                        },
                                        {
                                            "if": {
                                                "filter_query": "{Flue (F)} > -25 && {Flue (F)} < 25",
                                                "column_id": "Flue (F)",
                                                "row_index": 1,
                                            },
                                            "backgroundColor": "rgb(30, 30, 30)",
                                            "color": "white",
                                        },
                                        # STT thresholds
                                        {
                                            "if": {
                                                "filter_query": "{STT (F)} >= 675",
                                                "column_id": "STT (F)",
                                                "row_index": 0,
                                            },
                                            "backgroundColor": "tomato",
                                            "color": "white",
                                        },
                                        {
                                            "if": {
                                                "filter_query": "{STT (F)} <= 300",
                                                "column_id": "STT (F)",
                                                "row_index": 0,
                                            },
                                            "backgroundColor": "dodgerblue",
                                            "color": "white",
                                        },
                                        {
                                            "if": {
                                                "filter_query": "{STT (F)} > 300 && {STT (F)} < 675",
                                                "column_id": "STT (F)",
                                                "row_index": 0,
                                            },
                                            "backgroundColor": "rgb(30, 30, 30)",
                                            "color": "white",
                                        },
                                        {
                                            "if": {
                                                "filter_query": "{STT (F)} >= 25 || {STT (F)} <= -25",
                                                "column_id": "STT (F)",
                                                "row_index": 1,
                                            },
                                            "backgroundColor": "tomato",
                                            "color": "white",
                                        },
                                        {
                                            "if": {
                                                "filter_query": "{STT (F)} > -25 && {STT (F)} < 25",
                                                "column_id": "STT (F)",
                                                "row_index": 1,
                                            },
                                            "backgroundColor": "rgb(30, 30, 30)",
                                            "color": "white",
                                        },
                                        # Room thresholds
                                        {
                                            "if": {
                                                "filter_query": "{Room (F)} >= 90",
                                                "column_id": "Room (F)",
                                                "row_index": 0,
                                            },
                                            "backgroundColor": "tomato",
                                            "color": "white",
                                        },
                                        {
                                            "if": {
                                                "filter_query": "{Room (F)} <= 66",
                                                "column_id": "Room (F)",
                                                "row_index": 0,
                                            },
                                            "backgroundColor": "dodgerblue",
                                            "color": "white",
                                        },
                                        {
                                            "if": {
                                                "filter_query": "{Room (F)} > 66 && {Room (F)} < 90",
                                                "column_id": "Room (F)",
                                                "row_index": 0,
                                            },
                                            "backgroundColor": "rgb(30, 30, 30)",
                                            "color": "white",
                                        },
                                        {
                                            "if": {
                                                "filter_query": "{Room (F)} >= 1 || {Room (F)} <= -1",
                                                "column_id": "Room (F)",
                                                "row_index": 1,
                                            },
                                            "backgroundColor": "tomato",
                                            "color": "white",
                                        },
                                        {
                                            "if": {
                                                "filter_query": "{Room (F)} > -1 && {Room (F)} < 1",
                                                "column_id": "Room (F)",
                                                "row_index": 1,
                                            },
                                            "backgroundColor": "rgb(30, 30, 30)",
                                            "color": "white",
                                        },
                                    ],
                                )
                            ],
                            span=12,
                        ),
                        
                        # --- Controls row (full width, optional) ---
                        # GRAPH column
                        dmc.Col(
                            [
                                # centered control with fixed height + bottom gap
                                html.Div(
                                    dmc.Select(
                                        id="timeframe-dropdown",
                                        data=[
                                            {"label": "Last 15 minutes", "value": 15},
                                            {"label": "Last 30 minutes", "value": 30},
                                            {"label": "Last 1 hour", "value": 60},
                                            {"label": "Last 3 hours", "value": 180},
                                            {"label": "Last 6 hours", "value": 360},
                                            {"label": "Last 12 hours", "value": 720},
                                            {"label": "Last 24 hours", "value": 1440},
                                        ],
                                        value=360,
                                        label="Select Timeframe",
                                        style={"width": 250, "color": "white"},
                                        sx={
                                                "label": {"color": "white"},
                                                "input": {"color": "white"},
                                                ".mantine-Select-item": {"color": "white"},
                                            },
                                    ),
                                    style={
                                        "display": "flex",
                                        "justifyContent": "center",
                                        "alignItems": "center",
                                        "height": "56px",        # control height
                                        "marginBottom": "12px",  # gap above graph border
                                    },
                                ),

                                # 4:3 graph box with border; graph fills it
                                html.Div(
                                    style={
                                        "position": "relative",
                                        "width": "100%",
                                        "minHeight": "350px",
                                        "aspectRatio": "16/9",
                                        "boxSizing": "border-box",
                                        "border": "1px solid white",
                                    },
                                    children=dcc.Graph(
                                        id="graph",
                                        figure=update_graph(compact=True),
                                        config={"responsive": True, "displayModeBar": False},
                                        style={"position": "absolute", "inset": 0, "height": "100%", "width": "100%"},
                                    ),
                                ),
                            ],
                            span=12, md=6,
                        ),

                        # VIDEO column
                        dmc.Col(
                            [
                                # empty spacer that matches the dropdown box so the media boxes align
                                html.Div(
                                        html.H4(
                                            "Live Stove Feed",
                                            style={"margin": 0, "color": "white", "textAlign": "center"},
                                        ),
                                        style={
                                            "display": "flex",
                                            "justifyContent": "center",
                                            "alignItems": "center",
                                            "height": "56px",        # ← match the dropdown wrapper height
                                            "marginBottom": "12px",  # ← same gap as graph
                                        },
                                ),

                                html.Div(
                                    style={
                                        "position": "relative",
                                        "width": "100%",
                                        "aspectRatio": "16/9",
                                        "boxSizing": "border-box",
                                        "border": "1px solid white",
                                        "overflow": "hidden",
                                    },
                                    children=html.Video(
                                        id="video",
                                        muted=True,
                                        controls=False,
                                        draggable=False,
                                        style={"position": "absolute", "inset": 0, "width": "100%", "height": "100%", "objectFit": "contain"},
                                    ),
                                ),
                                html.Div(
                                    [
                                        html.Span("Connecting to camera…", id="camera-status", role="status"),
                                        html.Button(
                                            "Play",
                                            id="camera-play",
                                            type="button",
                                            hidden=True,
                                            style={"padding": "6px 14px", "cursor": "pointer"},
                                        ),
                                    ],
                                    style={
                                        "display": "flex",
                                        "alignItems": "center",
                                        "justifyContent": "center",
                                        "minHeight": "36px",
                                        "gap": "8px",
                                        "color": "white",
                                        "fontSize": "12px",
                                    },
                                ),
                                html.Div(
                                    [
                                        dmc.Button(
                                            "Send Test Alert",
                                            id="test-alert-button",
                                            size="xs",
                                            variant="outline",
                                            style={"marginRight": "8px"},
                                        ),
                                        html.Span(id="test-alert-status", style={"fontSize": "12px"}),
                                    ],
                                    style={
                                        "display": "flex",
                                        "alignItems": "center",
                                        "justifyContent": "center",
                                        "marginTop": "8px",
                                    },
                                ),
                                html.Div(
                                    "Last automatic Telegram: never",
                                    id="last-tg-readout",
                                    style={"color": "white", "fontSize": "12px", "textAlign": "center", "marginTop": "2px"},
                                ),
                            ],
                            span=12, md=6,
                        ),

                    ],
                    justify="center",
                    align="stretch",
                ),
               # Interval is set dynamically from settings via callback below
                dcc.Interval(
                    id="interval-component",
                    interval=int(_get_settings_raw()[0] * 1000),
                    n_intervals=0,
                ),
                dcc.Interval(
                    id="graph-interval",
                    interval=GRAPH_INTERVAL_S * 1000,
                    n_intervals=0,
                ),
                dcc.Store(id="ui-flags", data={"compact": False}, storage_type="memory"),
                dcc.Interval(id="ui-detect", interval=300, n_intervals=0, max_intervals=1),
            ],
        ),
        
    ],
)


def main():
    try:
        app.run(host=DASHBOARD_BIND, port=DASHBOARD_PORT, debug=False)
    finally:
        # Ensure clean shutdown
        _teardown_webrtc()


# ──────────────────────────────────────────────────────────────────────────────
# Callbacks
# ──────────────────────────────────────────────────────────────────────────────

app.clientside_callback(
    ClientsideFunction(namespace="ui", function_name="detectCompact"),
    Output("ui-flags", "data"),
    Input("ui-detect", "n_intervals"),
)


@app.callback(
    Output("metrics", "columns"),
    Input("ui-flags", "data"),
)
def metrics_columns(ui_flags):
    compact = bool(ui_flags and ui_flags.get("compact"))
    if compact:
        # Short, mobile-friendly header labels (ids stay the same)
        return [
            {"name": "Data",     "id": "Data-Type"},
            {"name": "Flue", "id": "Flue (F)"},
            {"name": "STT",  "id": "STT (F)"},
            {"name": "Room", "id": "Room (F)"},
            {"name": "Humid", "id": "Humidity (%)"},
        ]
    # Desktop / default labels
    return [
        {"name": "Data-Type",    "id": "Data-Type"},
        {"name": "Flue (F)",     "id": "Flue (F)"},
        {"name": "STT (F)",      "id": "STT (F)"},
        {"name": "Room (F)",     "id": "Room (F)"},
        {"name": "Humidity (%)", "id": "Humidity (%)"},
    ]


@app.callback(
    Output("graph", "figure"),
    Input("graph-interval", "n_intervals"),
    Input("timeframe-dropdown", "value"),
    Input("ui-flags", "data"),
)
def refresh_graph(_n, timeframe_minutes, ui_flags):
    compact = bool(ui_flags.get("compact")) if ui_flags else True
    return update_graph(timeframe_minutes, compact=compact)


@app.callback(
    Output("metrics", "data"),
    Output("sample-status", "children"),
    Input("interval-component", "n_intervals"),
    Input("ui-flags", "data"),
)
def refresh_metrics(_n, ui_flags):
    try:
        snapshot = get_metric_snapshot(DB_PATH, ensure_schema=False)
    except sqlite3.Error:
        return [], html.Strong("Sensor readings unavailable. Could not read the database.")
    rows = update_metrics(snapshot)
    compact = bool(ui_flags and ui_flags.get("compact"))

    if compact:
        # Short mobile-friendly labels for the first column
        label_map = {
            "Current Values": "Live",
            "Rate/minute": "Δ/min",   # or "Rate/min"
        }
        for r in rows:
            if "Data-Type" in r:
                r["Data-Type"] = label_map.get(r["Data-Type"], r["Data-Type"])
    else:
        # Ensure desktop labels are restored (especially after rotate)
        label_map = {
            "Live": "Current Values",
            "Δ/min": "Rate/minute",
        }
        for r in rows:
            if "Data-Type" in r:
                r["Data-Type"] = label_map.get(r["Data-Type"], r["Data-Type"])

    message = sample_status_message(snapshot)
    probe_missing = any(snapshot.rows[0][label] is None for label in ("Flue (F)", "STT (F)"))
    return rows, html.Strong(message, style={"color": "tomato"}) if probe_missing else message


@app.callback(Output("interval-component", "interval"), Input("interval-component", "n_intervals"))
def refresh_interval(_n):
    """
    Re-read settings periodically so changes on-disk (sample period)
    propagate without restarting the app.
    """
    sample_period_s, _ = get_settings_cached()
    return max(1000, int(sample_period_s * 1000))


@app.callback(
    Output("test-alert-status", "children"),
    Input("test-alert-button", "n_clicks"),
    prevent_initial_call=True,
)
def send_test_alert(_n_clicks) -> html.Span:
    """Send a verification message through the live Telegram pipeline."""
    global _next_test_alert
    if not _test_alert_lock.acquire(blocking=False):
        return html.Span("A test alert is already in progress.")
    try:
        now = time.monotonic()
        if now < _next_test_alert:
            return html.Span("Please wait before sending another test alert.")
        _next_test_alert = now + 30
        ts = time.strftime("%H:%M:%S")
        try:
            ok = send_message("Test alert from Wood Stove Monitor — Telegram pipeline OK.")
        except Exception:
            ok = False
    finally:
        _test_alert_lock.release()
    if ok:
        record_telegram_delivery(DB_PATH, "test")
        return html.Span(
            f"Sent at {ts} — check your Telegram",
            style={"color": "lime", "fontSize": "12px"},
        )
    return html.Span(
        f"Send failed at {ts} — check token / chat ID / network",
        style={"color": "tomato", "fontSize": "12px"},
    )


@app.callback(Output("last-tg-readout", "children"), Input("interval-component", "n_intervals"))
def last_telegram_sent(_n) -> html.Span:
    """Show Telegram acceptance for automatic and test messages."""
    def format_time(epoch: float) -> str:
        return datetime.fromtimestamp(epoch).astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")

    automatic = "never"
    test = "never"
    pending_msg = "Pending stove alerts: none"
    try:
        with connect(DB_PATH) as conn:
            row = conn.execute(
                "SELECT category, sent_at FROM telegram_delivery WHERE category <> 'test' "
                "ORDER BY sent_at DESC LIMIT 1"
            ).fetchone()
            if row:
                automatic = f"{format_time(row[1])} ({row[0]})"
            else:
                legacy = conn.execute("SELECT emailtimelastsent FROM watchDog LIMIT 1").fetchone()
                if legacy and legacy[0]:
                    automatic = f"{legacy[0]} (threshold)"
            last_test = conn.execute("SELECT sent_at FROM telegram_delivery WHERE category = 'test'").fetchone()
            if last_test:
                test = format_time(last_test[0])
            pending = conn.execute(
                "SELECT COUNT(*), MIN(observed_at) FROM threshold_pending "
                "WHERE rule GLOB 'flue_*' OR rule GLOB 'stove_*'"
            ).fetchone()
            if pending[0]:
                pending_msg = f"Pending stove alerts: {pending[0]} (oldest {format_time(pending[1])})"
    except sqlite3.Error:
        return html.Span("Telegram delivery history unavailable")
    return html.Span([f"Last automatic Telegram: {automatic}", html.Br(),
                      f"Last test Telegram: {test}", html.Br(), pending_msg])


def _shutdown(*_args):
    """Handle SIGINT/SIGTERM: tear down WebRTC and exit cleanly."""
    try:
        _teardown_webrtc()
    except Exception:
        pass
    sys.exit(0)

# Register handlers
signal.signal(signal.SIGINT, _shutdown)
signal.signal(signal.SIGTERM, _shutdown)
    

# ──────────────────────────────────────────────────────────────────────────────
# Entrypoint
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()
