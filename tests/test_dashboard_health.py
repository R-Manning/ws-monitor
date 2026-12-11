import base64
import importlib.util
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from database import connect, initialize, insert_sample


@pytest.fixture
def dashboard(tmp_path):
    pytest.importorskip("aiortc")
    pytest.importorskip("dash")
    pytest.importorskip("dash_mantine_components")
    spec = importlib.util.spec_from_file_location("dashboard_health_test", Path(__file__).resolve().parents[1] / "src/dashwebapp.py")
    module = importlib.util.module_from_spec(spec)
    with patch.dict(os.environ, WSM_DB_PATH=str(tmp_path / "samples.db")), \
            patch("signal.signal"):
        spec.loader.exec_module(module)
    with patch.object(module, "DASHBOARD_PASSWORD", ""):
        yield module


def test_dashboard_marks_stale_values_and_recovers_on_the_next_sample(dashboard):
    with connect(dashboard.DB_PATH) as conn:
        initialize(conn)
        insert_sample(conn, {"sttF": 700}, "2020-01-01 00:00:00")
    with dashboard.server.test_client() as client:
        assert client.get("/_healthz").status_code == 200
        assert client.get("/_readyz").status_code == 503
        rows, warning = dashboard.refresh_metrics(0, None)
        assert rows[0]["STT (F)"] == "Unavailable"
        assert "Last sample 2020-01-01" in warning.children
        with connect(dashboard.DB_PATH) as conn:
            insert_sample(conn, {"flueF": 300, "sttF": 500})
        assert client.get("/_readyz").status_code == 200
        rows, status = dashboard.refresh_metrics(1, None)
        assert rows[0]["STT (F)"] == 500.0
        assert status.startswith("Last sample ")


def test_optional_login_covers_dashboard_and_signaling(dashboard):
    dashboard.DASHBOARD_USERNAME = "review"
    dashboard.DASHBOARD_PASSWORD = "test-password"
    header = "Basic " + base64.b64encode(b"review:test-password").decode()
    with dashboard.server.test_client() as client:
        for path in ("/", "/_readyz"):
            assert client.get(path).status_code == 401
        assert client.post("/webrtc/offer").status_code == 401
        assert client.post("/webrtc/answer").status_code == 401
        assert client.get("/", headers={"Authorization": header}).status_code == 200
        assert client.get("/_healthz").status_code == 200
        assert client.get("/_healthz", environ_overrides={"REMOTE_ADDR": "192.0.2.1"}).status_code == 401


def test_graph_orders_the_repeated_hour_by_absolute_time(dashboard):
    with connect(dashboard.DB_PATH) as conn:
        insert_sample(conn, {"sttF": 500}, "2026-11-01T01:59:55-04:00")
        insert_sample(conn, {"sttF": 550}, "2026-11-01T01:00:05-05:00")
    now = datetime(2026, 11, 1, 6, 0, 10, tzinfo=timezone.utc).timestamp()
    with patch.object(dashboard.time, "time", return_value=now):
        chart = dashboard._build_figure(15, compact=True)
    assert list(chart.data[1].x) == [
        datetime(2026, 11, 1, 5, 59, 55, tzinfo=timezone.utc),
        datetime(2026, 11, 1, 6, 0, 5, tzinfo=timezone.utc),
    ]
    assert list(chart.data[1].y) == [500, 550]


def test_webrtc_offer_rate_limit_runs_before_camera_allocation(dashboard):
    dashboard.CAMERA_ENABLED = True
    client = dashboard.server.test_client()
    assert client.get("/webrtc/offer").status_code == 405
    with patch.object(dashboard, "_ensure_webrtc_running", side_effect=RuntimeError) as startup:
        for _ in range(dashboard.OFFER_LIMIT_PER_IP):
            assert client.post("/webrtc/offer").status_code == 503
        assert client.post("/webrtc/offer").status_code == 429
        assert startup.call_count == dashboard.OFFER_LIMIT_PER_IP


def test_webrtc_answer_rejects_bad_bodies_with_json(dashboard):
    with dashboard.server.test_client() as client:
        for payload, mime in (("hello", "text/plain"), ("{", "application/json")):
            response = client.post("/webrtc/answer", data=payload, content_type=mime)
            assert response.status_code == 400
            assert response.json == {"error": "Invalid WebRTC answer"}
        response = client.post("/webrtc/answer", json={"sdp": "x" * 65536})
        assert response.status_code == 413


def test_dashboard_uses_validated_sample_settings(dashboard):
    with connect(dashboard.DB_PATH) as conn:
        conn.execute("UPDATE settings SET sampleFreq=-1, rateDenominator='invalid'")
    assert dashboard._get_settings_raw() == (5, 60)


def test_dashboard_separates_telegram_test_and_automatic_history(dashboard):
    with connect(dashboard.DB_PATH) as conn:
        conn.execute("INSERT INTO telegram_delivery VALUES ('sensor health', 100)")
    with patch.object(dashboard, "send_message", return_value=True):
        dashboard.send_test_alert(1)
    automatic, _, test, _, pending = dashboard.last_telegram_sent(1).children
    assert "(sensor health)" in automatic
    assert test.startswith("Last test Telegram:")
    assert "never" not in test
    assert "none" in pending



def test_fresh_rows_with_missing_probes_report_degraded_status_and_pending_alert(dashboard):
    with connect(dashboard.DB_PATH) as conn:
        insert_sample(conn, {"tempF": 70, "humid": 42})
        conn.execute("INSERT INTO threshold_pending(rule, message, observed_at) VALUES ('flue_high', 'Flue', 100)")
    with dashboard.server.test_client() as client:
        response = client.get("/_readyz")
    assert response.status_code == 200
    assert response.json["status"] == "fresh"
    assert response.json["probe_status"] == "degraded"
    assert response.json["probes"] == {"flue": "unavailable", "stove_top": "unavailable"}
    _, warning = dashboard.refresh_metrics(1, None)
    assert "probe readings unavailable" in warning.children
    assert "Pending stove alerts: 1 (oldest" in dashboard.last_telegram_sent(1).children[-1]
