import base64
import importlib.util
import os
import sys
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
            insert_sample(conn, {"sttF": 500})
        assert client.get("/_readyz").status_code == 200
        rows, status = dashboard.refresh_metrics(1, None)
        assert rows[0]["STT (F)"] == 500.0
        assert status.startswith("Last sample ")


def test_optional_login_covers_dashboard_and_signaling(dashboard):
    dashboard.DASHBOARD_USERNAME = "review"
    dashboard.DASHBOARD_PASSWORD = "test-password"
    header = "Basic " + base64.b64encode(b"review:test-password").decode()
    with dashboard.server.test_client() as client:
        for path in ("/", "/webrtc/offer", "/_readyz"):
            assert client.get(path).status_code == 401
        assert client.post("/webrtc/answer").status_code == 401
        assert client.get("/", headers={"Authorization": header}).status_code == 200
        assert client.get("/_healthz").status_code == 200
        assert client.get("/_healthz", environ_overrides={"REMOTE_ADDR": "192.0.2.1"}).status_code == 401
