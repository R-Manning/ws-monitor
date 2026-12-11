from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import external_heartbeat
from database import connect, initialize, insert_sample


def test_external_heartbeat_requires_fresh_collector_data(monkeypatch, tmp_path):
    path = tmp_path / "samples.db"
    monkeypatch.setenv("WSM_HEARTBEAT_URL", "https://monitor.example.invalid/private-id")
    monkeypatch.setenv("WSM_DB_PATH", str(path))
    with patch.object(external_heartbeat, "send_heartbeat", return_value=True) as send:
        assert external_heartbeat.main() == 0
        send.assert_not_called()
        with connect(path) as conn:
            initialize(conn)
            insert_sample(conn, {"flueF": 300}, "2020-01-01T00:00:00Z")
        assert external_heartbeat.main() == 0
        send.assert_not_called()
        with connect(path) as conn:
            insert_sample(conn, {"flueF": 300})
        assert external_heartbeat.main() == 0
        send.assert_called_once_with("https://monitor.example.invalid/private-id")
