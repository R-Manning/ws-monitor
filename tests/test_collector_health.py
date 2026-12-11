import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from collector_health import AlertState, check, load_state
from database import connect, initialize, insert_sample


def test_outage_and_recovery_notifications_retry_and_survive_timer_invocations(tmp_path):
    database, state = tmp_path / "samples.db", tmp_path / "alerts.json"
    with connect(database) as conn:
        initialize(conn)
        insert_sample(conn, {"sttF": 500}, "1970-01-01T00:01:40Z")
    with patch("collector_health.send_message", side_effect=[False, True, False, True]) as send:
        check(database, state, now=130)
        send.assert_not_called()
        check(database, state, now=131)
        check(database, state, now=146)
        check(database, state, now=161)
        assert load_state(state).outage_alerted
        with connect(database) as conn:
            insert_sample(conn, {"sttF": 460}, "1970-01-01T00:02:50Z")
        check(database, state, now=176)
        assert load_state(state).outage_alerted
        check(database, state, now=191)
        assert load_state(state) == AlertState()
        check(database, state, now=192)
    assert [call.args[0].split()[0] for call in send.call_args_list] == [
        "[ALERT]", "[ALERT]", "[RECOVERY]", "[RECOVERY]",
    ]


def test_unavailable_database_gets_startup_grace_and_is_never_created_by_check(tmp_path):
    database, state = tmp_path / "absent.db", tmp_path / "alerts.json"
    with patch("collector_health.send_message", return_value=True) as send:
        check(database, state, default_period=20, now=10)
        check(database, state, default_period=20, now=69)
        send.assert_not_called()
        check(database, state, default_period=20, now=70)
        send.assert_called_once()
        assert "database is unavailable" in send.call_args.args[0]
    assert not database.exists()


def test_slow_collection_respects_sample_frequency(tmp_path):
    database, state = tmp_path / "samples.db", tmp_path / "alerts.json"
    with connect(database) as conn:
        initialize(conn)
        conn.execute("UPDATE settings SET sampleFreq=30")
        insert_sample(conn, {"sttF": 500}, "1970-01-01T00:01:40Z")
    with patch("collector_health.send_message", return_value=True) as send:
        check(database, state, now=185)
        send.assert_not_called()
        check(database, state, now=191)
        send.assert_called_once()
