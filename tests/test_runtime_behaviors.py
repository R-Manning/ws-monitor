import tempfile
import unittest
from collections import deque
from datetime import datetime, timedelta
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import watchdog
from config import Config
from database import connect, initialize, insert_sample
from metrics import get_metrics
from rpiacqscript import run


class RuntimeBehaviorTests(unittest.TestCase):
    def test_room_alert_does_not_suppress_stove_alert_and_each_rule_is_throttled(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "alerts.db"
            with connect(path) as conn:
                initialize(conn)
                previous_second = datetime.now() - timedelta(seconds=1)
                insert_sample(conn, {"tempF": 64}, previous_second.isoformat(" ", timespec="seconds"))
            with patch.object(watchdog, "send_message", return_value=True) as send:
                watchdog.watchdog(str(path))
                with connect(path) as conn:
                    insert_sample(conn, {"tempF": 64, "sttF": 700})
                watchdog.watchdog(str(path))
                watchdog.watchdog(str(path))
            self.assertEqual([call.args[0] for call in send.call_args_list], [
                "Room Temperature Below Limit: 64", "Stove High Temperature: 700",
            ])

    def test_simulated_collector_can_run_a_finite_sample(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "samples.db"
            config = Config(path, sample_interval=0.1, sensor_mode="simulated")

            self.assertEqual(run(config, samples=1), 0)
            with connect(path) as conn:
                row = conn.execute("SELECT tempF, humid, flueF, sttF FROM stove_room").fetchone()
            self.assertEqual(row, (68.0, 45.0, 212.0, 176.0))

    def test_collector_honors_configured_retention_before_startup_cleanup(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "retention.db"
            now = datetime.now()
            with connect(path) as conn:
                initialize(conn)
                insert_sample(conn, {"sttF": 75}, (now - timedelta(days=30)).isoformat(" ", timespec="seconds"))
                insert_sample(conn, {"sttF": 76}, (now - timedelta(days=65)).isoformat(" ", timespec="seconds"))
            config = Config(path, sample_interval=2.5, history_days=60, sensor_mode="simulated")
            with patch.object(watchdog, "send_message", return_value=False):
                self.assertEqual(run(config, once=True), 0)
            with connect(path) as conn:
                self.assertEqual(conn.execute("SELECT sampleFreq, dataHist FROM settings").fetchone(), (2.5, 60))
                self.assertEqual(conn.execute("SELECT sttF FROM stove_room ORDER BY datetime").fetchall(), [(75.0,), (176.0,)])

    def test_watchdog_does_not_require_telegram_delivery(self):
        with patch.object(watchdog, "send_message", return_value=False) as send:
            watchdog.failure_counts = {key: watchdog.FAIL_THRESHOLD - 1 for key in watchdog.failure_counts}
            now = watchdog._monotonic()
            watchdog.last_alert_time = {
                key: now - watchdog.ALERT_COOLDOWN_SEC - 1
                for key in watchdog.last_alert_time
            }
            watchdog.in_failure_state = {key: False for key in watchdog.in_failure_state}
            watchdog.sensor_health_check(set(watchdog.failure_counts))
            send.assert_called_once()

    def test_sensor_health_alert_retries_until_delivery_succeeds(self):
        with patch.object(watchdog, "send_message") as send:
            send.return_value = False
            watchdog.failure_counts = {key: watchdog.FAIL_THRESHOLD - 1 for key in watchdog.failure_counts}
            now = watchdog._monotonic()
            watchdog.last_alert_time = {
                key: now - watchdog.ALERT_COOLDOWN_SEC - 1
                for key in watchdog.last_alert_time
            }
            watchdog.in_failure_state = {key: False for key in watchdog.in_failure_state}

            watchdog.sensor_health_check({"tempF"})

            # Delivery rejected: do NOT enter failure state or start cooldown.
            self.assertFalse(watchdog.in_failure_state["tempF"])
            self.assertEqual(watchdog.failure_counts["tempF"], watchdog.FAIL_THRESHOLD)
            self.assertEqual(send.call_count, 1)

            # Next tick retries (threshold still crossed, cooldown not started).
            send.return_value = True
            watchdog.sensor_health_check({"tempF"})
            self.assertEqual(send.call_count, 2)
            self.assertTrue(watchdog.in_failure_state["tempF"])

    def test_sensor_health_first_alert_can_send_after_boot_and_recovery_retries(self):
        time = [0.0]
        with patch.multiple(
            watchdog,
            failure_counts={key: 0 for key in watchdog.failure_counts},
            last_alert_time={key: float("-inf") for key in watchdog.failure_counts},
            in_failure_state={key: False for key in watchdog.failure_counts},
        ), patch.object(watchdog, "_monotonic", side_effect=lambda: time[0]), \
                patch.object(watchdog, "send_message", side_effect=[True, False, True]) as send:
            for _ in range(watchdog.FAIL_THRESHOLD):
                watchdog.sensor_health_check({"tempF"})
                time[0] += 5
            self.assertLess(time[0], watchdog.ALERT_COOLDOWN_SEC)
            self.assertTrue(watchdog.in_failure_state["tempF"])
            watchdog.sensor_health_check(set())
            self.assertTrue(watchdog.in_failure_state["tempF"])
            watchdog.sensor_health_check(set())
            self.assertFalse(watchdog.in_failure_state["tempF"])
        self.assertEqual([call.args[0].split()[0] for call in send.call_args_list],
                         ["[ALERT]", "[RECOVERY]", "[RECOVERY]"])

    def test_collector_writes_next_sample_while_telegram_waits(self):
        started = Event()
        second_read = Event()

        class Reader:
            reads = 0

            def read(self):
                self.reads += 1
                if self.reads == 2:
                    second_read.set()
                return {"tempC": 20, "humid": 45, "flueC": 250, "sttC": 100}

        def blocked_delivery(message):
            self.assertIn("Flue High", message)
            started.set()
            return second_read.wait(2)

        def advance_tick(_seconds):
            self.assertTrue(started.wait(1))

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "samples.db"
            with patch("rpiacqscript.create_reader", return_value=Reader()), \
                    patch("rpiacqscript.time.sleep", side_effect=advance_tick), \
                    patch.object(watchdog, "send_message", side_effect=blocked_delivery) as send:
                self.assertEqual(run(Config(path), samples=2), 0)
                send.assert_called_once()
            with connect(path) as conn:
                self.assertEqual(conn.execute("SELECT COUNT(*) FROM stove_room").fetchone(), (2,))
                self.assertEqual(conn.execute("SELECT rule FROM threshold_cooldown").fetchone(), ("flue_high",))

    def test_threshold_event_survives_error_immediately_after_committing_sample(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "samples.db"
            hot = SimpleNamespace(read=lambda: {"flueC": 233})
            cold = SimpleNamespace(read=lambda: {"flueC": 180})
            config = Config(path, sensor_mode="simulated")
            with patch("rpiacqscript.create_reader", return_value=hot), \
                    patch("rpiacqscript.ServiceWatchdog.sample_committed", side_effect=OSError):
                with self.assertRaises(OSError):
                    run(config, once=True)
            with connect(path) as conn:
                self.assertEqual(conn.execute("SELECT flueF FROM stove_room").fetchone(), (451.4,))
                rule, observed_at = conn.execute("SELECT rule, observed_at FROM threshold_pending").fetchone()
                self.assertEqual(rule, "flue_high")
                self.assertEqual(observed_at, conn.execute("SELECT sampled_at FROM stove_room").fetchone()[0])
            with patch("rpiacqscript.create_reader", return_value=cold), \
                    patch.object(watchdog, "send_message", return_value=True) as send:
                run(config, once=True)
            self.assertIn("Flue High Temperature: 451.4 (observed", send.call_args.args[0])

    def test_sample_still_commits_if_threshold_enrollment_fails(self):
        def fail_mid_enrollment(conn):
            conn.execute("INSERT INTO threshold_pending(rule, message, observed_at) VALUES ('flue_high', 'partial alert', 1)")
            raise RuntimeError("threshold enrollment failed")

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "samples.db"
            config = Config(path, sample_interval=2, sensor_mode="simulated")
            with patch.object(watchdog, "queue_threshold_observations", side_effect=fail_mid_enrollment):
                self.assertEqual(run(config, once=True), 0)
            with connect(path) as conn:
                self.assertEqual(conn.execute("SELECT flueF FROM stove_room").fetchall(), [(212.0,)])
                self.assertEqual(conn.execute("SELECT rule FROM threshold_pending").fetchall(), [])

    def test_threshold_receipt_is_saved_before_the_next_collector_tick(self):
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "samples.db")
            with connect(path) as conn:
                initialize(conn)
                insert_sample(conn, {"flueF": 451})
            with patch.object(watchdog, "send_message", return_value=True):
                delivery = watchdog.AlertDelivery()
                try:
                    watchdog.watchdog(path, delivery=delivery)
                    receipt, _ = delivery._pending["threshold"]
                    self.assertTrue(receipt.result(timeout=2))
                    with connect(path) as conn:
                        self.assertEqual(conn.execute("SELECT rule FROM threshold_cooldown").fetchall(), [("flue_high",)])
                        self.assertEqual(conn.execute("SELECT rule FROM threshold_pending").fetchall(), [])
                finally:
                    delivery.close()

    def test_threshold_excursion_is_delivered_after_in_flight_send_and_restart(self):
        started, release = Event(), Event()

        def first_send(_message):
            started.set()
            return release.wait(2)

        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "samples.db")
            with connect(path) as conn:
                initialize(conn)
                insert_sample(conn, {"sttF": 700})
            with patch.object(watchdog, "send_message", side_effect=first_send):
                delivery = watchdog.AlertDelivery()
                try:
                    watchdog.watchdog(path, delivery=delivery)
                    self.assertTrue(started.wait(1))
                    with connect(path) as conn:
                        insert_sample(conn, {"tempF": 70, "flueF": 451})
                    watchdog.watchdog(path, delivery=delivery)
                    with connect(path) as conn:
                        insert_sample(conn, {"tempF": 70, "flueF": 400})
                finally:
                    release.set()
                    delivery.close()
            with patch.object(watchdog, "send_message", side_effect=[False, True]) as send:
                watchdog.watchdog(path)
                watchdog.watchdog(path)
                watchdog.watchdog(path)
                self.assertEqual(send.call_count, 2)
                self.assertIn("Flue High Temperature: 451 (observed", send.call_args.args[0])
            with connect(path) as conn:
                self.assertEqual(conn.execute("SELECT COUNT(*) FROM threshold_pending").fetchone(), (0,))
                self.assertEqual(conn.execute("SELECT category FROM telegram_delivery").fetchone(), ("threshold",))

    def test_stove_alerts_send_even_while_ambient_worker_is_blocked(self):
        ambient_started, release, urgent_sent = Event(), Event(), Event()

        def send(message):
            if message.startswith("Room"):
                ambient_started.set()
                return release.wait(2)
            self.assertIn("Flue High Temperature: 451", message)
            self.assertIn("Stove High Temperature: 700", message)
            urgent_sent.set()
            return True

        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "samples.db")
            with connect(path) as conn:
                initialize(conn)
                insert_sample(conn, {"tempF": 64})
            with patch.object(watchdog, "send_message", side_effect=send):
                delivery = watchdog.AlertDelivery()
                try:
                    watchdog.watchdog(path, delivery=delivery)
                    self.assertTrue(ambient_started.wait(1))
                    with connect(path) as conn:
                        insert_sample(conn, {"flueF": 451, "sttF": 700})
                    watchdog.watchdog(path, delivery=delivery)
                    self.assertTrue(urgent_sent.wait(1))
                finally:
                    release.set()
                    delivery.close()

    def test_rearm_requires_two_valid_clear_samples_and_resets_cooldown_for_new_event(self):
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "samples.db")
            with connect(path) as conn:
                initialize(conn)
            with patch.object(watchdog.time, "time", return_value=1750000000) as clock, \
                    patch.object(watchdog, "send_message", return_value=True) as send:
                for index, val in enumerate((426, 424, 426, 424, None, 424, 426, 424, 424, 426)):
                    clock.return_value = 1750000000 + 5 * index
                    with connect(path) as conn:
                        insert_sample(conn, {"flueF": val})
                    watchdog.watchdog(path)
                    watchdog.watchdog(path)  # Rechecking a sample must not count it twice.
                self.assertEqual(send.call_count, 2)
                self.assertTrue(all("Flue High Temperature: 426" in call.args[0]
                                    for call in send.call_args_list))
                clock.return_value += 149
                with connect(path) as conn:
                    insert_sample(conn, {"flueF": 426})
                watchdog.watchdog(path)
                self.assertEqual(send.call_count, 2)
                clock.return_value += 1
                with connect(path) as conn:
                    insert_sample(conn, {"flueF": 426})
                watchdog.watchdog(path)
                self.assertEqual(send.call_count, 3)

    def test_delayed_message_includes_peak_and_retains_distinct_episodes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "samples.db")
            with connect(path) as conn:
                initialize(conn)
            with patch.object(watchdog.time, "time", return_value=1750000000) as clock, \
                    patch.object(watchdog, "send_message", return_value=False) as send:
                for index, val in enumerate((430, 700, 400, 400, 440)):
                    clock.return_value = 1750000000 + 20 * index
                    with connect(path) as conn:
                        insert_sample(conn, {"flueF": val})
                    watchdog.watchdog(path)
                text = send.call_args.args[0]
                self.assertIn("Flue High Temperature: 430 (observed", text)
                self.assertIn("peak 700", text)
                self.assertIn("Flue High Temperature: 440", text)
                with connect(path) as conn:
                    self.assertEqual(conn.execute("SELECT COUNT(*) FROM threshold_pending").fetchone(), (2,))

    def test_rejected_extreme_values_are_queued_immediately(self):
        class FailedProbes:
            extreme_readings = {"flueF": 852.8, "sttF": 1004.0}

            def read(self):
                return {"flueC": None, "sttC": None}

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "samples.db"
            with patch("rpiacqscript.create_reader", return_value=FailedProbes()), \
                    patch.object(watchdog, "send_message", return_value=False) as send:
                self.assertEqual(run(Config(path), once=True), 0)
            self.assertIn("Possible over-temperature or probe fault: 852.8", send.call_args.args[0])
            self.assertIn("Possible over-temperature or probe fault: 1004", send.call_args.args[0])
            with connect(path) as conn:
                self.assertEqual(conn.execute("SELECT flueF, sttF FROM stove_room").fetchone(), (None, None))
                self.assertEqual(conn.execute("SELECT rule FROM threshold_pending ORDER BY rule").fetchall(),
                                 [("flue_suspect",), ("stove_suspect",)])

    def test_skipped_dht_reads_do_not_increase_or_reset_failure_count(self):
        with patch.multiple(
            watchdog,
            failure_counts={key: 0 for key in watchdog.failure_counts},
            last_alert_time={key: float("-inf") for key in watchdog.failure_counts},
            in_failure_state={key: False for key in watchdog.failure_counts},
        ), patch.object(watchdog, "send_message", return_value=True) as send:
            for _ in range(2):
                watchdog.sensor_health_check({"tempF", "humid"})
                for _ in range(5):
                    watchdog.sensor_health_check({"tempF", "humid"}, skipped_sensors={"tempF", "humid"})
            send.assert_not_called()
            self.assertEqual(watchdog.failure_counts["tempF"], 2)
            for _ in range(watchdog.FAIL_THRESHOLD - 2):
                watchdog.sensor_health_check({"tempF", "humid"})
            send.assert_called_once()

    def test_metrics_preserve_null_values_for_dashboard_consumers(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "empty.db"
            with connect(path) as conn:
                initialize(conn)
            rows = get_metrics(path)

        self.assertEqual(rows[0]["Room (F)"], None)
        self.assertEqual(rows[0]["Humidity (%)"], None)
        self.assertEqual(rows[1]["Flue (F)"], None)


class StuckSensorTests(unittest.TestCase):
    """State-machine tests for watchdog.stuck_sensor_check (driven clock)."""

    def setUp(self):
        self.clock = [0.0]
        self.clock_patcher = patch.object(watchdog, "_monotonic", side_effect=lambda: self.clock[0])
        self.clock_patcher.start()
        self.addCleanup(self.clock_patcher.stop)
        self.window_patcher = patch.object(watchdog, "STUCK_WINDOW_S", 10.0)
        self.delta_patcher = patch.object(watchdog, "STUCK_PEER_DELTA_F", 1.0)
        self.cooldown_patcher = patch.object(watchdog, "ALERT_COOLDOWN_SEC", 60.0)
        for patcher in (self.window_patcher, self.delta_patcher, self.cooldown_patcher):
            patcher.start()
            self.addCleanup(patcher.stop)

        self._saved = (
            watchdog._stuck_windows,
            watchdog._stuck_in_alert,
            watchdog._stuck_last_alert_time,
            watchdog._stuck_persisted,
            watchdog._stuck_value,
        )
        watchdog._stuck_windows = {k: deque() for k in watchdog.STUCK_SENSORS}
        watchdog._stuck_in_alert = {k: False for k in watchdog.STUCK_SENSORS}
        watchdog._stuck_last_alert_time = {
            k: self.clock[0] - watchdog.ALERT_COOLDOWN_SEC - 1 for k in watchdog.STUCK_SENSORS
        }
        watchdog._stuck_persisted = {k: False for k in watchdog.STUCK_SENSORS}
        watchdog._stuck_value = {k: None for k in watchdog.STUCK_SENSORS}
        self.addCleanup(self._restore_state)

        self._tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmpdir.cleanup)
        self._db = str(Path(self._tmpdir.name) / "stuck.db")

    def _restore_state(self):
        (
            watchdog._stuck_windows,
            watchdog._stuck_in_alert,
            watchdog._stuck_last_alert_time,
            watchdog._stuck_persisted,
            watchdog._stuck_value,
        ) = self._saved

    def _tick(self, values, seconds=1.0):
        self.clock[0] += seconds
        watchdog.stuck_sensor_check(values, self._db)

    def _stuck_scenario(self, steps=12, stt=75.0):
        for i in range(steps):
            self._tick({
                "tempF": 75.0 + 0.2 * i,
                "humid": 45.0 + 0.1 * i,
                "flueF": 74.0 + 0.1 * i,
                "sttF": stt,
            })

    def test_flat_cold_stove_never_triggers(self):
        with patch.object(watchdog, "send_message", return_value=True) as send:
            base = {"tempF": 75.4, "humid": 45.0, "flueF": 73.3, "sttF": 75.4}
            for _ in range(15):
                self._tick(base)
        send.assert_not_called()
        for sensor in watchdog.STUCK_SENSORS:
            self.assertFalse(watchdog._stuck_in_alert[sensor])

    def test_stuck_detection_spans_the_cutoff_with_sampling_jitter(self):
        with patch.object(watchdog, "send_message", return_value=True) as send:
            for i in range(24):
                self._tick({"sttF": 500, "flueF": 300 + i}, seconds=1.001)
        send.assert_called_once()
        self.assertIn("sttF appears stuck", send.call_args.args[0])

    def test_stuck_with_peer_movement_alerts_persists_and_recovers(self):
        with patch.object(watchdog, "send_message", return_value=True) as send:
            self._stuck_scenario()
            send.assert_called_once()
            self.assertIn("[ALERT]", send.call_args.args[0])
            self.assertIn("sttF", send.call_args.args[0])
            self.assertTrue(watchdog._stuck_in_alert["sttF"])
        with connect(self._db) as conn:
            self.assertEqual(
                conn.execute("SELECT stuck FROM sensor_status WHERE sensor='sttF'").fetchone()[0], 1
            )

        with patch.object(watchdog, "send_message", return_value=True) as send:
            for _ in range(3):
                self._tick({"tempF": 77.4, "humid": 45.0, "flueF": 74.0, "sttF": 75.5})
            self.assertFalse(watchdog._stuck_in_alert["sttF"])
            self.assertIn("[RECOVERY]", send.call_args.args[0])
        with connect(self._db) as conn:
            self.assertEqual(
                conn.execute("SELECT stuck FROM sensor_status WHERE sensor='sttF'").fetchone()[0], 0
            )

    def test_stuck_alert_is_delivery_gated(self):
        with patch.object(watchdog, "send_message") as send:
            send.return_value = False
            self._stuck_scenario()
            self.assertEqual(send.call_count, 1)
            self.assertFalse(watchdog._stuck_in_alert["sttF"])

            # Gap past the cooldown, then delivery starts succeeding.
            self._tick({"tempF": 78.0, "humid": 45.0, "flueF": 74.0, "sttF": 75.0}, seconds=61.0)
            send.return_value = True
            for i in range(1, 13):
                self._tick({
                    "tempF": 78.0 + 0.2 * i,
                    "humid": 45.0 + 0.1 * i,
                    "flueF": 74.0 + 0.1 * i,
                    "sttF": 75.0,
                })
            self.assertTrue(watchdog._stuck_in_alert["sttF"])
            self.assertGreaterEqual(send.call_count, 2)

    def test_failed_stuck_recovery_retries_and_dashboard_clears_immediately(self):
        with patch.object(watchdog, "send_message", side_effect=[True, False, True]) as send:
            self._stuck_scenario()
            self._tick({"sttF": 75.5})
            self.assertTrue(watchdog._stuck_in_alert["sttF"])
            with connect(self._db) as conn:
                self.assertEqual(conn.execute("SELECT stuck FROM sensor_status WHERE sensor='sttF'").fetchone(), (0,))
            self._tick({"sttF": 75.5})
            self.assertFalse(watchdog._stuck_in_alert["sttF"])
        self.assertEqual([call.args[0].split()[0] for call in send.call_args_list],
                         ["[ALERT]", "[RECOVERY]", "[RECOVERY]"])

    def test_flat_dht_channels_do_not_trigger_during_a_burn(self):
        with patch.object(watchdog, "send_message", return_value=True) as send:
            for i in range(15):
                self._tick({"tempF": 69.8, "humid": 42, "flueF": 250 + i, "sttF": 350 + i})
        send.assert_not_called()

    def test_none_reads_never_count_as_value_change(self):
        with patch.object(watchdog, "send_message", return_value=True) as send:
            for i in range(13):
                stt = 75.0 if i % 2 == 0 else None
                self._tick({"tempF": 75.0 + 0.2 * i, "humid": 45.0, "flueF": 74.0 + 0.2 * i, "sttF": stt})
        send.assert_called_once()
        self.assertIn("[ALERT]", send.call_args.args[0])
        self.assertTrue(watchdog._stuck_in_alert["sttF"])


if __name__ == "__main__":
    unittest.main()
