from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
import os
import sqlite3
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest.mock import PropertyMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from database import connect, delete_older_than, initialize, insert_sample, settings, sync_runtime_settings
from metrics import get_metric_snapshot, get_metrics
from rpiacqscript import convert_reading
from sensors import HardwareReader, SimulatedReader, _plausible, create_reader


class _FakeClock:
    """Mutable monotonic clock for driving cooldown timers in tests."""

    def __init__(self, start: float = 1000.0):
        self.t = start

    def __call__(self) -> float:
        return self.t


class DatabaseTests(unittest.TestCase):
    def test_alert_migration_keeps_queued_alerts_and_cooldown(self):
        with tempfile.TemporaryDirectory() as directory:
            with connect(Path(directory) / "samples.db") as conn:
                conn.executescript("""
                    CREATE TABLE threshold_pending(rule TEXT PRIMARY KEY, message TEXT, observed_at REAL);
                    INSERT INTO threshold_pending VALUES ('stove_high', 'Stove High Temperature: 700', 100);
                    CREATE TABLE threshold_cooldown(rule TEXT PRIMARY KEY, sent_at REAL);
                    INSERT INTO threshold_cooldown VALUES ('flue_high', 99);
                """)
                initialize(conn)
                initialize(conn)
                self.assertEqual(conn.execute(
                    "SELECT rule, message, observed_at, episode, first_value, peak_value FROM threshold_pending"
                ).fetchall(), [("stove_high", "Stove High Temperature: 700", 100, 0, 700, 700)])
                self.assertEqual(conn.execute("SELECT * FROM threshold_cooldown").fetchall(),
                                 [("flue_high", 99, 0)])

    def test_sample_keeps_missing_values_as_null(self):
        with tempfile.TemporaryDirectory() as directory:
            conn = connect(Path(directory) / "samples.db")
            try:
                initialize(conn)
                insert_sample(conn, {"tempF": None, "humid": 50, "flueF": 212, "sttF": None}, "2026-01-01 00:00:00")
                row = conn.execute("SELECT tempF, humid, flueF, sttF FROM stove_room").fetchone()
                self.assertEqual(row, (None, 50.0, 212.0, None))
            finally:
                conn.close()

    def test_metrics_keep_nulls_and_calculate_rates_without_pandas(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "samples.db"
            with connect(path) as conn:
                initialize(conn)
                for tick in range(13):
                    timestamp = datetime.fromtimestamp(tick * 5, timezone.utc).isoformat()
                    insert_sample(conn, {"tempF": 70 + tick / 12, "flueF": 200 + tick * 10 / 12}, timestamp)

            metrics = get_metrics(path, now=datetime.fromtimestamp(60, timezone.utc))
            self.assertEqual(metrics[0]["Room (F)"], 71.0)
            self.assertEqual(metrics[0]["Humidity (%)"], None)
            self.assertEqual(metrics[1]["Flue (F)"], 10.0)
            self.assertEqual(metrics[1]["Humidity (%)"], None)

    def test_rates_stop_at_time_gaps_missing_readings_and_window_boundaries(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rates.db"
            with connect(path) as conn:
                initialize(conn)
                conn.execute("UPDATE settings SET rateDenominator=10")
                for seconds, flue, stove, room in (
                    (100, 100, 200, 50), (130, 420, 500, 60), (136, 430, None, 61), (140, 450, 550, 65),
                ):
                    timestamp = datetime.fromtimestamp(seconds, timezone.utc).isoformat()
                    insert_sample(conn, {"flueF": flue, "sttF": stove, "tempF": room}, timestamp)

            current, rate = get_metrics(path, now=datetime.fromtimestamp(140, timezone.utc))
            self.assertEqual(current["STT (F)"], 550)
            self.assertEqual(rate["Flue (F)"], 180)
            self.assertIsNone(rate["STT (F)"])
            with connect(path) as conn:
                conn.execute("UPDATE settings SET rateDenominator=60")
            _, rate = get_metrics(path, now=datetime.fromtimestamp(140, timezone.utc))
            self.assertEqual(rate["Flue (F)"], 180)
            with connect(path) as conn:
                insert_sample(conn, {"flueF": 480}, "1970-01-01T00:02:45Z")
            _, rate = get_metrics(path, now=datetime.fromtimestamp(165, timezone.utc))
            self.assertIsNone(rate["Flue (F)"])

    @unittest.skipUnless(hasattr(time, "tzset"), "local timezone switching requires tzset")
    def test_legacy_primary_key_accepts_both_fall_back_hours(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy.db"
            try:
                with patch.dict(os.environ, TZ="America/New_York"):
                    time.tzset()
                    with connect(path) as conn:
                        conn.executescript("""
                            CREATE TABLE stove_room (
                                datetime TEXT PRIMARY KEY, tempF REAL, humid REAL, flueF REAL, sttF REAL
                            );
                            INSERT INTO stove_room VALUES ('2026-11-01 01:59:55', NULL, NULL, 420, NULL);
                        """)
                        initialize(conn)
                        insert_sample(conn, {"flueF": 430}, "2026-11-01T01:00:05-05:00")
                        insert_sample(conn, {"flueF": 425}, "2026-11-01T01:00:05-04:00")
                        self.assertEqual(conn.execute("SELECT COUNT(*) FROM stove_room").fetchone(), (3,))
                    snapshot = get_metric_snapshot(path, now=datetime.fromisoformat("2026-11-01T01:00:06-05:00"))
                    self.assertEqual(snapshot.age_seconds, 1)
                    self.assertEqual(snapshot.last_sample, "2026-11-01 01:00:05")
                    self.assertEqual(snapshot.rows[0]["Flue (F)"], 430)
                    self.assertEqual(snapshot.rows[1]["Flue (F)"], 60)
            finally:
                time.tzset()

    def test_concurrent_startup_initializes_fresh_database_once(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "samples.db"
            starting = threading.Barrier(3)

            def start():
                starting.wait()
                with connect(path) as conn:
                    initialize(conn)
                    return conn.execute("SELECT COUNT(*) FROM settings").fetchone()[0]

            with ThreadPoolExecutor(3) as worker:
                self.assertEqual([job.result(timeout=15) for job in [worker.submit(start) for _ in range(3)]], [1, 1, 1])

    def test_initialize_migrates_legacy_table_without_ok_columns(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy.db"
            with sqlite3.connect(path) as conn:
                conn.executescript("""
                    CREATE TABLE stove_room (
                        datetime TEXT PRIMARY KEY,
                        tempF FLOAT, humid FLOAT, flueF FLOAT, sttF FLOAT
                    );
                    INSERT INTO stove_room VALUES ('2026-01-01 00:00:00', 70, NULL, 212, 80);
                """)
            with connect(path) as conn:
                initialize(conn)
                columns = [row[1] for row in conn.execute("PRAGMA table_info(stove_room)").fetchall()]
                for col in ("tempF_ok", "humid_ok", "flueF_ok", "sttF_ok"):
                    self.assertIn(col, columns)
                row = conn.execute(
                    "SELECT tempF_ok, humid_ok, flueF_ok, sttF_ok FROM stove_room"
                ).fetchone()
            self.assertEqual(row, (1, 0, 1, 1))

    def test_initialize_creates_sensor_status_table(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "status.db"
            with connect(path) as conn:
                initialize(conn)
                tables = [row[0] for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()]
        self.assertIn("sensor_status", tables)

    def test_context_manager_closes_connection_handle(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cm.db"
            with connect(path) as conn:
                conn.execute("SELECT 1")
            with self.assertRaises(sqlite3.ProgrammingError):
                conn.execute("SELECT 1")

    def test_runtime_settings_preserve_existing_values_and_apply_explicit_overrides(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sync.db"
            with connect(path) as conn:
                initialize(conn)
                conn.execute("UPDATE settings SET sampleFreq=99, dataHist=42")
                conn.commit()
            with connect(path) as conn:
                self.assertEqual(sync_runtime_settings(conn), (99.0, 42))
                self.assertEqual(sync_runtime_settings(conn, sample_interval=2.5), (2.5, 42))
                self.assertEqual(sync_runtime_settings(conn, history_days=60), (2.5, 60))
                self.assertEqual(settings(conn), (2.5, 60))

    def test_retention_preserves_boundary_sample(self):
        with tempfile.TemporaryDirectory() as directory:
            with connect(Path(directory) / "retention.db") as conn:
                initialize(conn)
                insert_sample(conn, {"sttF": 400}, "2026-01-01 11:59:59")
                insert_sample(conn, {"sttF": 410}, "2026-01-01 12:00:00")
                insert_sample(conn, {"sttF": 420}, "2026-01-01 13:00:00")
                self.assertEqual(delete_older_than(conn, 7, now=datetime(2026, 1, 8, 12)), 1)
                self.assertEqual(conn.execute("SELECT sttF FROM stove_room ORDER BY datetime").fetchall(),
                                 [(410.0,), (420.0,)])

    def test_fresh_samples_remain_visible_after_clock_is_set_back(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "samples.db"
            with connect(path) as conn:
                initialize(conn)
                insert_sample(conn, {"sttF": 700}, "2026-01-01T13:00:00Z")
                insert_sample(conn, {"sttF": 400}, "2026-01-01T12:00:00Z")
            snapshot = get_metric_snapshot(path, now=datetime.fromisoformat("2026-01-01T12:00:02+00:00"))
            self.assertTrue(snapshot.fresh)
            self.assertEqual(snapshot.rows[0]["STT (F)"], 400)

    def test_stale_metrics_hide_live_values_but_keep_sample_timestamp(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stale.db"
            with connect(path) as conn:
                initialize(conn)
                insert_sample(conn, {"sttF": 700}, "2026-01-01 12:00:00")
            snapshot = get_metric_snapshot(path, now=datetime(2026, 1, 1, 12, 0, 31))
        self.assertFalse(snapshot.fresh)
        self.assertEqual(snapshot.last_sample, "2026-01-01 12:00:00")
        self.assertIsNone(snapshot.rows[0]["STT (F)"])

    def test_get_metrics_without_schema_init_requires_existing_schema(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(sqlite3.OperationalError):
                get_metrics(Path(directory) / "no-schema.db", ensure_schema=False)

    def test_get_metrics_without_schema_init_works_on_initialized_db(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "init.db"
            with connect(path) as conn:
                initialize(conn)
                insert_sample(conn, {"tempF": 70, "humid": 45, "flueF": 200, "sttF": 80}, "2026-01-01 00:00:00")
            metrics = get_metrics(path, ensure_schema=False, now=datetime(2026, 1, 1))
        self.assertEqual(metrics[0]["Room (F)"], 70.0)


class SensorTests(unittest.TestCase):
    def test_simulated_reader_requires_no_hardware_packages(self):
        reader = create_reader("simulated")
        self.assertIsInstance(reader, SimulatedReader)
        self.assertEqual(reader.read(), {"tempC": 20.0, "humid": 45.0, "flueC": 100.0, "sttC": 80.0})

    def test_plausible_rejects_implausible_reads(self):
        self.assertTrue(_plausible(20.0, 1100.0))          # 68 F, fine
        self.assertTrue(_plausible(300.0, 1100.0))         # 572 F, fine below clamp
        self.assertFalse(_plausible(560.0, 1100.0))        # ~1040 F, would clamp to 1000
        self.assertFalse(_plausible(610.0, 1100.0))        # ~1130 F, above stt ceiling
        self.assertFalse(_plausible(500.0, 850.0))         # 932 F, above flue ceiling
        self.assertTrue(_plausible(450.0, 850.0))          # 842 F, fine for flue
        self.assertFalse(_plausible(None, 1100.0))
        self.assertFalse(_plausible(float("nan"), 1100.0))
        self.assertFalse(_plausible(float("inf"), 1100.0))

    def test_stt_saturation_is_rejected_and_fault_rearmed(self):
        modules, max31856 = self._hardware_modules()
        with patch.dict(sys.modules, modules):
            reader = HardwareReader()
            stt = reader.stt
            flue = reader.flue
            stt.temperature = 560.0  # ~1040 F: would clamp to exactly 1000 in the collector
            out = reader.read()

        self.assertIsNone(out["sttC"], "saturated stt read must be rejected")
        self.assertEqual(out["flueC"], 300.0)
        self.assertEqual(reader.extreme_readings, {"sttF": 1040.0})
        self.assertEqual(stt.writes[-1], (0x00, 0x12), "fault must be re-armed after reject")
        self.assertEqual(flue.writes, [])

    def test_stt_read_above_ceiling_is_rejected(self):
        modules, _ = self._hardware_modules()
        with patch.dict(sys.modules, modules):
            reader = HardwareReader()
            reader.stt.temperature = 610.0  # ~1130 F > 1100 ceiling
            out = reader.read()
        self.assertIsNone(out["sttC"])
        self.assertEqual(out["flueC"], 300.0)

    def test_flue_read_above_ceiling_is_rejected_without_stt_rearm(self):
        modules, max31856 = self._hardware_modules()
        with patch.dict(sys.modules, modules):
            reader = HardwareReader()
            flue, stt = max31856.MAX31856.instances
            flue.temperature = 500.0  # 932 F > 850 ceiling (still < 1000 clamp)
            out = reader.read()
        self.assertIsNone(out["flueC"], "over-ceiling flue read must be rejected")
        self.assertEqual(out["sttC"], 300.0)
        self.assertEqual(reader.extreme_readings, {"flueF": 932.0})
        self.assertEqual(stt.writes[-1], (0x00, 0x12), "only the rejected channel re-arms")

    def test_conversion_handles_partial_reading(self):
        self.assertEqual(
            convert_reading({"tempC": None, "humid": 50, "flueC": 100, "sttC": None}),
            {"tempF": None, "humid": 50.0, "flueF": 212.0, "sttF": None},
        )

    def test_conversion_rejects_nonfinite_humidity(self):
        for value in (float("nan"), float("inf"), float("-inf")):
            self.assertIsNone(convert_reading({"humid": value})["humid"])

    def test_hardware_reader_repairs_only_stt_thresholds_and_clears_faults(self):
        modules, max31856 = self._hardware_modules()
        with patch.dict(sys.modules, modules):
            HardwareReader()

        flue, stt = max31856.MAX31856.instances
        self.assertEqual(flue.writes, [])
        self.assertEqual(
            stt.writes,
            [(0x03, 0x7F), (0x04, 0xC0), (0x05, 0x7F), (0x06, 0xFF),
             (0x07, 0x80), (0x08, 0x00), (0x00, 0x12)],
        )
        self.assertEqual(stt.registers[0x0F], 0)

    def test_bad_stt_repair_keeps_other_channels_and_retries(self):
        modules, _ = self._hardware_modules(ignored_address=0x03)
        clock = _FakeClock()
        with patch.dict(sys.modules, modules), patch("sensors._moment", clock):
            reader = HardwareReader()
            self.assertEqual(reader.read(), {"flueC": 300, "sttC": None, "tempC": 20, "humid": 45})
            writes = len(reader.stt.writes)
            reader.stt.ignored_address = None
            clock.t += 29
            self.assertIsNone(reader.read()["sttC"])
            self.assertEqual(len(reader.stt.writes), writes)
            clock.t += 1
            self.assertEqual(reader.read()["sttC"], 300)

    def test_latched_stt_fault_leaves_flue_available(self):
        modules, _ = self._hardware_modules(clear_faults=False)
        with patch.dict(sys.modules, modules):
            values = HardwareReader().read()
            self.assertIsNone(values["sttC"])
            self.assertEqual(values["flueC"], 300)

    def test_repeated_invalid_stt_samples_trigger_runtime_repair(self):
        modules, _ = self._hardware_modules()
        with patch.dict(sys.modules, modules):
            reader = HardwareReader()
            reader.stt.registers[0x03] = 0
            reader.stt.temperature = 560
            for _ in range(3):
                self.assertIsNone(reader.read()["sttC"])
            self.assertEqual(reader.stt.registers[0x03], 0)
            reader.stt.temperature = 300
            self.assertEqual(reader.read()["sttC"], 300)
            self.assertEqual(reader.stt.registers[0x03], 0x7F)

    def test_plausible_read_is_rejected_if_the_stt_probe_is_open(self):
        modules, _ = self._hardware_modules()
        with patch.dict(sys.modules, modules):
            reader = HardwareReader()
            reader.stt.registers[0x0F] = 0x01
            values = reader.read()
            self.assertIsNone(values["sttC"])
            self.assertEqual(values["flueC"], 300)

    def test_stalled_stt_conversion_returns_other_channels(self):
        modules, _ = self._hardware_modules()
        clock = _FakeClock()

        def advance(seconds):
            clock.t += seconds

        with patch.dict(sys.modules, modules), patch("sensors._moment", clock), \
                patch("sensors.time.sleep", side_effect=advance):
            reader = HardwareReader()
            reader.stt.oneshot_pending = True
            values = reader.read()
            self.assertIsNone(values["sttC"])
            self.assertEqual(values["flueC"], 300)
            self.assertEqual(values["tempC"], 20)

    def test_auto_mode_propagates_hardware_initialization_errors(self):
        with patch("sensors.HardwareReader", side_effect=RuntimeError("SPI unavailable")):
            with self.assertRaisesRegex(RuntimeError, "SPI unavailable"):
                create_reader("auto")

    def test_dht_cooldown_skips_sensor_until_window_elapses(self):
        fake = _FakeClock()
        modules, _ = self._hardware_modules(dht_mode="raise")
        with patch.dict(sys.modules, modules):
            with patch("sensors._moment", fake):
                reader = HardwareReader()

                out = reader.read()
                self.assertIsNone(out["humid"])
                self.assertIsNone(out["tempC"])

                dht = modules["adafruit_dht"].DHT11.instances[-1]
                acc = list(dht.accesses)

                out2 = reader.read()
                self.assertEqual(reader.skipped_fields, {"tempC", "humid"})
                self.assertIsNone(out2["humid"])
                self.assertEqual(
                    list(dht.accesses), acc, "DHT must not be probed during cooldown"
                )

                fake.t += 40  # past the 30s window
                out3 = reader.read()
                self.assertIsNone(out3["humid"])
                self.assertGreater(
                    list(dht.accesses), acc, "DHT is probed again after cooldown"
                )

    def test_dht_backoff_starts_when_a_slow_failed_read_returns(self):
        clock = _FakeClock()
        modules, _ = self._hardware_modules()

        def slow_failure():
            clock.t += 40
            raise RuntimeError("DHT read failed")

        with patch.dict(sys.modules, modules), patch("sensors._moment", clock):
            reader = HardwareReader()
            with patch.object(type(reader.dht), "humidity", new_callable=PropertyMock) as humidity:
                humidity.side_effect = slow_failure
                self.assertIsNone(reader.read()["humid"])
                self.assertIsNone(reader.read()["humid"])
                humidity.assert_called_once()
                clock.t += 30
                self.assertIsNone(reader.read()["humid"])
                self.assertEqual(humidity.call_count, 2)

    def test_dht_success_resets_cooldown(self):
        fake = _FakeClock()
        modules, _ = self._hardware_modules()
        with patch.dict(sys.modules, modules):
            with patch("sensors._moment", fake):
                reader = HardwareReader()
                dht = modules["adafruit_dht"].DHT11.instances[-1]

                reader.dht.mode = "raise"
                reader.read()
                self.assertIsNone(reader.read()["humid"])  # inside cooldown

                fake.t += 40
                dht.mode = "valid"
                out = reader.read()  # probes again, succeeds, clears cooldown
                self.assertEqual(out["humid"], 45.0)

                acc = list(dht.accesses)
                out2 = reader.read()  # immediate re-read must probe again
                self.assertEqual(out2["humid"], 45.0)
                self.assertGreater(
                    list(dht.accesses), acc, "successful read must clear cooldown"
                )

    @staticmethod
    def _hardware_modules(ignored_address=None, clear_faults=True, dht_mode="valid"):
        class Pin:
            def __init__(self, name):
                self.name = name

        class DigitalInOut:
            def __init__(self, pin):
                self.pin = pin
                self.direction = None

        class DHT11:
            instances = []

            def __init__(self, pin):
                self.pin = pin
                self.mode = dht_mode  # "valid" | "raise"
                self.accesses = []
                type(self).instances.append(self)

            @property
            def humidity(self):
                self.accesses.append("humidity")
                if self.mode == "raise":
                    raise RuntimeError("DHT read failed")
                return 45.0

            @property
            def temperature(self):
                self.accesses.append("temperature")
                if self.mode == "raise":
                    raise RuntimeError("DHT read failed")
                return 20.0

        class MAX31856:
            instances = []

            def __init__(self, spi, cs, thermocouple_type):
                self.cs = cs
                self.writes = []
                self.registers = {0x00: 0x10, 0x0F: 0x28}
                self.ignored_address = ignored_address if cs.pin.name == "D6" else None
                self.clear_faults = clear_faults
                self.temperature = 300.0  # defaults: ~572 F, plausible for both channels
                type(self).instances.append(self)

            oneshot_pending = False

            def initiate_one_shot_measurement(self):
                pass

            def unpack_temperature(self):
                return self.temperature

            def _write_u8(self, address, value):
                self.writes.append((address, value))
                if address != self.ignored_address:
                    self.registers[address] = value
                if address == 0x00 and value & 0x02 and self.clear_faults:
                    self.registers[0x0F] = 0

            def _read_register(self, address, length):
                return bytearray([self.registers.get(address, 0)])

        board = types.SimpleNamespace(SPI=lambda: object(), D5=Pin("D5"), D6=Pin("D6"), D18=Pin("D18"))
        digitalio = types.SimpleNamespace(DigitalInOut=DigitalInOut, Direction=types.SimpleNamespace(OUTPUT="output"))
        max31856 = types.SimpleNamespace(MAX31856=MAX31856, ThermocoupleType=types.SimpleNamespace(K="K"))
        return {
            "board": board,
            "digitalio": digitalio,
            "adafruit_dht": types.SimpleNamespace(DHT11=DHT11),
            "adafruit_max31856": max31856,
        }, max31856


if __name__ == "__main__":
    unittest.main()
