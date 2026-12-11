"""Sensor readers with lazy Raspberry Pi imports and a deterministic simulator."""

from dataclasses import dataclass
import logging
import math
import os
import time
from typing import Dict, Optional, Union


FIELDS = ("tempC", "humid", "flueC", "sttC")

logger = logging.getLogger("ws-monitor.sensors")

# Upper bound used by _c_to_f(...) in the collector: anything at/above this
# Fahrenheit value reads back as exactly 1000.0, indistinguishable from this
# stove's MAX31856 saturation event.
_CONVERSION_CLAMP_F = 1000.0

_moment = time.monotonic  # localize for tiny perf win + test injection

_MAX31856_CR0 = 0x00
_MAX31856_CJHF = 0x03
_MAX31856_STT_DEFAULTS = {
    _MAX31856_CJHF: 0x7F,
    0x04: 0xC0,
    0x05: 0x7F,
    0x06: 0xFF,
    0x07: 0x80,
    0x08: 0x00,
}
_MAX31856_SR = 0x0F
_MAX31856_FAULTCLR = 0x02
# Cold-junction and thermocouple ranges, input voltage and open probe.
# The high/low threshold alarm bits alone do not invalidate the measurement.
_MAX31856_INVALID_READING = 0xC3
_MAX31856_CONVERSION_TIMEOUT_S = 2.0
_STT_RETRY_S = 30.0
_STT_REPAIR_AFTER_BAD_READS = 3


def _valid(value: object) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def _plausible(value_c: object, max_f: float) -> bool:
    """Whether a raw Celsius MAX31856 reading survives conversion plausibly.

    Rejects non-finite input, reads above the channel ceiling, and any reading
    that would clamp to exactly 1000.0 F in the collector callback.
    """
    if not isinstance(value_c, (int, float)):
        return False
    f = float(value_c) * 1.8 + 32.0
    if not math.isfinite(f):
        return False
    return f <= max_f and f < _CONVERSION_CLAMP_F


def _env_max_f(name: str, default: float) -> float:
    try:
        value = float(os.getenv(name, ""))
    except (TypeError, ValueError):
        return default
    return value if math.isfinite(value) and value > 0.0 else default


@dataclass
class SimulatedReader:
    """Repeatable values, useful for CI and commissioning without Pi packages."""
    sample: int = 0

    def read(self) -> Dict[str, float]:
        n = self.sample
        self.sample += 1
        return {"tempC": 20.0 + (n % 10) * 0.1, "humid": 45.0 + n % 5,
                "flueC": 100.0 + n * 0.5, "sttC": 80.0 + n * 0.25}

    def diagnose(self) -> dict[str, str]:
        return {field: "simulated" for field in FIELDS}


class HardwareReader:
    def __init__(self) -> None:
        # Keep these imports here: simulated mode must not require Pi packages.
        import board
        import digitalio
        import adafruit_dht
        import adafruit_max31856

        spi = board.SPI()
        self.dht = adafruit_dht.DHT11(board.D18)
        flue_cs = digitalio.DigitalInOut(board.D5)
        flue_cs.direction = digitalio.Direction.OUTPUT
        self.flue = adafruit_max31856.MAX31856(spi, flue_cs, adafruit_max31856.ThermocoupleType.K)
        self._spi = spi
        self._stt_pin = board.D6
        self._digitalio = digitalio
        self._max31856 = adafruit_max31856
        self.stt = None
        self._stt_ready = False
        self._stt_retry_at = 0.0
        self._stt_bad_reads = 0
        self._prepare_stt(_moment())

        # The DHT11 bit-bangs its GPIO; after a failed read it can wedge and
        # block for seconds. Back off re-probing it for a while so a flaky
        # sensor does not stall the tick — flue/stt readings keep flowing.
        self._dht_available_after = 0.0
        self.skipped_fields: set[str] = set()
        self.extreme_readings: dict[str, float] = {}
        try:
            self._dht_cooldown_s = max(0.0, float(os.getenv("WSM_DHT_COOLDOWN_S", "30")))
        except (TypeError, ValueError):
            self._dht_cooldown_s = 30.0

        # Plausibility ceilings for the MAX31856 channels (Fahrenheit, raw
        # readings are Celsius). Values at/above the collector's conversion
        # clamp are always rejected; these bound what "sane" means above that.
        self._stt_max_f = _env_max_f("WSM_STT_MAX_F", 1100.0)
        self._flue_max_f = _env_max_f("WSM_FLUE_MAX_F", 850.0)

    def _prepare_stt(self, now: float) -> None:
        if self._stt_ready or now < self._stt_retry_at:
            return
        try:
            if self.stt is None:
                cs = self._digitalio.DigitalInOut(self._stt_pin)
                try:
                    cs.direction = self._digitalio.Direction.OUTPUT
                    self.stt = self._max31856.MAX31856(
                        self._spi, cs, self._max31856.ThermocoupleType.K
                    )
                except Exception:
                    cs.deinit()
                    raise
            self._repair_stt_thresholds()
        except Exception as exc:
            self._stt_retry_at = now + _STT_RETRY_S
            logger.warning("STT unavailable. Repair will retry in %.0fs (%s)", _STT_RETRY_S, exc)
            return
        self._stt_ready = True
        self._stt_bad_reads = 0

    def _repair_stt_thresholds(self) -> None:
        """Restore the defective STT module's power-on threshold defaults."""
        for address, value in _MAX31856_STT_DEFAULTS.items():
            self.stt._write_u8(address, value)

        cr0 = self.stt._read_register(_MAX31856_CR0, 1)[0]
        self.stt._write_u8(_MAX31856_CR0, cr0 | _MAX31856_FAULTCLR)

        actual = {
            address: self.stt._read_register(address, 1)[0]
            for address in _MAX31856_STT_DEFAULTS
        }
        status = self.stt._read_register(_MAX31856_SR, 1)[0]
        if actual != _MAX31856_STT_DEFAULTS or status:
            raise RuntimeError(
                "STT MAX31856 startup repair failed: "
                f"thresholds={actual!r}, status=0x{status:02X}"
            )

    @staticmethod
    def _read_thermocouple(sensor) -> tuple[float, int]:
        # The driver's temperature property waits indefinitely for the one-shot bit.
        sensor.initiate_one_shot_measurement()
        deadline = _moment() + _MAX31856_CONVERSION_TIMEOUT_S
        while sensor.oneshot_pending:
            if _moment() >= deadline:
                raise TimeoutError("MAX31856 conversion timed out")
            time.sleep(0.01)
        return sensor.unpack_temperature(), sensor._read_register(_MAX31856_SR, 1)[0]

    def read(self) -> Dict[str, Optional[float]]:
        result: Dict[str, Optional[float]] = {}
        now = _moment()
        self.skipped_fields.clear()
        self.extreme_readings.clear()
        if now < self._dht_available_after:
            self.skipped_fields.update(("tempC", "humid"))
            result.update(humid=None, tempC=None)
        else:
            try:
                result["humid"], result["tempC"] = self.dht.humidity, self.dht.temperature
            except Exception:
                result.update(humid=None, tempC=None)
            if result.get("tempC") is None or result.get("humid") is None:
                self._dht_available_after = _moment() + self._dht_cooldown_s
            else:
                self._dht_available_after = 0.0
        self._prepare_stt(_moment())
        for field, sensor in (("flueC", self.flue), ("sttC", self.stt)):
            if field == "sttC" and not self._stt_ready:
                result[field] = None
                continue
            max_f = self._flue_max_f if field == "flueC" else self._stt_max_f
            try:
                raw, status = self._read_thermocouple(sensor)
            except Exception:
                raw, status = None, 0
            if status & _MAX31856_INVALID_READING:
                logger.warning("%s read rejected (MAX31856 status 0x%02X)", field, status)
                self._rearm(field)
                result[field] = None
            elif _plausible(raw, max_f):
                result[field] = raw
            else:
                if raw is not None:
                    logger.warning(
                        "%s read %.2f C rejected (out of plausible range, max %.0f F)",
                        field, float(raw), max_f,
                    )
                    self._rearm(field)
                result[field] = None
            if result[field] is None and _valid(raw):
                suspect_f = raw * 1.8 + 32.0
                if math.isfinite(suspect_f):
                    self.extreme_readings["sttF" if field == "sttC" else "flueF"] = round(suspect_f, 1)
            if field == "sttC":
                self._stt_bad_reads = self._stt_bad_reads + 1 if result[field] is None else 0
                if self._stt_bad_reads >= _STT_REPAIR_AFTER_BAD_READS:
                    self._stt_ready = False
                    self._stt_retry_at = _moment()
        return result

    def _rearm(self, field: str) -> None:
        """Clear a potentially latched MAX31856 fault on the rejected channel."""
        try:
            sensor = self.stt if field == "sttC" else self.flue
            cr0 = sensor._read_register(_MAX31856_CR0, 1)[0]
            sensor._write_u8(_MAX31856_CR0, cr0 | _MAX31856_FAULTCLR)
        except Exception:
            pass

    def diagnose(self) -> dict[str, str]:
        values = self.read()
        return {field: "ok" if _valid(values.get(field)) else "failed" for field in FIELDS}


def create_reader(mode: str = "auto") -> Union[SimulatedReader, HardwareReader]:
    mode = mode.lower()
    if mode == "simulated":
        return SimulatedReader()
    if mode in ("auto", "hardware"):
        return HardwareReader()
    raise ValueError(f"unsupported sensor mode: {mode}")
