"""Configuration for the environment collector.

This module deliberately has no Raspberry Pi dependencies so it can be used by
development and diagnostic tooling on any machine.
"""

from dataclasses import dataclass
import math
import os
from pathlib import Path
from typing import Optional, Union

try:
    from dotenv import load_dotenv
except ImportError:  # The collector remains usable with shell environment only.
    load_dotenv = None


@dataclass(frozen=True)
class Config:
    db_path: Path
    sample_interval: Optional[float] = None
    history_days: Optional[int] = None
    sensor_mode: str = "auto"
    log_level: str = "INFO"
    retries: int = 2


def default_db_path() -> Path:
    return Path(__file__).resolve().parents[1] / "var" / "ws-monitor.db"


def load_config(db_path: Optional[Union[str, Path]] = None, sensor_mode: Optional[str] = None) -> Config:
    """Load safe defaults and optional environment overrides."""
    if load_dotenv is not None:
        load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    path = Path(db_path or os.getenv("WSM_DB_PATH", default_db_path()))
    interval = os.getenv("WSM_SAMPLE_INTERVAL")
    history = os.getenv("WSM_HISTORY_DAYS")
    sample_interval = float(interval) if interval else None
    if sample_interval is not None and not math.isfinite(sample_interval):
        raise ValueError("WSM_SAMPLE_INTERVAL must be finite")
    return Config(
        db_path=path,
        sample_interval=max(2.0, sample_interval) if sample_interval is not None else None,
        history_days=max(1, int(history)) if history else None,
        sensor_mode=(sensor_mode or os.getenv("WSM_SENSOR_MODE", "auto")).lower(),
        log_level=os.getenv("WSM_LOG_LEVEL", "INFO").upper(),
        retries=max(0, int(os.getenv("WSM_SENSOR_RETRIES", "2"))),
    )
