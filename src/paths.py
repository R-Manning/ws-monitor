"""Paths shared by the collector, dashboard and watchdog."""

import os
from pathlib import Path


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def default_db_path() -> Path:
    return project_root() / "var" / "ws-monitor.db"


def get_db_path() -> Path:
    return Path(os.getenv("WSM_DB_PATH") or default_db_path())
