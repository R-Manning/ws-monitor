#!/usr/bin/env python3
"""Render systemd units for a particular checkout and service account."""

import argparse
from pathlib import Path
import re


def unit_literal(value: str | Path) -> str:
    value = str(value)
    if any(ord(character) < 32 for character in value):
        raise ValueError("systemd unit values cannot contain control characters")
    return value.replace("%", "%%")


def systemd_value(value: str | Path) -> str:
    value = unit_literal(value).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{value}"'


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--user", required=True)
    parser.add_argument("--python", type=Path, help="collector and collector health interpreter")
    parser.add_argument("--dashboard-python", type=Path, help="dashboard interpreter if different")
    parser.add_argument("--env-file", type=Path, default=Path("/etc/ws-monitor/ws-monitor.env"))
    parser.add_argument("--port", type=int, default=8050, help="dashboard and loopback watchdog port")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    if not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_.-]*", args.user):
        parser.error("--user must be a system user name")
    root = args.root.absolute()
    collector_python = (args.python or root / ".venv/bin/python").absolute()
    dashboard_python = (args.dashboard_python or collector_python).absolute()

    templates = Path(__file__).resolve().parent / "systemd"
    args.output.mkdir(parents=True, exist_ok=True)
    for template in sorted(templates.glob("*.template")):
        name = template.name.removesuffix(".template")
        source = template.read_text()
        interpreter = dashboard_python if name == "ws-monitor-dashboard.service" else collector_python
        source = source.replace("User=pi", f"User={args.user}").replace(
            "WorkingDirectory=/opt/ws-monitor", f"WorkingDirectory={unit_literal(root)}"
        ).replace(
            "EnvironmentFile=-/etc/ws-monitor/ws-monitor.env",
            f"EnvironmentFile=-{unit_literal(args.env_file.absolute())}",
        ).replace(
            "Environment=PYTHONPATH=/opt/ws-monitor/src", f"Environment={systemd_value('PYTHONPATH=' + str(root / 'src'))}"
        )
        for script in ("rpiacqscript.py", "dashwebapp.py", "collector_health.py", "external_heartbeat.py"):
            source = source.replace(
                f"ExecStart=/opt/ws-monitor/.venv/bin/python /opt/ws-monitor/src/{script}",
                f"ExecStart={systemd_value(interpreter)} {systemd_value(root / 'src' / script).replace('$', '$$')}",
            )
        if name == "ws-monitor-dashboard.service":
            source = source.replace("[Service]\n", f"[Service]\nEnvironment=WSM_DASHBOARD_PORT={args.port}\n")
        elif name == "ws-monitor-watchdog.service":
            source = source.replace("Environment=WSM_DASHBOARD_PORT=8050\n",
                                    f"Environment=WSM_DASHBOARD_PORT={args.port}\n")
        (args.output / name).write_text(source)


if __name__ == "__main__":
    main()
