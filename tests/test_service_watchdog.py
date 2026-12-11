import socket
import sys
from unittest.mock import call, patch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from service_watchdog import ServiceWatchdog


def test_systemd_notifier_signals_readiness_on_commit_and_respects_slow_sampling(monkeypatch, tmp_path):
    address = str(tmp_path / "notify")
    monkeypatch.setenv("NOTIFY_SOCKET", address)
    monkeypatch.setenv("WATCHDOG_USEC", "60000000")
    with patch("service_watchdog.socket.socket") as create_socket:
        notifier = create_socket.return_value.__enter__.return_value
        watchdog = ServiceWatchdog(sample_interval=120)
        notifier.sendto.assert_not_called()
        watchdog.sample_committed()
        watchdog.sample_committed()
        create_socket.assert_called_with(socket.AF_UNIX, socket.SOCK_DGRAM)
        assert notifier.sendto.call_args_list == [
            call(b"READY=1\nWATCHDOG_USEC=360000000\nWATCHDOG=1", address),
            call(b"WATCHDOG=1", address),
        ]


def test_render_units_keeps_custom_paths_and_watchdog_port(tmp_path):
    import subprocess

    renderer = Path(__file__).resolve().parents[1] / "deploy" / "render-units.py"
    checkout = tmp_path / "monitor with spaces"
    env_file = checkout / ".env"
    python = tmp_path / "collector-venv" / "bin" / "python"
    dashboard_python = tmp_path / "dashboard-venv" / "bin" / "python"
    subprocess.run([
        sys.executable, str(renderer), "--root", str(checkout), "--user", "BNAS",
        "--python", str(python), "--dashboard-python", str(dashboard_python),
        "--env-file", str(env_file), "--port", "8088", "--output", str(tmp_path / "units"),
    ], check=True)

    def read(unit):
        return (tmp_path / "units" / f"ws-monitor-{unit}.service").read_text()

    collector = read("collector")
    assert "\nType=notify\n" in collector
    assert f"\nWorkingDirectory={checkout}\n" in collector
    assert f"\nEnvironmentFile=-{env_file}\n" in collector
    assert f'\nExecStart="{python}" "{checkout}/src/rpiacqscript.py"\n' in collector
    dashboard = read("dashboard")
    assert f'\nExecStart="{dashboard_python}"' in dashboard
    assert "\nEnvironment=WSM_DASHBOARD_PORT=8088\n" in dashboard
    assert "\nEnvironment=WSM_DASHBOARD_PORT=8088\n" in read("watchdog")
    assert "EnvironmentFile" not in read("watchdog")
