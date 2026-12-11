"""Notify systemd about committed collector samples."""

import os
import socket


class ServiceWatchdog:
    def __init__(self, sample_interval: float) -> None:
        self.address = os.getenv("NOTIFY_SOCKET")
        if self.address and self.address.startswith("@"):
            self.address = "\0" + self.address[1:]
        self.ready = False
        configured = int(os.getenv("WATCHDOG_USEC", "0")) if self.address else 0
        # Give a slow configured sample cadence room for sensor reads and I/O.
        self.timeout_us = max(configured, int(3 * sample_interval * 1_000_000)) if configured else 0

    def sample_committed(self) -> None:
        if not self.address or (self.ready and not self.timeout_us):
            return
        if not self.ready:
            message = "READY=1"
            if self.timeout_us:
                message += f"\nWATCHDOG_USEC={self.timeout_us}\nWATCHDOG=1"
        else:
            message = "WATCHDOG=1"
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as notifier:
            notifier.sendto(message.encode("ascii"), self.address)
        self.ready = True
