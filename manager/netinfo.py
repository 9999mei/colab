"""Detect the host's default-route LAN IPv4 address without sending network traffic."""

from __future__ import annotations

import ipaddress
import socket


def detect_lan_ip(*, probe_host: str = "1.1.1.1", probe_port: int = 80) -> str | None:
    """Return the local IPv4 address selected by the OS default route, or None if unavailable."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        # UDP connect performs a kernel route lookup without emitting packets.
        sock.connect((probe_host, probe_port))
        ip_str = sock.getsockname()[0]
    except OSError:
        return None
    finally:
        sock.close()
    try:
        addr = ipaddress.IPv4Address(ip_str)
    except ValueError:
        return None
    if addr.is_loopback or addr.is_unspecified:
        return None
    return str(addr)
