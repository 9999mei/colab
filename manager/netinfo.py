"""Facts about this host's network: its default-route LAN IPv4 address (found without sending traffic), and
whether something answers on a local port on loopback."""

from __future__ import annotations

import ipaddress
import socket
from collections.abc import Callable

# Refused and accepted take one loopback round trip; only an unanswered connect waits this long.
PROBE_TIMEOUT_S = 1.0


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


def _tcp_socket() -> socket.socket:
    return socket.socket(socket.AF_INET, socket.SOCK_STREAM)


def loopback_answers(
    port: int,
    *,
    timeout_s: float = PROBE_TIMEOUT_S,
    socket_factory: Callable[[], socket.socket] = _tcp_socket,
) -> bool:
    """Whether a TCP connect to 127.0.0.1:`port` is answered, whoever owns the listener (no lsof involved).

    Refused: nothing listens there -> False. Connected: the kernel completed it into a listener's queue -> True;
    the connection is closed at once without sending a byte. Timed out -> True: on loopback a connect goes
    unanswered when a listener's accept queue is full, when a packet filter drops loopback, or on macOS when a
    socket is bound to the port without listening (BSD drops a SYN to it rather than refusing). Any other error
    is raised: a caller must not take a port it could not check for free.
    """
    sock = socket_factory()
    try:
        sock.settimeout(timeout_s)
        sock.connect(("127.0.0.1", port))
    except ConnectionRefusedError:
        return False
    except TimeoutError:
        return True
    finally:
        sock.close()
    return True
