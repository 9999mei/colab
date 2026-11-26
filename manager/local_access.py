"""Who may use a local listener (the management page, the native ComfyUI listeners): one admission rule and
one request rule, pure functions of what the socket and the request say (logic layer).

Admission is decided by the arrival address, the socket's own local address: by definition an address of this
machine at this moment, so no interface list is kept, address changes need no tracking, and a rebinding website
(whose Host is its own name) never matches. Loopback is always served; the three private IPv4 ranges only while
LAN access is on; anything else (public, 169.254/16, 100.64/10, 192.0.2/24, any IPv6) never. The listeners bind
IPv4 only, so an IPv6 arrival cannot happen; it is refused here all the same.

The request rule runs on every request, so a request read on a connection that was admitted before LAN access
went off is refused too. Host must be the arrival address with the listener's port (on loopback: 127.0.0.1 or
localhost, as before); Origin, when present, must be http://<Host>; where the caller says a request must come
from a page (a page stream route, a WebSocket upgrade on an instance listener) Origin must be present.
"""

from __future__ import annotations

import ipaddress

LAN_NETWORKS: tuple[ipaddress.IPv4Network, ...] = (
    ipaddress.IPv4Network("10.0.0.0/8"),
    ipaddress.IPv4Network("172.16.0.0/12"),
    ipaddress.IPv4Network("192.168.0.0/16"),
)
_LOOPBACK = ipaddress.IPv4Network("127.0.0.0/8")

NOT_SERVED = "局域网访问未开启"
ORIGIN_MISSING = "缺少 Origin：此请求只接受来自页面的请求"


def _ipv4(address: str) -> ipaddress.IPv4Address | None:
    """The address as IPv4, or None for anything else (IPv6 included): the rule serves IPv4 only."""
    try:
        return ipaddress.IPv4Address(address)
    except ValueError:
        return None


def is_loopback(address: str) -> bool:
    ip = _ipv4(address)
    return ip is not None and ip in _LOOPBACK


def is_lan(address: str) -> bool:
    """One of 10/8, 172.16/12, 192.168/16 (not `ipaddress.is_private`, which also holds 192.0.2/24 and others)."""
    ip = _ipv4(address)
    return ip is not None and any(ip in net for net in LAN_NETWORKS)


def serves(arrival: str, lan_enabled: bool) -> bool:
    """The admission rule: whether a connection that arrived on `arrival` is served at all."""
    return is_loopback(arrival) or (lan_enabled and is_lan(arrival))


def refusal(
    arrival: str,
    port: int,
    host: str | None,
    origin: str | None,
    lan_enabled: bool,
    *,
    origin_required: bool,
) -> str | None:
    """The request rule: None when the request may be served, else the reason it is refused."""
    if not serves(arrival, lan_enabled):
        return NOT_SERVED
    host_norm = (host or "").strip().lower()
    origin_norm = (origin or "").strip().lower()
    if is_loopback(arrival):
        if host_norm not in (f"127.0.0.1:{port}", f"localhost:{port}"):
            return f"Host {host_norm!r} 不是 127.0.0.1:{port} 或 localhost:{port}"
    elif host_norm != f"{arrival}:{port}":
        return f"Host {host_norm!r} 不是到达地址 {arrival}:{port}"
    if origin_required and not origin_norm:
        return ORIGIN_MISSING
    if origin_norm and origin_norm != f"http://{host_norm}":
        return f"Origin {origin_norm!r} 不是 http://{host_norm}"
    return None
