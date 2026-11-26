"""Reaching a local listener through this machine's own private IPv4 address, for the tests of LAN access.

The arrival address of such a connection is a real private address, so the admission rule is exercised as in
use. Without one the tests fail, not skip, and say why; a connect refused by the system with EHOSTUNREACH is
macOS's Local Network permission, named in the failure.
"""

from __future__ import annotations

import errno
import socket
from typing import BinaryIO

from manager import local_access, netinfo

NO_PRIVATE_ADDRESS = (
    "no private IPv4 address on this machine; the LAN admission tests need one "
    "(Wi-Fi/Ethernet, or the Linux container's bridge)"
)
LOCAL_NETWORK_HINT = (
    "macOS 拒绝了到本机局域网地址的连接（EHOSTUNREACH）："
    "在 系统设置 › 隐私与安全性 › 本地网络 中允许运行测试的应用"
)
WAIT_S = 5.0
WS_HEADERS = (
    "Upgrade: websocket\r\nConnection: Upgrade\r\n"
    "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n"
)


def private_ip() -> str:
    found = netinfo.detect_lan_ip()
    if found is None or not local_access.is_lan(found):
        raise AssertionError(f"{NO_PRIVATE_ADDRESS} (default-route address: {found!r})")
    return found


def read_response(rfile: BinaryIO) -> tuple[int, bytes] | None:
    """One response (status, body), or None when the server ended the connection without answering."""
    try:
        line = rfile.readline()
    except ConnectionResetError:
        return None
    if not line:
        return None
    status = int(line.split()[1])
    length = 0
    while (header := rfile.readline()) not in (b"\r\n", b""):
        name, _, value = header.decode("latin-1").partition(":")
        if name.strip().lower() == "content-length":
            length = int(value)
    return status, rfile.read(length)


class RawClient:
    """One raw HTTP/1.1 keep-alive connection to (address, port)."""

    def __init__(self, address: str, port: int) -> None:
        self.host = f"{address}:{port}"
        try:
            self.sock = socket.create_connection((address, port), timeout=WAIT_S)
        except OSError as exc:
            if exc.errno == errno.EHOSTUNREACH:
                raise AssertionError(f"{LOCAL_NETWORK_HINT}: {exc}") from exc
            raise
        self.rfile = self.sock.makefile("rb")

    def send(self, method: str, path: str, *, host: str | None = None, headers: str = "", body: bytes = b"") -> None:
        length = f"Content-Length: {len(body)}\r\n" if body else ""
        head = f"{method} {path} HTTP/1.1\r\nHost: {host or self.host}\r\n{headers}{length}\r\n"
        self.sock.sendall(head.encode() + body)

    def request(
        self, method: str, path: str, *, host: str | None = None, headers: str = "", body: bytes = b""
    ) -> tuple[int, bytes] | None:
        self.send(method, path, host=host, headers=headers, body=body)
        return read_response(self.rfile)

    def get(self, path: str, *, host: str | None = None, headers: str = "") -> tuple[int, bytes] | None:
        return self.request("GET", path, host=host, headers=headers)

    def ended_by_server(self) -> bool:
        """True once the server has ended the connection (EOF or reset); a live connection times out instead."""
        try:
            return self.rfile.read(1) == b""
        except ConnectionResetError:
            return True

    def close(self) -> None:
        self.rfile.close()
        self.sock.close()
