"""What the management page and the native ComfyUI listeners share on top of the listen construction
(gateway.ThreadingHTTPServer, gateway.bind_tcp_server): admission by arrival address, the open non-loopback
connections, and the request rule on every request (logic layer; the LAN setting comes in as a getter).

Admission and registration are one step: `verify_request` admits a connection and registers it, with the
arrival address it read, under the lock `close_lan_connections` takes. So no connection admitted
before LAN access went off escapes the closing, whether or not its client ever sends a byte, and none is
admitted after it. Closing is shutdown(SHUT_RDWR): it ends a WebSocket bridge's select/recv, the next write of
a streamed answer, and a keep-alive wait for the next request line. The caller of a closing passes its own
socket as `keep`; its handler answers, then closes the connection because it is no longer admitted. A peer that
goes away in the middle of an answer ends that connection quietly: no second write, no traceback.
"""

from __future__ import annotations

import errno
import http.server
import io
import socket
import threading
from collections.abc import Callable

from manager import local_access
from manager.gateway import ThreadingHTTPServer
from manager.http_handler import KeepAliveHandler


class PeerGone(ConnectionError):
    """The peer went away while its answer was being written: the end of that connection, not a server error."""


class _AnswerWriter(io.BufferedIOBase):
    """The handler's `wfile` (unbuffered, as StreamRequestHandler's own with wbufsize 0). A write that finds the
    peer gone raises PeerGone; every later write raises it at once, so nothing is written to that socket again
    (a catch-all that would answer 500 after the failure writes nothing)."""

    def __init__(self, sock: socket.socket) -> None:
        self._sock = sock
        self._gone: PeerGone | None = None

    def writable(self) -> bool:
        return True

    def write(self, b: bytes | bytearray | memoryview) -> int:  # type: ignore[override]
        if self._gone is not None:
            raise self._gone
        try:
            self._sock.sendall(b)
        except ConnectionError as exc:
            self._gone = PeerGone(f"连接已被对方关闭：{exc}")
            raise self._gone from exc
        with memoryview(b) as view:
            return view.nbytes

    def fileno(self) -> int:
        return self._sock.fileno()


class LocalHTTPServer(ThreadingHTTPServer):
    def __init__(
        self,
        server_address: tuple[str, int],
        handler_cls: type[http.server.BaseHTTPRequestHandler],
        *,
        lan_enabled: Callable[[], bool],
    ) -> None:
        self.lan_enabled = lan_enabled
        self._conn_lock = threading.Lock()
        self._open: dict[socket.socket, tuple[str, int]] = {}  # every admitted connection -> its arrival
        super().__init__(server_address, handler_cls)

    def verify_request(self, request: socket.socket, client_address: object) -> bool:  # type: ignore[override]
        try:
            address, port = request.getsockname()[:2]
        except OSError:
            return False  # reset before it could be admitted: there is nothing left to serve
        with self._conn_lock:
            if not local_access.serves(address, self.lan_enabled()):
                return False
            self._open[request] = (address, port)
            return True

    def shutdown_request(self, request: socket.socket) -> None:  # type: ignore[override]
        with self._conn_lock:
            self._open.pop(request, None)
        super().shutdown_request(request)

    def arrival(self, request: socket.socket) -> tuple[str, int]:
        """The (address, port) an admitted connection arrived on, as read when it was admitted."""
        with self._conn_lock:
            return self._open[request]

    def close_lan_connections(self, keep: socket.socket | None = None) -> None:
        """Shut every open connection that arrived on a non-loopback address, except `keep`.

        Every one is shut before the first unexpected error is raised, so one failure leaves none open.
        """
        first_error: OSError | None = None
        with self._conn_lock:
            for sock, (address, _port) in self._open.items():
                if sock is keep or local_access.is_loopback(address):
                    continue
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError as exc:
                    # ENOTCONN: the peer already reset it, so it is ending anyway (socketserver's own
                    # shutdown_request meets the same case).
                    if exc.errno != errno.ENOTCONN and first_error is None:
                        first_error = exc
        if first_error is not None:
            raise first_error


class LocalHandler(KeepAliveHandler):
    """Base of the page's and the instance listeners' handlers; `self.server` is a LocalHTTPServer."""

    server: LocalHTTPServer
    arrival: tuple[str, int]

    def setup(self) -> None:
        super().setup()
        self.wfile = _AnswerWriter(self.connection)
        self.arrival = self.server.arrival(self.connection)

    def refusal(self, *, origin_required: bool) -> str | None:
        """The request rule for the request just read; the caller renders the refusal in its own format."""
        return local_access.refusal(
            self.arrival[0],
            self.arrival[1],
            self.headers.get("Host"),
            self.headers.get("Origin"),
            self.server.lan_enabled(),
            origin_required=origin_required,
        )

    def handle_one_request(self) -> None:
        try:
            super().handle_one_request()
        except PeerGone:
            # Whoever ended it (the client, or a closing when LAN access went off), no one is left to answer.
            self.close_connection = True
            return
        if not local_access.serves(self.arrival[0], self.server.lan_enabled()):
            self.close_connection = True
