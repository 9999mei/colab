"""Unit tests for pure-stdlib WebSocket raw-byte bidirectional splice over AF_UNIX and TCP (B3)."""

from __future__ import annotations

import base64
import hashlib
import http.server
import socket
import socketserver
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any

from manager.proxy import (
    MAX_WS_HEADER_BYTES,
    ProxyRequest,
    TcpUpstream,
    Upstream,
    UpstreamProtocolError,
    UpstreamUnreachableError,
    forward_websocket,
)

_WS_DROP = frozenset(
    {
        "authorization",
        "x-api-key",
        "proxy-authenticate",
        "proxy-authorization",
        "keep-alive",
        "te",
        "trailers",
    }
)
_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


def _ws_accept(key: str) -> str:
    return base64.b64encode(hashlib.sha1((key + _WS_GUID).encode("ascii")).digest()).decode("ascii")


def _encode_ws_frame(payload: bytes, *, opcode: int = 0x1) -> bytes:
    """Minimal unmasked server/test frame helper for raw-byte verification."""
    b0 = 0x80 | (opcode & 0x0F)
    n = len(payload)
    if n < 126:
        return bytes([b0, n]) + payload
    return bytes([b0, 126, (n >> 8) & 0xFF, n & 0xFF]) + payload


class _ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


class _UnixUpstream:
    """Minimal raw server running a custom per-connection handler in a thread: on an AF_UNIX socket at
    `sock_path`, or, without one, on a free port of 127.0.0.1 (`upstream` is then its TcpUpstream)."""

    def __init__(self, sock_path: Path | None, handler_fn: Any) -> None:
        self._handler_fn = handler_fn
        if sock_path is None:
            self._srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self._srv.bind(("127.0.0.1", 0))
            self.upstream: Upstream = TcpUpstream("127.0.0.1", self._srv.getsockname()[1])
        else:
            self._srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            self._srv.bind(str(sock_path))
            self.upstream = sock_path
        self._srv.listen(4)
        self._srv.settimeout(0.2)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._srv.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            threading.Thread(target=self._run_conn, args=(conn,), daemon=True).start()

    def _run_conn(self, conn: socket.socket) -> None:
        try:
            self._handler_fn(conn)
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def close(self) -> None:
        self._stop.set()
        try:
            self._srv.close()
        except OSError:
            pass
        self._thread.join(timeout=2.0)


def _start_proxy_server(
    sock_path: Upstream,
    *,
    select_timeout: float = 60.0,
    statuses: list[int] | None = None,
    errors: list[Exception] | None = None,
) -> tuple[_ThreadingHTTPServer, int, threading.Thread]:
    class _Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_a: Any) -> None:
            return

        def do_GET(self) -> None:
            req = ProxyRequest(
                method="GET",
                target_path=self.path,
                headers=list(self.headers.items()),
            )
            try:
                st = forward_websocket(
                    sock_path,
                    req,
                    self,
                    drop_headers=_WS_DROP,
                    select_timeout=select_timeout,
                )
                if statuses is not None:
                    statuses.append(st)
            except UpstreamUnreachableError as exc:
                if errors is not None:
                    errors.append(exc)
                body = b'{"error":"upstream_unreachable"}'
                self.send_response(502)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

    httpd = _ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    t.start()
    return httpd, port, t


def _read_http_head(sock: socket.socket) -> tuple[bytes, bytes]:
    buf = bytearray()
    while b"\r\n\r\n" not in buf:
        chunk = sock.recv(4096)
        if not chunk:
            break
        buf.extend(chunk)
    sep = buf.find(b"\r\n\r\n")
    if sep == -1:
        return bytes(buf), b""
    return bytes(buf[: sep + 4]), bytes(buf[sep + 4 :])


class TestProxyWebSocket(unittest.TestCase):
    def test_server_first_ws_no_deadlock_bidirectional_and_strips_auth_headers(self) -> None:
        received_req: dict[str, bytes] = {}
        server_first_frame = _encode_ws_frame(b'{"type":"status","data":{"exec_info":{"queue_remaining":0}}}')
        client_frame = _encode_ws_frame(b"hello-binary", opcode=0x2)
        echo_reply = _encode_ws_frame(b"pong-from-comfy", opcode=0x1)

        def _upstream(conn: socket.socket) -> None:
            head, _ = _read_http_head(conn)
            received_req["head"] = head
            key = ""
            for line in head.decode("iso-8859-1").split("\r\n"):
                if line.lower().startswith("sec-websocket-key:"):
                    key = line.split(":", 1)[1].strip()
            accept = _ws_accept(key)
            # Send 101 AND immediate server-first frame in the SAME write (ComfyUI behavior!).
            resp = (
                "HTTP/1.1 101 Switching Protocols\r\n"
                "Upgrade: websocket\r\n"
                "Connection: Upgrade\r\n"
                f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
            ).encode("ascii") + server_first_frame
            conn.sendall(resp)
            got = conn.recv(4096)
            received_req["client_frame"] = got
            conn.sendall(echo_reply)

        with tempfile.TemporaryDirectory() as td:
            for transport, sock_path in (("unix", Path(td) / "up.sock"), ("tcp", None)):
                with self.subTest(transport=transport):
                    up = _UnixUpstream(sock_path, _upstream)
                    statuses: list[int] = []
                    httpd, port, _ = _start_proxy_server(up.upstream, statuses=statuses)
                    try:
                        cli = socket.create_connection(("127.0.0.1", port), timeout=3.0)
                        try:
                            ws_key = base64.b64encode(b"0123456789abcdef").decode("ascii")
                            req_raw = (
                                "GET /ws?clientId=abc HTTP/1.1\r\n"
                                f"Host: 127.0.0.1:{port}\r\n"
                                f"Origin: http://127.0.0.1:{port}\r\n"
                                "Upgrade: websocket\r\n"
                                "Connection: Upgrade\r\n"
                                f"Sec-WebSocket-Key: {ws_key}\r\n"
                                "Sec-WebSocket-Version: 13\r\n"
                                "Authorization: Bearer secret-token\r\n"
                                "X-Api-Key: secret-key\r\n\r\n"
                            ).encode("ascii")
                            cli.sendall(req_raw)
                            # B3: Client waits for server-first frame BEFORE sending anything (rfile.peek would deadlock!).
                            head, trailing = _read_http_head(cli)
                            self.assertIn(b"101 Switching Protocols", head)
                            first_data = trailing
                            while len(first_data) < len(server_first_frame):
                                first_data += cli.recv(4096)
                            self.assertEqual(first_data, server_first_frame)

                            cli.sendall(client_frame)
                            reply = b""
                            while len(reply) < len(echo_reply):
                                reply += cli.recv(4096)
                            self.assertEqual(reply, echo_reply)
                        finally:
                            cli.close()

                        # Auth headers stripped; WS handshake headers preserved; the page's Host and Origin
                        # reach ComfyUI as sent (its origin check compares the two).
                        up_head = received_req["head"].decode("iso-8859-1")
                        self.assertIn("GET /ws?clientId=abc HTTP/1.1", up_head)
                        self.assertIn("Upgrade: websocket", up_head)
                        self.assertIn("Sec-WebSocket-Key:", up_head)
                        self.assertIn(f"Host: 127.0.0.1:{port}", up_head)
                        self.assertIn(f"Origin: http://127.0.0.1:{port}", up_head)
                        self.assertNotIn("secret-token", up_head)
                        self.assertNotIn("secret-key", up_head)
                        self.assertEqual(received_req["client_frame"], client_frame)
                    finally:
                        httpd.shutdown()
                        httpd.server_close()
                        up.close()

    def test_buffered_early_client_frame_forwarded_intact(self) -> None:
        early = _encode_ws_frame(b"early-client-frame")
        got_early = threading.Event()
        captured: dict[str, bytes] = {}

        def _upstream(conn: socket.socket) -> None:
            _read_http_head(conn)
            conn.sendall(
                b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n\r\n"
            )
            data = b""
            while len(data) < len(early):
                chunk = conn.recv(4096)
                if not chunk:
                    break
                data += chunk
            captured["early"] = data
            got_early.set()
            conn.sendall(data)

        with tempfile.TemporaryDirectory() as td:
            sock_path = Path(td) / "up.sock"
            up = _UnixUpstream(sock_path, _upstream)
            httpd, port, _ = _start_proxy_server(sock_path)
            try:
                cli = socket.create_connection(("127.0.0.1", port), timeout=3.0)
                try:
                    # Send HTTP upgrade AND early WS frame back-to-back in a single TCP segment.
                    packet = (
                        f"GET /ws HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
                        "Upgrade: websocket\r\nConnection: Upgrade\r\n"
                        "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
                        "Sec-WebSocket-Version: 13\r\n\r\n"
                    ).encode("ascii") + early
                    cli.sendall(packet)
                    head, trailing = _read_http_head(cli)
                    self.assertIn(b"101 Switching Protocols", head)
                    echo = trailing
                    while len(echo) < len(early):
                        echo += cli.recv(4096)
                    self.assertTrue(got_early.wait(timeout=2.0))
                    self.assertEqual(captured["early"], early)
                    self.assertEqual(echo, early)
                finally:
                    cli.close()
            finally:
                httpd.shutdown()
                httpd.server_close()
                up.close()

    def test_idle_select_timeout_keeps_ws_open_during_long_render(self) -> None:
        frame = _encode_ws_frame(b"after-idle-render")

        def _upstream(conn: socket.socket) -> None:
            _read_http_head(conn)
            conn.sendall(
                b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n\r\n"
            )
            # Wait across multiple select_timeout intervals (0.04s) before sending result.
            time.sleep(0.15)
            conn.sendall(frame)

        with tempfile.TemporaryDirectory() as td:
            sock_path = Path(td) / "up.sock"
            up = _UnixUpstream(sock_path, _upstream)
            httpd, port, _ = _start_proxy_server(sock_path, select_timeout=0.04)
            try:
                cli = socket.create_connection(("127.0.0.1", port), timeout=3.0)
                try:
                    cli.sendall(
                        f"GET /ws HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
                        "Upgrade: websocket\r\nConnection: Upgrade\r\n\r\n".encode("ascii")
                    )
                    head, trailing = _read_http_head(cli)
                    self.assertIn(b"101 Switching Protocols", head)
                    got = trailing
                    while len(got) < len(frame):
                        chunk = cli.recv(4096)
                        self.assertTrue(chunk, "WS closed prematurely during idle select timeout")
                        got += chunk
                    self.assertEqual(got, frame)
                finally:
                    cli.close()
            finally:
                httpd.shutdown()
                httpd.server_close()
                up.close()

    def test_non_101_with_content_length_returns_fast_despite_upstream_keepalive(self) -> None:
        release_upstream = threading.Event()

        def _upstream(conn: socket.socket) -> None:
            _read_http_head(conn)
            body = b"forbidden-ws"
            resp = (
                "HTTP/1.1 403 Forbidden\r\n"
                "Connection: keep-alive\r\n"
                f"Content-Length: {len(body)}\r\n\r\n"
            ).encode("ascii") + body
            conn.sendall(resp)
            # Simulate aiohttp keeping the socket open for 10s!
            release_upstream.wait(timeout=10.0)

        with tempfile.TemporaryDirectory() as td:
            sock_path = Path(td) / "up.sock"
            up = _UnixUpstream(sock_path, _upstream)
            statuses: list[int] = []
            httpd, port, _ = _start_proxy_server(sock_path, statuses=statuses)
            try:
                t0 = time.monotonic()
                cli = socket.create_connection(("127.0.0.1", port), timeout=3.0)
                try:
                    cli.sendall(
                        f"GET /ws HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
                        "Upgrade: websocket\r\nConnection: Upgrade\r\n\r\n".encode("ascii")
                    )
                    head, body = _read_http_head(cli)
                    while len(body) < len(b"forbidden-ws"):
                        body += cli.recv(4096)
                    elapsed = time.monotonic() - t0
                    self.assertIn(b"403 Forbidden", head)
                    self.assertEqual(body, b"forbidden-ws")
                    self.assertLess(elapsed, 1.5)
                finally:
                    cli.close()
            finally:
                release_upstream.set()
                httpd.shutdown()
                httpd.server_close()
                up.close()

    def test_peer_eof_closes_both_sides_immediately(self) -> None:
        def _upstream(conn: socket.socket) -> None:
            _read_http_head(conn)
            conn.sendall(
                b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n\r\n"
            )
            # Close upstream immediately after 101.

        with tempfile.TemporaryDirectory() as td:
            sock_path = Path(td) / "up.sock"
            up = _UnixUpstream(sock_path, _upstream)
            httpd, port, _ = _start_proxy_server(sock_path)
            try:
                cli = socket.create_connection(("127.0.0.1", port), timeout=2.0)
                try:
                    cli.sendall(
                        f"GET /ws HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
                        "Upgrade: websocket\r\nConnection: Upgrade\r\n\r\n".encode("ascii")
                    )
                    head, trailing = _read_http_head(cli)
                    self.assertIn(b"101 Switching Protocols", head)
                    self.assertEqual(trailing, b"")
                    eof = cli.recv(4096)
                    self.assertEqual(eof, b"")
                finally:
                    cli.close()
            finally:
                httpd.shutdown()
                httpd.server_close()
                up.close()

    def test_oversized_or_truncated_handshake_raises_upstream_protocol_error_502(self) -> None:
        self.assertTrue(issubclass(UpstreamProtocolError, UpstreamUnreachableError))

        def _oversized_upstream(conn: socket.socket) -> None:
            _read_http_head(conn)
            conn.sendall(
                b"HTTP/1.1 101 Switching Protocols\r\nX-Pad: "
                + b"A" * (MAX_WS_HEADER_BYTES + 1024)
                + b"\r\n\r\n"
            )

        with tempfile.TemporaryDirectory() as td:
            sock_path = Path(td) / "up.sock"
            up = _UnixUpstream(sock_path, _oversized_upstream)
            errors: list[Exception] = []
            httpd, port, _ = _start_proxy_server(sock_path, errors=errors)
            try:
                cli = socket.create_connection(("127.0.0.1", port), timeout=3.0)
                try:
                    cli.sendall(
                        f"GET /ws HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
                        "Upgrade: websocket\r\nConnection: Upgrade\r\n\r\n".encode("ascii")
                    )
                    head, _ = _read_http_head(cli)
                    self.assertIn(b"502", head)
                    self.assertTrue(any(isinstance(e, UpstreamProtocolError) for e in errors))
                finally:
                    cli.close()
            finally:
                httpd.shutdown()
                httpd.server_close()
                up.close()

    def test_unreachable_socket_returns_502_via_upstream_unreachable_error(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            missing = Path(td) / "missing.sock"
            errors: list[Exception] = []
            httpd, port, _ = _start_proxy_server(missing, errors=errors)
            try:
                cli = socket.create_connection(("127.0.0.1", port), timeout=2.0)
                try:
                    cli.sendall(
                        f"GET /ws HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
                        "Upgrade: websocket\r\nConnection: Upgrade\r\n\r\n".encode("ascii")
                    )
                    head, _ = _read_http_head(cli)
                    self.assertIn(b"502", head)
                    self.assertTrue(any(isinstance(e, UpstreamUnreachableError) for e in errors))
                finally:
                    cli.close()
            finally:
                httpd.shutdown()
                httpd.server_close()


if __name__ == "__main__":
    unittest.main()
