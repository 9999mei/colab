"""Unit tests for manager/local_listener.py over real sockets: admission by arrival address, the request rule on
every request, and closing the open LAN connections. The LAN cases connect through this machine's private IPv4
address, so the arrival address is a real one; they fail, not skip, when the machine has none."""

from __future__ import annotations

import contextlib
import errno
import http.server
import io
import socket
import struct
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any

from manager import local_access, proxy
from manager.gateway import WS_DROP_HEADERS
from manager.local_listener import LocalHandler, LocalHTTPServer
from manager.proxy import ProxyRequest
from tests.fixtures.fakes import start_unix_http_server
from tests.fixtures.lan import WAIT_S, WS_HEADERS, RawClient, private_ip


class _Listener:
    """A LocalHTTPServer on 0.0.0.0:0 whose handler serves "/", a stream, a WebSocket bridge, and a closing."""

    def __init__(self, ws_upstream: Path | None = None) -> None:
        self.lan_on = False
        self.stream_started = threading.Event()
        self.stream_ended = threading.Event()
        self.request_done = threading.Event()
        self.answering = threading.Event()
        self.client_gone = threading.Event()
        self.finished = threading.Event()
        self.errors: list[str] = []
        listener = self

        class Handler(LocalHandler):
            timeout = 60.0  # longer than every wait below, so only a closing can end a connection in time

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def handle_one_request(self) -> None:
                super().handle_one_request()  # the answer, then LocalHandler's check after it
                listener.request_done.set()

            def finish(self) -> None:
                super().finish()
                listener.finished.set()

            def _text(self, status: int, text: str) -> None:
                raw = text.encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                try:
                    self._route()
                except Exception as exc:  # noqa: BLE001 - the page dispatcher's catch-all: answer 500
                    listener.errors.append(type(exc).__name__)
                    self._text(500, f"内部错误：{exc}")

            def _route(self) -> None:
                upgrade = (self.headers.get("Upgrade") or "").lower() == "websocket"
                reason = self.refusal(origin_required=upgrade)
                if reason is not None:
                    self.close_connection = True
                    self._text(403, reason)
                    return
                if self.path == "/stream":
                    self._stream()
                elif self.path == "/ws":
                    assert ws_upstream is not None
                    req = ProxyRequest(method="GET", target_path=self.path, headers=list(self.headers.items()))
                    proxy.forward_websocket(ws_upstream, req, self, drop_headers=WS_DROP_HEADERS)
                    self.close_connection = True
                elif self.path == "/big":
                    self.send_response(200)
                    self.send_header("Content-Length", str(1024 * 65536))
                    self.end_headers()
                    listener.answering.set()
                    listener.client_gone.wait(WAIT_S)  # the client has reset the connection by now
                    for _ in range(1024):
                        self.wfile.write(b"x" * 65536)
                elif self.path == "/switch-off":
                    # What the page's switch does: off first, then every OTHER LAN connection, then the answer.
                    listener.lan_on = False
                    self.server.close_lan_connections(keep=self.connection)
                    self._text(200, "off")
                else:
                    self._text(200, "ok")

            def _stream(self) -> None:
                self.send_response(200)
                self.end_headers()
                listener.stream_started.set()
                chunk = b"x" * 65536
                try:
                    while True:  # until the connection is gone; the client never reads, so this blocks in send
                        self.wfile.write(chunk)
                except OSError:
                    listener.stream_ended.set()
                    self.close_connection = True

        self.server = LocalHTTPServer(("0.0.0.0", 0), Handler, lan_enabled=lambda: listener.lan_on)
        self.port = self.server.server_address[1]
        self._thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self._thread.join(timeout=WAIT_S)


class TestLocalListener(unittest.TestCase):
    def setUp(self) -> None:
        self.ip = private_ip()
        self.listener = _Listener()
        self.addCleanup(self.listener.close)

    def client(self, address: str) -> RawClient:
        c = RawClient(address, self.listener.port)
        self.addCleanup(c.close)
        return c

    def test_off_a_lan_connection_gets_no_answer_and_loopback_is_served(self) -> None:
        self.assertIsNone(self.client(self.ip).get("/"))
        self.assertEqual(self.client("127.0.0.1").get("/"), (200, b"ok"))

    def test_on_lan_is_served_and_the_request_rule_applies(self) -> None:
        self.listener.lan_on = True
        self.assertEqual(self.client(self.ip).get("/"), (200, b"ok"))
        port = self.listener.port
        expected = local_access.refusal(self.ip, port, f"localhost:{port}", None, True, origin_required=False)
        assert expected is not None
        self.assertEqual(
            self.client(self.ip).get("/", host=f"localhost:{port}"), (403, expected.encode("utf-8"))
        )

    def test_the_setting_is_read_again_for_every_request(self) -> None:
        self.listener.lan_on = True
        c = self.client(self.ip)
        self.assertEqual(c.get("/"), (200, b"ok"))
        # The check after an answer runs once the client already has it: wait for it, so it saw "on" and
        # kept the connection; then no closing, so only the per-request rule can refuse the next request.
        self.assertTrue(self.listener.request_done.wait(WAIT_S))
        self.listener.lan_on = False
        self.assertEqual(c.get("/"), (403, local_access.NOT_SERVED.encode("utf-8")))
        self.assertTrue(c.ended_by_server())

    def test_closing_ends_an_idle_kept_alive_lan_connection_and_spares_loopback(self) -> None:
        self.listener.lan_on = True
        lan, loop = self.client(self.ip), self.client("127.0.0.1")
        self.assertEqual(lan.get("/"), (200, b"ok"))
        self.assertEqual(loop.get("/"), (200, b"ok"))
        self.listener.server.close_lan_connections()
        self.assertTrue(lan.ended_by_server())
        self.assertEqual(loop.get("/"), (200, b"ok"))

    def test_closing_ends_a_lan_connection_that_never_sent_a_byte(self) -> None:
        self.listener.lan_on = True
        silent = self.client(self.ip)
        # Connections are accepted in arrival order, so once this one is answered `silent` has been admitted.
        self.assertEqual(self.client(self.ip).get("/"), (200, b"ok"))
        self.listener.server.close_lan_connections()
        self.assertTrue(silent.ended_by_server())

    def test_closing_ends_a_streamed_answer(self) -> None:
        self.listener.lan_on = True
        self.client(self.ip).send("GET", "/stream")
        self.assertTrue(self.listener.stream_started.wait(WAIT_S))
        self.listener.server.close_lan_connections()
        self.assertTrue(self.listener.stream_ended.wait(WAIT_S), "the streamed answer outlived the closing")

    def test_the_caller_is_answered_then_closed_after_every_other_lan_connection(self) -> None:
        self.listener.lan_on = True
        other = self.client(self.ip)
        self.assertEqual(other.get("/"), (200, b"ok"))
        caller = self.client(self.ip)
        self.assertEqual(caller.get("/switch-off"), (200, b"off"))
        self.assertTrue(other.ended_by_server())
        self.assertTrue(caller.ended_by_server())
        self.assertIsNone(self.client(self.ip).get("/"))


    def test_one_socket_failing_to_shut_leaves_no_other_open(self) -> None:
        self.listener.lan_on = True

        class Unshuttable:
            """Admitted first, so the closing meets its error before the real connection."""

            def getsockname(self) -> tuple[str, int]:
                return ("10.0.0.5", 1)

            def shutdown(self, _how: int) -> None:
                raise OSError(errno.EBADF, "Bad file descriptor")

            def close(self) -> None:
                return

        broken = Unshuttable()
        self.assertTrue(self.listener.server.verify_request(broken, ("10.0.0.6", 2)))  # type: ignore[arg-type]
        self.addCleanup(self.listener.server.shutdown_request, broken)  # type: ignore[arg-type]
        lan = self.client(self.ip)
        self.assertEqual(lan.get("/"), (200, b"ok"))
        with self.assertRaises(OSError) as ctx:
            self.listener.server.close_lan_connections()
        self.assertEqual(ctx.exception.errno, errno.EBADF)
        self.assertTrue(lan.ended_by_server())

class TestPeerGoneMidAnswer(unittest.TestCase):
    def test_a_peer_gone_in_the_middle_of_an_answer_ends_the_connection_quietly(self) -> None:
        listener = _Listener()
        self.addCleanup(listener.close)
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            sock = socket.create_connection(("127.0.0.1", listener.port), timeout=WAIT_S)
            sock.sendall(f"GET /big HTTP/1.1\r\nHost: 127.0.0.1:{listener.port}\r\n\r\n".encode())
            self.assertTrue(listener.answering.wait(WAIT_S))
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))  # close with a reset
            sock.close()
            listener.client_gone.set()
            self.assertTrue(listener.finished.wait(WAIT_S), "the handler thread did not end")
        self.assertEqual(listener.errors, ["PeerGone"])  # the catch-all met it once; its 500 wrote nothing
        self.assertEqual(stderr.getvalue(), "")
        after = RawClient("127.0.0.1", listener.port)
        self.addCleanup(after.close)
        self.assertEqual(after.get("/"), (200, b"ok"))


class TestLocalListenerWebSocket(unittest.TestCase):
    def test_closing_ends_a_bridged_websocket_on_both_sides(self) -> None:
        ip = private_ip()
        upstream_eof = threading.Event()

        class Upstream(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_a: Any) -> None:
                return

            def do_GET(self) -> None:
                self.send_response(101, "Switching Protocols")
                self.send_header("Upgrade", "websocket")
                self.send_header("Connection", "Upgrade")
                self.end_headers()
                while self.connection.recv(4096):
                    pass
                upstream_eof.set()
                self.close_connection = True

        with tempfile.TemporaryDirectory() as td:
            upstream = start_unix_http_server(Path(td) / "ws.sock", Upstream)
            self.addCleanup(upstream.close)
            listener = _Listener(ws_upstream=upstream.sock_path)
            self.addCleanup(listener.close)
            listener.lan_on = True
            client = RawClient(ip, listener.port)
            self.addCleanup(client.close)
            answer = client.get("/ws", headers=f"{WS_HEADERS}Origin: http://{client.host}\r\n")
            self.assertEqual(answer, (101, b""))
            listener.server.close_lan_connections()
            self.assertTrue(client.ended_by_server())
            self.assertTrue(upstream_eof.wait(WAIT_S), "the bridge kept the instance side open")


if __name__ == "__main__":
    unittest.main()
