"""The keep-alive rule every HTTP server here uses (manager/http_handler.py): an idle connection reset
is not an error; a reset in the middle of a request is reported."""

from __future__ import annotations

import socket
import struct
import sys
import threading
import unittest
from typing import Any

from manager.gateway import ThreadingHTTPServer
from manager.http_handler import KeepAliveHandler


class _Handler(KeepAliveHandler):
    timeout = 5.0

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _reply(self, body: bytes) -> None:
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        self._reply(b"ok")

    def do_POST(self) -> None:
        self._reply(self.rfile.read(int(self.headers["Content-Length"])))


class TestKeepAliveHandler(unittest.TestCase):
    def setUp(self) -> None:
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.errors: list[BaseException | None] = []
        self.finished = threading.Event()
        shutdown_request = self.httpd.shutdown_request

        def finish(request: Any) -> None:
            shutdown_request(request)
            self.finished.set()

        # What socketserver would report (handle_error prints it) and when a connection is done.
        self.httpd.handle_error = lambda _request, _addr: self.errors.append(sys.exc_info()[1])  # type: ignore[method-assign]
        self.httpd.shutdown_request = finish  # type: ignore[method-assign]
        self.thread = threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        self.thread.start()
        self.port = int(self.httpd.server_address[1])

    def tearDown(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()

    def _connect(self) -> socket.socket:
        return socket.create_connection(("127.0.0.1", self.port), timeout=5)

    @staticmethod
    def _reset(sock: socket.socket) -> None:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))  # close with a reset
        sock.close()

    def test_reset_of_an_idle_kept_alive_connection_is_not_an_error(self) -> None:
        sock = self._connect()
        sock.sendall(f"GET / HTTP/1.1\r\nHost: 127.0.0.1:{self.port}\r\n\r\n".encode())
        reply = b""
        while not reply.endswith(b"\r\n\r\nok"):
            reply += sock.recv(4096)
        self.assertTrue(reply.startswith(b"HTTP/1.1 200"), reply)
        self._reset(sock)  # the server is waiting for the next request line
        self.assertTrue(self.finished.wait(5), "the server never finished the connection")
        self.assertEqual(self.errors, [])

    def test_reset_in_the_middle_of_a_request_is_reported(self) -> None:
        sock = self._connect()
        sock.sendall(f"POST / HTTP/1.1\r\nHost: 127.0.0.1:{self.port}\r\nContent-Length: 1000\r\n\r\n".encode() + b"x" * 10)
        self._reset(sock)  # the server is reading the body
        self.assertTrue(self.finished.wait(5), "the server never finished the connection")
        self.assertEqual([type(e) for e in self.errors], [ConnectionResetError])


if __name__ == "__main__":
    unittest.main()
