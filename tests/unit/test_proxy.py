"""Unit tests for manager/proxy.py (SSE streaming, disconnect semantics, headers, chunked upload)."""

from __future__ import annotations

import http.client
import http.server
import json
import socket
import socketserver
import tempfile
import threading
import unittest
from pathlib import Path

from manager.proxy import ProxyRequest, TcpUpstream, UpstreamHTTPConnection, UpstreamUnreachableError, forward
from tests.fixtures.fakes import start_silent_unix_server, start_tcp_http_server, start_unix_http_server


class _ProxyTCPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def _start_proxy_server(sock_path: Path, drop_headers: set[str], connect_timeout: float = 10.0):
    class _Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args) -> None:
            return

        def _handle(self) -> None:
            te = (self.headers.get("Transfer-Encoding") or "").lower()
            cl_raw = self.headers.get("Content-Length")
            cl = int(cl_raw) if cl_raw is not None else None
            req = ProxyRequest(
                method=self.command,
                target_path=self.path,
                headers=list(self.headers.items()),
                body_stream=self.rfile,
                content_length=cl,
                chunked_request="chunked" in te,
            )
            try:
                forward(sock_path, req, self, drop_headers=drop_headers, connect_timeout=connect_timeout)
            except UpstreamUnreachableError as exc:
                body = json.dumps({"error": str(exc)}).encode("utf-8")
                self.send_response(502)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        do_GET = _handle
        do_POST = _handle

    srv = _ProxyTCPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    t.start()
    return srv, port, t


class TestProxy(unittest.TestCase):
    def test_a_tcp_upstream_is_a_bare_http_origin(self) -> None:
        self.assertEqual(TcpUpstream.from_url("http://127.0.0.1:8188"), TcpUpstream("127.0.0.1", 8188))
        self.assertEqual(TcpUpstream.from_url(" http://LocalHost:9/ "), TcpUpstream("localhost", 9))  # host in lower case, one slash allowed
        self.assertEqual(TcpUpstream.from_url("http://192.168.1.5"), TcpUpstream("192.168.1.5", 80))
        self.assertEqual(TcpUpstream("10.0.0.2", 8188).url, "http://10.0.0.2:8188")
        for bad, why in (
            ("https://127.0.0.1:8188", "http://"),
            ("127.0.0.1:8188", "http://"),
            ("http://", "主机名"),
            ("http://user:pw@127.0.0.1:8188", "用户名"),
            ("http://127.0.0.1:8188/api", "路径"),
            ("http://127.0.0.1:8188?x=1", "查询"),
            ("http://127.0.0.1:8188#top", "片段"),
            ("http://127.0.0.1:0", "端口"),
            ("http://127.0.0.1:99999", "99999"),
            ("http://127.0.0.1:abc", "地址无效"),
        ):
            with self.subTest(url=bad), self.assertRaisesRegex(ValueError, why):
                TcpUpstream.from_url(bad)

    def test_a_forward_to_a_tcp_upstream_keeps_the_pages_host_and_origin_and_streams_both_ways(self) -> None:
        seen: dict[str, object] = {}

        class _Comfy(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args) -> None:
                return

            def do_POST(self) -> None:
                body = self.rfile.read(int(self.headers["Content-Length"]))
                seen.update(host=self.headers["Host"], origin=self.headers["Origin"], path=self.path, body=body)
                self.send_response(200)
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                self.wfile.write(b"5\r\nsaved\r\n0\r\n\r\n")
                self.wfile.flush()

        comfy = start_tcp_http_server(_Comfy)
        psrv, port, pt = _start_proxy_server(comfy.upstream, drop_headers={"authorization"})
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request(
                "POST", "/upload/image?x=1", body=b"PNGDATA",
                headers={"Origin": f"http://127.0.0.1:{port}", "Authorization": "Bearer k"},
            )
            resp = conn.getresponse()
            self.assertEqual((resp.status, resp.read()), (200, b"saved"))
            conn.close()
            # Host and Origin reach ComfyUI as the page sent them (its origin check compares the two).
            self.assertEqual(seen, {"host": f"127.0.0.1:{port}", "origin": f"http://127.0.0.1:{port}", "path": "/upload/image?x=1", "body": b"PNGDATA"})
        finally:
            psrv.shutdown()
            psrv.server_close()
            pt.join(timeout=3)
            comfy.close()

        # Nothing listens there any more: the forward says where it tried.
        psrv, port, pt = _start_proxy_server(comfy.upstream, drop_headers=set())
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("GET", "/view")
            resp = conn.getresponse()
            self.assertEqual(resp.status, 502)
            self.assertIn(comfy.upstream.url, json.loads(resp.read())["error"])
            conn.close()
        finally:
            psrv.shutdown()
            psrv.server_close()
            pt.join(timeout=3)

    def test_a_bounded_request_to_an_instance_that_never_answers_ends_at_its_bound(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            silent = start_silent_unix_server(Path(td) / "busy.sock")
            conn = UpstreamHTTPConnection(silent.server.sock_path, timeout=0.2)
            try:
                conn.request("GET", "/system_stats", headers={"Host": "localhost"})
                with self.assertRaises(TimeoutError):
                    conn.getresponse()
            finally:
                conn.close()
                silent.close()

    def test_a_streaming_forward_outlasts_its_connect_bound(self) -> None:
        quiet = threading.Event()

        class _SlowStream(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args) -> None:
                return

            def do_GET(self) -> None:
                self.send_response(200)
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                self.wfile.write(b"1\r\na\r\n")
                self.wfile.flush()
                # Silent for well past the forward's 0.1 s connect bound, as a long render is.
                quiet.wait(timeout=0.5)
                self.wfile.write(b"1\r\nb\r\n0\r\n\r\n")
                self.wfile.flush()

        with tempfile.TemporaryDirectory() as td:
            sock = Path(td) / "up.sock"
            up = start_unix_http_server(sock, _SlowStream)
            psrv, port, pt = _start_proxy_server(sock, drop_headers=set(), connect_timeout=0.1)
            try:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                conn.request("GET", "/view")
                resp = conn.getresponse()
                self.assertEqual((resp.status, resp.read()), (200, b"ab"))
                conn.close()
            finally:
                psrv.shutdown()
                psrv.server_close()
                pt.join(timeout=3)
                up.close()

    def test_sse_first_chunk_arrives_before_upstream_finishes(self) -> None:
        release_second = threading.Event()

        class _SseHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args) -> None:
                return

            def do_GET(self) -> None:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                c1 = b"data: chunk-1\n\n"
                self.wfile.write(f"{len(c1):x}\r\n".encode() + c1 + b"\r\n")
                self.wfile.flush()
                # Hold upstream open until client confirms chunk-1 arrived!
                release_second.wait(timeout=5)
                c2 = b"data: chunk-2\n\n"
                self.wfile.write(f"{len(c2):x}\r\n".encode() + c2 + b"\r\n0\r\n\r\n")
                self.wfile.flush()

        with tempfile.TemporaryDirectory() as td:
            sock = Path(td) / "up.sock"
            up = start_unix_http_server(sock, _SseHandler)
            psrv, port, pt = _start_proxy_server(sock, drop_headers=set())
            try:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                conn.request("GET", "/v1/stream")
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                first = resp.read1(4096)
                self.assertIn(b"chunk-1", first)
                self.assertNotIn(b"chunk-2", first)
                # Now release chunk-2; proves chunk-1 arrived BEFORE upstream ended!
                release_second.set()
                rest = resp.read()
                self.assertIn(b"chunk-2", rest)
                conn.close()
            finally:
                release_second.set()
                psrv.shutdown()
                psrv.server_close()
                pt.join(timeout=3)
                up.close()

    def test_client_disconnect_closes_upstream_connection(self) -> None:
        upstream_closed = threading.Event()
        chunk1_sent = threading.Event()

        class _SlowStreamHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args) -> None:
                return

            def do_GET(self) -> None:
                self.send_response(200)
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                payload = b"x" * 16384
                frame = f"{len(payload):x}\r\n".encode() + payload + b"\r\n"
                try:
                    self.wfile.write(frame)
                    self.wfile.flush()
                    chunk1_sent.set()
                    for _ in range(200):
                        self.wfile.write(frame)
                        self.wfile.flush()
                except OSError:
                    self.close_connection = True
                    upstream_closed.set()

        with tempfile.TemporaryDirectory() as td:
            sock = Path(td) / "up.sock"
            up = start_unix_http_server(sock, _SlowStreamHandler)
            psrv, port, pt = _start_proxy_server(sock, drop_headers=set())
            try:
                cli = socket.create_connection(("127.0.0.1", port), timeout=5)
                cli.sendall(b"GET /stream HTTP/1.1\r\nHost: localhost\r\n\r\n")
                data = cli.recv(4096)
                self.assertTrue(len(data) > 0)
                # Abruptly disconnect client.
                cli.close()
                self.assertTrue(
                    upstream_closed.wait(timeout=3),
                    "upstream handler should observe closed connection after client disconnects",
                )
            finally:
                psrv.shutdown()
                psrv.server_close()
                pt.join(timeout=3)
                up.close()

    def test_upstream_midstream_drop_omits_terminating_chunk(self) -> None:
        class _DropHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args) -> None:
                return

            def do_GET(self) -> None:
                raw = (
                    b"HTTP/1.1 200 OK\r\n"
                    b"Transfer-Encoding: chunked\r\n"
                    b"Content-Type: text/event-stream\r\n\r\n"
                    b"c\r\ndata: part1\n\r\n"
                )
                self.connection.sendall(raw)
                # Close abruptly WITHOUT writing terminating 0\r\n\r\n.
                self.close_connection = True

        with tempfile.TemporaryDirectory() as td:
            sock = Path(td) / "up.sock"
            up = start_unix_http_server(sock, _DropHandler)
            psrv, port, pt = _start_proxy_server(sock, drop_headers=set())
            try:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                conn.request("GET", "/drop")
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                with self.assertRaises(http.client.IncompleteRead) as ctx:
                    resp.read()
                self.assertIn(b"part1", ctx.exception.partial)
                conn.close()
            finally:
                psrv.shutdown()
                psrv.server_close()
                pt.join(timeout=3)
                up.close()

    def test_drops_only_caller_specified_headers_and_preserves_host(self) -> None:
        seen_headers: dict[str, str] = {}

        class _EchoHeadersHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args) -> None:
                return

            def do_GET(self) -> None:
                for k, v in self.headers.items():
                    seen_headers[k.lower()] = v
                body = b'{"ok":true}'
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        with tempfile.TemporaryDirectory() as td:
            sock = Path(td) / "up.sock"
            up = start_unix_http_server(sock, _EchoHeadersHandler)
            psrv, port, pt = _start_proxy_server(
                sock, drop_headers={"authorization", "x-api-key", "x-custom-drop"}
            )
            try:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                conn.request(
                    "GET",
                    "/echo",
                    headers={
                        "Host": "lan-client.example:8000",
                        "Authorization": "Bearer secret",
                        "X-Api-Key": "secret2",
                        "X-Custom-Drop": "gone",
                        "X-Keep-Me": "stay",
                    },
                )
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                resp.read()
                conn.close()
            finally:
                psrv.shutdown()
                psrv.server_close()
                pt.join(timeout=3)
                up.close()

        self.assertNotIn("authorization", seen_headers)
        self.assertNotIn("x-api-key", seen_headers)
        self.assertNotIn("x-custom-drop", seen_headers)
        self.assertEqual(seen_headers.get("x-keep-me"), "stay")
        self.assertEqual(seen_headers.get("host"), "lan-client.example:8000")

    def test_chunked_request_body_streamed_through(self) -> None:
        received_body = bytearray()

        class _UploadHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args) -> None:
                return

            def do_POST(self) -> None:
                te = (self.headers.get("Transfer-Encoding") or "").lower()
                assert "chunked" in te, f"expected chunked TE, got {te!r}"
                while True:
                    line = self.rfile.readline()
                    sz = int(line.split(b";", 1)[0].strip(), 16)
                    if sz == 0:
                        self.rfile.readline()
                        break
                    received_body.extend(self.rfile.read(sz))
                    self.rfile.read(2)
                resp_b = bytes(received_body)
                self.send_response(200)
                self.send_header("Content-Length", str(len(resp_b)))
                self.end_headers()
                self.wfile.write(resp_b)

        with tempfile.TemporaryDirectory() as td:
            sock = Path(td) / "up.sock"
            up = start_unix_http_server(sock, _UploadHandler)
            psrv, port, pt = _start_proxy_server(sock, drop_headers=set())
            try:
                cli = socket.create_connection(("127.0.0.1", port), timeout=5)
                raw_req = (
                    b"POST /image/upload HTTP/1.1\r\n"
                    b"Host: localhost\r\n"
                    b"Transfer-Encoding: chunked\r\n\r\n"
                    b"5\r\nhello\r\n"
                    b"6\r\n-world\r\n"
                    b"0\r\n\r\n"
                )
                cli.sendall(raw_req)
                raw_resp = b""
                while b"hello-world" not in raw_resp:
                    chunk = cli.recv(4096)
                    if not chunk:
                        break
                    raw_resp += chunk
                cli.close()
                self.assertIn(b"hello-world", raw_resp)
                self.assertEqual(bytes(received_body), b"hello-world")
            finally:
                psrv.shutdown()
                psrv.server_close()
                pt.join(timeout=3)
                up.close()

    def test_content_length_preserved_and_unreachable_socket_raises(self) -> None:
        class _FixedHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args) -> None:
                return

            def do_GET(self) -> None:
                body = b"fixed-payload-123"
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Content-Type", "application/octet-stream")
                self.end_headers()
                self.wfile.write(body)

        with tempfile.TemporaryDirectory() as td:
            sock = Path(td) / "up.sock"
            up = start_unix_http_server(sock, _FixedHandler)
            psrv, port, pt = _start_proxy_server(sock, drop_headers=set())
            try:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                conn.request("GET", "/fixed")
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                self.assertEqual(resp.getheader("Content-Length"), "17")
                self.assertEqual(resp.read(), b"fixed-payload-123")
                conn.close()
            finally:
                psrv.shutdown()
                psrv.server_close()
                pt.join(timeout=3)
                up.close()

            # Forwarding to non-existent socket raises UpstreamUnreachableError.
            missing_sock = Path(td) / "missing.sock"
            req = ProxyRequest(method="GET", target_path="/x", headers=[])
            with self.assertRaises(UpstreamUnreachableError):
                forward(missing_sock, req, None, drop_headers=set())  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
