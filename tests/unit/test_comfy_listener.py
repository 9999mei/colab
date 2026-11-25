"""Unit tests for manager/comfy_listener.py: loopback guard, forwarding, 503 while unavailable."""

from __future__ import annotations

import http.client
import http.server
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from manager.comfy_listener import ComfyListener, check_request
from manager.http_handler import KeepAliveHandler
from tests.fixtures.fakes import start_unix_http_server


class _Upstream(http.server.BaseHTTPRequestHandler):
    """Fake ComfyUI: records each request's path, headers, and body."""

    seen: list[dict[str, Any]] = []
    protocol_version = "HTTP/1.1"

    def log_message(self, *_a: Any) -> None:
        return

    def _handle(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else b""
        type(self).seen.append({"method": self.command, "path": self.path, "headers": dict(self.headers.items()), "body": body})
        if (self.headers.get("Upgrade") or "").lower() == "websocket":
            raw = b"upstream saw the upgrade"
            self.send_response(400)
        else:
            raw = json.dumps({"ok": True, "path": self.path}).encode()
            self.send_response(200)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    do_GET = _handle
    do_POST = _handle


def _request(port: int, method: str, path: str, headers: dict[str, str], body: bytes | None = None) -> tuple[int, bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request(method, path, body=body, headers=headers)
        resp = conn.getresponse()
        return resp.status, resp.read()
    finally:
        conn.close()


class TestComfyListener(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        _Upstream.seen = []
        self.sock = Path(self._td.name) / "up.sock"
        self.upstream = start_unix_http_server(self.sock, _Upstream)
        self.listener = ComfyListener()
        self.port = self.listener.open()
        self.listener.set_forwarding(self.sock)

    def tearDown(self) -> None:
        self.listener.close()
        self.upstream.close()
        self._td.cleanup()

    def test_handler_follows_the_keep_alive_rule(self) -> None:
        assert self.listener._httpd is not None
        self.assertTrue(issubclass(self.listener._httpd.RequestHandlerClass, KeepAliveHandler))

    def test_guard_matrix(self) -> None:
        p = 8123
        ok = [
            {"Host": f"127.0.0.1:{p}"},
            {"Host": f"localhost:{p}"},
            {"Host": f"127.0.0.1:{p}", "Origin": f"http://127.0.0.1:{p}"},
            {"Host": f"LOCALHOST:{p}", "Origin": f"http://localhost:{p}"},
            {"Host": f"localhost:{p}", "Origin": f"http://localhost:{p}", "Upgrade": "websocket"},
        ]
        refused = [
            {"Host": f"evil.example:{p}"},
            {"Host": f"127.0.0.1:{p + 1}"},
            {"Host": f"192.168.1.5:{p}"},
            {"Host": f"127.0.0.1:{p}", "Origin": f"http://localhost:{p}"},  # cross-site for ComfyUI too
            {"Host": f"127.0.0.1:{p}", "Origin": "http://127.0.0.1:8766"},  # the manager page
            {"Host": f"127.0.0.1:{p}", "Origin": "null"},
            {"Host": f"127.0.0.1:{p}", "Upgrade": "websocket"},  # upgrade without Origin
        ]
        for headers in ok:
            self.assertIsNone(check_request(headers, p), headers)
        for headers in refused:
            self.assertIsNotNone(check_request(headers, p), headers)

    def test_forwards_whole_interface_with_host_origin_and_fetch_metadata_unchanged(self) -> None:
        p = self.port
        headers = {
            "Host": f"localhost:{p}",
            "Origin": f"http://localhost:{p}",
            "Sec-Fetch-Site": "same-origin",
            "Sec-Fetch-Mode": "cors",
            "Content-Type": "application/json",
        }
        st, raw = _request(p, "POST", "/api/prompt?x=1", headers, b'{"prompt": {}}')
        self.assertEqual(st, 200)
        self.assertEqual(json.loads(raw)["path"], "/api/prompt?x=1")
        got = _Upstream.seen[-1]
        self.assertEqual(got["body"], b'{"prompt": {}}')
        for name in ("Host", "Origin", "Sec-Fetch-Site", "Sec-Fetch-Mode"):
            self.assertEqual(got["headers"].get(name), headers[name], name)

        st_page, _ = _request(p, "GET", "/", {"Host": f"127.0.0.1:{p}", "Sec-Fetch-Site": "same-site"})
        self.assertEqual(st_page, 200)
        self.assertEqual(_Upstream.seen[-1]["headers"]["Sec-Fetch-Site"], "same-site")

    def test_refusals_never_reach_the_instance(self) -> None:
        p = self.port
        st, raw = _request(p, "POST", "/api/prompt", {"Host": f"127.0.0.1:{p}", "Origin": "http://127.0.0.1:8766"}, b"{}")
        self.assertEqual(st, 403)
        self.assertIn("Origin", raw.decode("utf-8"))
        st_ws, _ = _request(p, "GET", "/ws?clientId=x", {"Host": f"127.0.0.1:{p}", "Upgrade": "websocket", "Connection": "Upgrade"})
        self.assertEqual(st_ws, 403)
        self.assertEqual(_Upstream.seen, [])

    def test_websocket_upgrade_with_own_origin_is_forwarded(self) -> None:
        p = self.port
        headers = {
            "Host": f"127.0.0.1:{p}",
            "Origin": f"http://127.0.0.1:{p}",
            "Upgrade": "websocket",
            "Connection": "Upgrade",
            "Sec-WebSocket-Key": "dGhlIHNhbXBsZSBub25jZQ==",
            "Sec-WebSocket-Version": "13",
        }
        st, raw = _request(p, "GET", "/ws?clientId=tab-1", headers)
        self.assertEqual((st, raw), (400, b"upstream saw the upgrade"))
        got = _Upstream.seen[-1]
        self.assertEqual(got["path"], "/ws?clientId=tab-1")
        self.assertEqual(got["headers"]["Origin"], f"http://127.0.0.1:{p}")
        self.assertEqual(got["headers"]["Upgrade"], "websocket")

    def test_unavailable_answers_503_on_the_same_port_then_forwards_again(self) -> None:
        p = self.port
        self.listener.set_unavailable("ComfyUI 当前状态为 reconnecting，暂不可用")
        st, raw = _request(p, "GET", "/", {"Host": f"127.0.0.1:{p}"})
        self.assertEqual(st, 503)
        self.assertIn("reconnecting", raw.decode("utf-8"))
        self.assertIsNone(self.listener.forwarding_to)
        self.listener.set_forwarding(self.sock)
        self.assertEqual(self.listener.port, p)
        self.assertEqual(_request(p, "GET", "/", {"Host": f"127.0.0.1:{p}"})[0], 200)

    def test_gone_socket_is_502_and_close_releases_the_port(self) -> None:
        p = self.port
        self.listener.set_forwarding(Path(self._td.name) / "gone.sock")
        st, raw = _request(p, "GET", "/", {"Host": f"127.0.0.1:{p}"})
        self.assertEqual(st, 502)
        self.assertIn("不可达", raw.decode("utf-8"))
        self.listener.close()
        with self.assertRaises(OSError):
            _request(p, "GET", "/", {"Host": f"127.0.0.1:{p}"})
        with self.assertRaises(RuntimeError):
            _ = self.listener.port


if __name__ == "__main__":
    unittest.main()
