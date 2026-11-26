"""Unit tests for manager/gateway.py (auth, /v1 & prefix routing, 404/503, logs, held port, address reuse)."""

from __future__ import annotations

import http.client
import http.server
import json
import socket
import stat
import tempfile
import threading
import unittest
from pathlib import Path

from manager.catalog import CatalogStore
from manager.contract import ModelKind, ROUTE_PREFIX, RouteState
from manager.gateway import GatewayKeyStore, GatewayServer, PortInUseError, ThreadingHTTPServer
from manager.http_handler import KeepAliveHandler
from manager.procs import NO_VISIBLE_LISTENER, PortHolder
from manager.routes import RouteTarget, RoutesSnapshot
from tests.fixtures.catalog import PROJECT_ROOT, write_catalog_copy
from tests.fixtures.fakes import start_unix_http_server


def _snapshot_from_targets(targets: list[RouteTarget]) -> RoutesSnapshot:
    by_key = {(t.kind, t.served_name): t for t in targets}
    views = tuple(t.to_view() for t in targets)
    llm_models = tuple(
        {
            "id": t.served_name,
            "object": "model",
            "created": t.created,
            "owned_by": "colab-manager",
            "max_model_len": t.max_model_len,
        }
        for t in targets
        if t.kind == ModelKind.llm and t.forwardable
    )
    return RoutesSnapshot(targets_by_key=by_key, views=views, llm_models=llm_models)


class TestGateway(unittest.TestCase):
    def _start_gw(
        self,
        td: Path,
        *,
        routes_ref: list[RoutesSnapshot],
        max_body: int = 1024 * 1024,
        access_logs: list[tuple[str, str]] | None = None,
        log_event: threading.Event | None = None,
    ):
        cat_path = write_catalog_copy(td / "models.json")
        cat_store = CatalogStore(cat_path, PROJECT_ROOT)
        cat_store.reload()
        ks = GatewayKeyStore(td / "gateway.key")
        logs = access_logs if access_logs is not None else []

        def _on_log(mid: str, line: str) -> None:
            logs.append((mid, line))
            if log_event is not None:
                log_event.set()

        gw = GatewayServer(
            host="127.0.0.1",
            port=0,
            key_store=ks,
            routes_fn=lambda: routes_ref[0],
            catalog_store=cat_store,
            max_body=max_body,
            lsof_bin=Path("/usr/sbin/lsof"),
            on_access_log=_on_log,
        )
        gw.start()
        return gw, ks, cat_store, cat_path, logs

    def _req(self, port: int, method: str, path: str, *, headers=None, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn.request(method, path, body=body, headers=headers or {})
            resp = conn.getresponse()
            data = resp.read()
            return resp.status, data, dict(resp.getheaders())
        finally:
            conn.close()

    def test_handler_follows_the_keep_alive_rule(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            gw, *_ = self._start_gw(Path(td), routes_ref=[_snapshot_from_targets([])])
            try:
                self.assertTrue(issubclass(gw._handler_cls, KeepAliveHandler))
            finally:
                gw.stop()

    def test_auth_bearer_and_x_api_key_and_missing_or_wrong_401(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            routes_ref = [_snapshot_from_targets([])]
            gw, ks, *_ = self._start_gw(Path(td), routes_ref=routes_ref)
            try:
                key = ks.current_key()
                # No key -> 401
                st, body, _ = self._req(gw.bound_port, "GET", "/v1/models")
                self.assertEqual(st, 401)
                self.assertEqual(json.loads(body)["error"]["code"], "invalid_api_key")

                # Wrong key -> 401
                st2, _, _ = self._req(
                    gw.bound_port, "GET", "/v1/models", headers={"Authorization": "Bearer wrong"}
                )
                self.assertEqual(st2, 401)

                # Bearer key -> 200
                st3, _, _ = self._req(
                    gw.bound_port, "GET", "/v1/models", headers={"Authorization": f"Bearer {key}"}
                )
                self.assertEqual(st3, 200)

                # x-api-key -> 200
                st4, _, _ = self._req(
                    gw.bound_port, "GET", "/v1/models", headers={"x-api-key": key}
                )
                self.assertEqual(st4, 200)
            finally:
                gw.stop()

    def test_auth_regenerate_key_invalidates_old_immediately_and_writes_0600(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            routes_ref = [_snapshot_from_targets([])]
            gw, ks, *_ = self._start_gw(Path(td), routes_ref=routes_ref)
            try:
                old_key = ks.current_key()
                self.assertEqual(stat.S_IMODE(ks.path.stat().st_mode), 0o600)
                new_key = ks.regenerate_key()
                self.assertNotEqual(old_key, new_key)
                self.assertEqual(stat.S_IMODE(ks.path.stat().st_mode), 0o600)
                self.assertEqual(ks.path.read_text(encoding="utf-8").strip(), new_key)

                st_old, _, _ = self._req(
                    gw.bound_port, "GET", "/v1/models", headers={"Authorization": f"Bearer {old_key}"}
                )
                self.assertEqual(st_old, 401)
                st_new, _, _ = self._req(
                    gw.bound_port, "GET", "/v1/models", headers={"Authorization": f"Bearer {new_key}"}
                )
                self.assertEqual(st_new, 200)
            finally:
                gw.stop()

    def test_v1_missing_content_length_411_and_body_too_large_413(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            routes_ref = [_snapshot_from_targets([])]
            gw, ks, *_ = self._start_gw(Path(td), routes_ref=routes_ref, max_body=32)
            try:
                key = ks.current_key()
                # Raw HTTP POST without Content-Length -> 411 length_required.
                cli = socket.create_connection(("127.0.0.1", gw.bound_port), timeout=5)
                cli.sendall(
                    (
                        "POST /v1/chat/completions HTTP/1.1\r\n"
                        "Host: localhost\r\n"
                        f"Authorization: Bearer {key}\r\n"
                        "Connection: close\r\n\r\n"
                    ).encode()
                )
                chunks: list[bytes] = []
                while True:
                    part = cli.recv(4096)
                    if not part:
                        break
                    chunks.append(part)
                cli.close()
                raw = b"".join(chunks)
                self.assertIn(b"411", raw)
                self.assertIn(b"length_required", raw)

                # Oversized body -> 413 body_too_large.
                big = json.dumps({"model": "x" * 100}).encode()
                st, body, _ = self._req(
                    gw.bound_port,
                    "POST",
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                    body=big,
                )
                self.assertEqual(st, 413)
                self.assertEqual(json.loads(body)["error"]["code"], "body_too_large")
            finally:
                gw.stop()

    def test_v1_invalid_json_or_missing_model_400(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            routes_ref = [_snapshot_from_targets([])]
            gw, ks, *_ = self._start_gw(Path(td), routes_ref=routes_ref)
            try:
                hdrs = {"Authorization": f"Bearer {ks.current_key()}", "Content-Type": "application/json"}
                st1, b1, _ = self._req(gw.bound_port, "POST", "/v1/chat/completions", headers=hdrs, body=b"{bad")
                self.assertEqual(st1, 400)
                self.assertEqual(json.loads(b1)["error"]["code"], "model_required")

                st2, b2, _ = self._req(
                    gw.bound_port, "POST", "/v1/chat/completions", headers=hdrs, body=b'{"messages":[]}'
                )
                self.assertEqual(st2, 400)
                self.assertEqual(json.loads(b2)["error"]["code"], "model_required")
            finally:
                gw.stop()

    def test_v1_models_lists_only_available_llms(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sock = Path(td) / "llm.sock"
            routes_ref = [
                _snapshot_from_targets(
                    [
                        RouteTarget("/v1", "qwen3.8-27b", ModelKind.llm, "m1", "机器 1", RouteState.available, sock, 1000000, 100),
                        RouteTarget("/v1", "qwen3-8b", ModelKind.llm, "m2", "机器 2", RouteState.deploying, None, 32768, 101),
                        RouteTarget("/image", "qwen-image", ModelKind.image, "m3", "机器 3", RouteState.available, sock, None, 102),
                    ]
                )
            ]
            gw, ks, *_ = self._start_gw(Path(td), routes_ref=routes_ref)
            try:
                st, body, _ = self._req(
                    gw.bound_port, "GET", "/v1/models", headers={"x-api-key": ks.current_key()}
                )
                self.assertEqual(st, 200)
                data = json.loads(body)["data"]
                self.assertEqual([m["id"] for m in data], ["qwen3.8-27b"])
                self.assertEqual(data[0]["max_model_len"], 1000000)
            finally:
                gw.stop()

    def test_v1_chat_forwards_streaming_drops_auth_headers_and_writes_access_log(self) -> None:
        seen_hdrs: dict[str, str] = {}

        class _LlmUpstream(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_a):
                return

            def do_POST(self) -> None:
                for k, v in self.headers.items():
                    seen_hdrs[k.lower()] = v
                n = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(n)
                chunk = b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                self.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n0\r\n\r\n")
                self.wfile.flush()

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            sock = base / "m1-0.sock"
            up = start_unix_http_server(sock, _LlmUpstream)
            routes_ref = [
                _snapshot_from_targets(
                    [RouteTarget("/v1", "qwen3.8-27b", ModelKind.llm, "m1", "机器 1", RouteState.available, sock, 1000000)]
                )
            ]
            log_ev = threading.Event()
            gw, ks, _, _, logs = self._start_gw(base, routes_ref=routes_ref, log_event=log_ev)
            try:
                st, body, _ = self._req(
                    gw.bound_port,
                    "POST",
                    "/v1/chat/completions",
                    headers={
                        "Authorization": f"Bearer {ks.current_key()}",
                        "x-api-key": ks.current_key(),
                        "Content-Type": "application/json",
                    },
                    body=json.dumps({"model": "qwen3.8-27b", "stream": True}).encode(),
                )
                self.assertEqual(st, 200)
                self.assertIn(b'"hi"', body)
                self.assertNotIn("authorization", seen_hdrs)
                self.assertNotIn("x-api-key", seen_hdrs)
                self.assertTrue(log_ev.wait(timeout=2.0), "access log callback not invoked")
                self.assertEqual(len(logs), 1)
                self.assertEqual(logs[0][0], "m1")
                self.assertIn("qwen3.8-27b 200", logs[0][1])
            finally:
                gw.stop()
                up.close()

    def test_lookup_snapshot_first_survives_catalog_error_and_distinguishes_404_vs_503(self) -> None:
        class _OkUpstream(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_a):
                return

            def do_POST(self) -> None:
                _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                b = b'{"ok":true}'
                self.send_response(200)
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            sock = base / "m1-0.sock"
            up = start_unix_http_server(sock, _OkUpstream)
            routes_ref = [
                _snapshot_from_targets(
                    [RouteTarget("/v1", "qwen3.8-27b", ModelKind.llm, "m1", "机器 1", RouteState.available, sock)]
                )
            ]
            gw, ks, cat_store, cat_path, _ = self._start_gw(base, routes_ref=routes_ref)
            try:
                # Corrupt models.json and reload -> last_good catalog preserved, running route STILL works!
                cat_path.write_text("{corrupt", encoding="utf-8")
                cat_store.reload()
                self.assertTrue(cat_store.has_error)
                hdrs = {"x-api-key": ks.current_key(), "Content-Type": "application/json"}

                st_run, _, _ = self._req(
                    gw.bound_port, "POST", "/v1/chat/completions", headers=hdrs,
                    body=json.dumps({"model": "qwen3.8-27b"}).encode()
                )
                self.assertEqual(st_run, 200)

                # In last_good catalog but not deployed -> 503 not_deployed
                st_503, b_503, _ = self._req(
                    gw.bound_port, "POST", "/v1/chat/completions", headers=hdrs,
                    body=json.dumps({"model": "qwen3-8b"}).encode()
                )
                self.assertEqual(st_503, 503)
                self.assertEqual(json.loads(b_503)["error"]["code"], "not_deployed")

                # Not in catalog at all -> 404 model_not_found
                st_404, b_404, _ = self._req(
                    gw.bound_port, "POST", "/v1/chat/completions", headers=hdrs,
                    body=json.dumps({"model": "nonexistent-model"}).encode()
                )
                self.assertEqual(st_404, 404)
                self.assertEqual(json.loads(b_404)["error"]["code"], "model_not_found")
            finally:
                gw.stop()
                up.close()

    def test_v1_models_by_id_and_unknown_path_404(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            routes_ref = [_snapshot_from_targets([])]
            gw, ks, *_ = self._start_gw(Path(td), routes_ref=routes_ref)
            try:
                hdrs = {"x-api-key": ks.current_key()}
                st1, b1, _ = self._req(gw.bound_port, "GET", "/v1/models/qwen3-8b", headers=hdrs)
                self.assertEqual(st1, 503)
                self.assertEqual(json.loads(b1)["error"]["code"], "not_deployed")

                st2, b2, _ = self._req(gw.bound_port, "GET", "/v1/models/no-such", headers=hdrs)
                self.assertEqual(st2, 404)
                self.assertEqual(json.loads(b2)["error"]["code"], "model_not_found")

                st3, b3, _ = self._req(gw.bound_port, "GET", "/other/path", headers=hdrs)
                self.assertEqual(st3, 404)
                self.assertEqual(json.loads(b3)["error"]["code"], "unknown_path")
            finally:
                gw.stop()

    def test_prefix_route_strips_image_prefix_and_rejects_wrong_kind_404(self) -> None:
        seen_paths: list[str] = []

        class _ImgUpstream(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_a):
                return

            def do_GET(self) -> None:
                seen_paths.append(self.path)
                b = b'{"jobs":[]}'
                self.send_response(200)
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            sock = base / "img.sock"
            up = start_unix_http_server(sock, _ImgUpstream)
            routes_ref = [
                _snapshot_from_targets(
                    [RouteTarget(ROUTE_PREFIX[ModelKind.image], "qwen-image-2.1", ModelKind.image, "m2", "机器 2", RouteState.available, sock)]
                )
            ]
            gw, ks, *_ = self._start_gw(base, routes_ref=routes_ref)
            try:
                hdrs = {"x-api-key": ks.current_key()}
                st, body, _ = self._req(
                    gw.bound_port, "GET", "/image/qwen-image-2.1/api/jobs?limit=5", headers=hdrs
                )
                self.assertEqual(st, 200)
                self.assertEqual(seen_paths, ["/api/jobs?limit=5"])
                self.assertEqual(json.loads(body), {"jobs": []})

                # LLM model requested under /image prefix -> kind mismatch -> 404 model_not_found!
                st_wrong, b_wrong, _ = self._req(
                    gw.bound_port, "GET", "/image/qwen3-8b/api/jobs", headers=hdrs
                )
                self.assertEqual(st_wrong, 404)
                self.assertEqual(json.loads(b_wrong)["error"]["code"], "model_not_found")
            finally:
                gw.stop()
                up.close()

    def test_not_ready_and_upstream_unreachable_return_503_and_502(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            routes_ref = [
                _snapshot_from_targets(
                    [
                        RouteTarget("/v1", "qwen3-8b", ModelKind.llm, "m1", "机器 1", RouteState.deploying, None),
                        RouteTarget(
                            "/v1", "qwen3.8-27b", ModelKind.llm, "m2", "机器 2",
                            RouteState.available, base / "dead.sock",
                        ),
                    ]
                )
            ]
            gw, ks, *_ = self._start_gw(base, routes_ref=routes_ref)
            try:
                hdrs = {"x-api-key": ks.current_key(), "Content-Type": "application/json"}
                st1, b1, _ = self._req(
                    gw.bound_port, "POST", "/v1/chat/completions", headers=hdrs,
                    body=json.dumps({"model": "qwen3-8b"}).encode()
                )
                self.assertEqual(st1, 503)
                self.assertEqual(json.loads(b1)["error"]["code"], "not_ready")

                st2, b2, _ = self._req(
                    gw.bound_port, "POST", "/v1/chat/completions", headers=hdrs,
                    body=json.dumps({"model": "qwen3.8-27b"}).encode()
                )
                self.assertEqual(st2, 502)
                self.assertEqual(json.loads(b2)["error"]["code"], "upstream_unreachable")
            finally:
                gw.stop()

    def test_a_held_port_is_refused_at_start_by_the_loopback_probe(self) -> None:
        """The shared construction: a wildcard listener (the gateway here) whose port answers on loopback
        refuses to start with the existing message, whether lsof names the holder, sees nobody, or cannot run.
        No __cause__: the probe refused it, not a bind error (on macOS that bind would even succeed)."""
        namers = {
            "named": PortHolder(pid=9876, cmdline="ssh -L 8000", description="pid 9876 ssh -L 8000"),
            "lsof sees nobody": PortHolder(pid=None, cmdline=None, description=NO_VISIBLE_LISTENER),
            "lsof cannot run": PortHolder(
                pid=None, cmdline=None, description="无法查询占用者（/nonexistent/lsof 无法运行：not found）"
            ),
        }
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            cat_store = CatalogStore(write_catalog_copy(base / "models.json"), PROJECT_ROOT)
            cat_store.reload()
            blocker = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            blocker.bind(("127.0.0.1", 0))
            blocker.listen(8)
            busy_port = blocker.getsockname()[1]
            try:
                for name, holder in namers.items():
                    with self.subTest(name):
                        gw = GatewayServer(
                            host="0.0.0.0",
                            port=busy_port,
                            key_store=GatewayKeyStore(base / "gateway.key"),
                            routes_fn=lambda: _snapshot_from_targets([]),
                            catalog_store=cat_store,
                            max_body=1024,
                            lsof_bin=Path("/nonexistent/lsof"),
                            port_holder_fn=lambda p, holder=holder, **_kw: holder,
                        )
                        with self.assertRaises(PortInUseError) as ctx:
                            gw.start()
                        self.assertEqual(str(ctx.exception), f"端口 {busy_port} 被占用：{holder.description}")
                        self.assertIsNone(ctx.exception.__cause__)
            finally:
                blocker.close()

    def test_address_reuse_only_on_fixed_ports(self) -> None:
        with ThreadingHTTPServer(("127.0.0.1", 0), KeepAliveHandler) as assigned:
            self.assertFalse(assigned.allow_reuse_address)
            self.assertEqual(assigned.socket.getsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR), 0)
            free_port = assigned.server_address[1]
        with ThreadingHTTPServer(("127.0.0.1", free_port), KeepAliveHandler) as fixed:
            self.assertTrue(fixed.allow_reuse_address)
            self.assertNotEqual(fixed.socket.getsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR), 0)

    def test_phase2_ws_upgrade_requires_key_forwards_image_and_blocks_v1(self) -> None:
        import base64
        import hashlib

        seen_up_heads: list[str] = []
        server_frame = bytes([0x81, 4]) + b"pong"
        client_frame = bytes([0x81, 4]) + b"ping"
        received_frames: list[bytes] = []

        def _read_head(sock: socket.socket) -> tuple[bytes, bytes]:
            buf = bytearray()
            while b"\r\n\r\n" not in buf:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                buf.extend(chunk)
            sep = buf.find(b"\r\n\r\n")
            return (bytes(buf[: sep + 4]), bytes(buf[sep + 4 :])) if sep != -1 else (bytes(buf), b"")

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            sock_path = base / "comfy_ws.sock"
            srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            srv.bind(str(sock_path))
            srv.listen(4)
            srv.settimeout(0.2)
            stop_up = threading.Event()

            def _serve_up() -> None:
                while not stop_up.is_set():
                    try:
                        conn, _ = srv.accept()
                    except TimeoutError:
                        continue
                    except OSError:
                        break
                    try:
                        head, _ = _read_head(conn)
                        text = head.decode("iso-8859-1")
                        seen_up_heads.append(text)
                        if "BAD_HANDSHAKE" in text:
                            conn.sendall(b"NOT_HTTP_GARBAGE\r\n\r\n")
                            continue
                        key = ""
                        for ln in text.split("\r\n"):
                            if ln.lower().startswith("sec-websocket-key:"):
                                key = ln.split(":", 1)[1].strip()
                        accept = base64.b64encode(
                            hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode()).digest()
                        ).decode()
                        conn.sendall(
                            (
                                "HTTP/1.1 101 Switching Protocols\r\n"
                                "Upgrade: websocket\r\n"
                                "Connection: Upgrade\r\n"
                                f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
                            ).encode()
                            + server_frame
                        )
                        got = conn.recv(64)
                        received_frames.append(got)
                    finally:
                        conn.close()

            up_t = threading.Thread(target=_serve_up, daemon=True)
            up_t.start()

            routes_ref = [
                _snapshot_from_targets(
                    [
                        RouteTarget(
                            ROUTE_PREFIX[ModelKind.image],
                            "qwen-image-2.1",
                            ModelKind.image,
                            "m-img",
                            "机器 1",
                            RouteState.available,
                            sock_path,
                        ),
                        RouteTarget(
                            ROUTE_PREFIX[ModelKind.llm],
                            "qwen3-8b",
                            ModelKind.llm,
                            "m-llm",
                            "机器 2",
                            RouteState.available,
                            sock_path,
                        ),
                    ]
                )
            ]
            gw, ks, *_ = self._start_gw(base, routes_ref=routes_ref)
            try:
                key = ks.current_key()
                ws_key = base64.b64encode(b"1234567890abcdef").decode()

                # 1. Missing API key on /image/<name>/ws -> 401 (Decision #1/#12), upstream untouched.
                cli0 = socket.create_connection(("127.0.0.1", gw.bound_port), timeout=2.0)
                try:
                    cli0.sendall(
                        f"GET /image/qwen-image-2.1/ws?clientId=c0 HTTP/1.1\r\n"
                        f"Host: 127.0.0.1:{gw.bound_port}\r\n"
                        f"Upgrade: websocket\r\nConnection: Upgrade\r\n"
                        f"Sec-WebSocket-Key: {ws_key}\r\nSec-WebSocket-Version: 13\r\n\r\n".encode()
                    )
                    h0, tr0 = _read_head(cli0)
                    self.assertIn(b"401", h0)
                    if b"invalid_api_key" not in tr0:
                        cli0.recv(4096)
                finally:
                    cli0.close()
                self.assertEqual(seen_up_heads, [])

                # 2. Authorized WS on /image/qwen-image-2.1/ws -> 101 splice + auth stripped.
                for auth_hdr in (f"Authorization: Bearer {key}", f"x-api-key: {key}"):
                    cli = socket.create_connection(("127.0.0.1", gw.bound_port), timeout=2.0)
                    try:
                        cli.sendall(
                            f"GET /image/qwen-image-2.1/ws?clientId=c1 HTTP/1.1\r\n"
                            f"Host: 127.0.0.1:{gw.bound_port}\r\n"
                            f"{auth_hdr}\r\n"
                            f"Upgrade: websocket\r\nConnection: Upgrade\r\n"
                            f"Sec-WebSocket-Key: {ws_key}\r\nSec-WebSocket-Version: 13\r\n\r\n".encode()
                        )
                        h1, tr1 = _read_head(cli)
                        self.assertIn(b"101 Switching Protocols", h1)
                        got = tr1
                        while len(got) < len(server_frame):
                            got += cli.recv(64)
                        self.assertEqual(got, server_frame)
                        cli.sendall(client_frame)
                    finally:
                        cli.close()
                self.assertEqual(len(seen_up_heads), 2)
                for uh in seen_up_heads:
                    self.assertIn("GET /ws?clientId=c1 HTTP/1.1", uh)
                    self.assertNotIn(key, uh)

                # 3. Malformed upstream WS response (UpstreamProtocolError) -> 502 upstream_unreachable.
                cli_bad = socket.create_connection(("127.0.0.1", gw.bound_port), timeout=2.0)
                try:
                    cli_bad.sendall(
                        f"GET /image/qwen-image-2.1/ws?BAD_HANDSHAKE=1 HTTP/1.1\r\n"
                        f"Host: 127.0.0.1:{gw.bound_port}\r\n"
                        f"Authorization: Bearer {key}\r\n"
                        f"Upgrade: websocket\r\nConnection: Upgrade\r\n"
                        f"Sec-WebSocket-Key: {ws_key}\r\nSec-WebSocket-Version: 13\r\n\r\n".encode()
                    )
                    hb, _ = _read_head(cli_bad)
                    self.assertIn(b"502", hb)
                finally:
                    cli_bad.close()

                # 4. WS upgrade on /v1/models/<id> must NOT enter WS splice (kind=llm).
                # Our mock upstream replies with 101 if treated as WS; HTTP proxy strips Upgrade so
                # /v1 requests never send Upgrade: websocket to upstream!
                seen_before = len(seen_up_heads)
                cli_v1 = socket.create_connection(("127.0.0.1", gw.bound_port), timeout=2.0)
                try:
                    cli_v1.sendall(
                        f"GET /v1/models/qwen3-8b HTTP/1.1\r\n"
                        f"Host: 127.0.0.1:{gw.bound_port}\r\n"
                        f"Authorization: Bearer {key}\r\n"
                        f"Upgrade: websocket\r\nConnection: Upgrade\r\n\r\n".encode()
                    )
                    _read_head(cli_v1)
                finally:
                    cli_v1.close()
                self.assertGreater(len(seen_up_heads), seen_before)
                self.assertNotIn("Upgrade: websocket", seen_up_heads[-1])
            finally:
                stop_up.set()
                gw.stop()
                srv.close()
                up_t.join(timeout=2.0)


if __name__ == "__main__":
    unittest.main()
