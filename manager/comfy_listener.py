"""A loopback listener that serves one ComfyUI instance's whole HTTP + WebSocket interface at root.

It binds 127.0.0.1 on a port the OS assigns (port 0: nothing can collide, so no holder lookup), so
the native ComfyUI page gets its own browser origin, separate from the management API. A request is
accepted only when Host is 127.0.0.1 or localhost with this port and Origin, when present, is this
listener's own origin; a WebSocket upgrade must carry that Origin. ComfyUI itself refuses a loopback
Host whose Origin differs (server.py:204-242 at the pinned commit), which is why Host, Origin, and the
fetch-metadata headers are forwarded unchanged. While the instance is temporarily not forwardable the
listener stays on its port and answers 503 with a short reason. Logic layer: lifecycle is decided by
the caller.
"""

from __future__ import annotations

import http.server
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from manager import proxy
from manager.gateway import DROP_HEADERS, WS_DROP_HEADERS, ThreadingHTTPServer
from manager.proxy import ProxyRequest, UpstreamUnreachableError

# The gateway's hop-by-hop lists without its API-key headers: this listener has no key of its own.
_KEY_HEADERS = frozenset({"authorization", "x-api-key"})
HTTP_DROP_HEADERS: frozenset[str] = DROP_HEADERS - _KEY_HEADERS
WEBSOCKET_DROP_HEADERS: frozenset[str] = WS_DROP_HEADERS - _KEY_HEADERS


@dataclass(frozen=True)
class _Target:
    sock_path: Path | None
    reason: str


def check_request(headers: Any, port: int) -> str | None:
    """None when Host/Origin are acceptable for this listener, else the refusal reason."""
    host = (headers.get("Host") or "").strip().lower()
    if host not in (f"127.0.0.1:{port}", f"localhost:{port}"):
        return f"Host {host!r} 不是本监听的回环地址"
    origin = (headers.get("Origin") or "").strip().lower()
    upgrade = (headers.get("Upgrade") or "").strip().lower() == "websocket"
    if upgrade and not origin:
        return "WebSocket 升级必须带本监听自己的 Origin"
    if origin and origin != f"http://{host}":
        return f"Origin {origin!r} 不是本监听自己的来源 http://{host}"
    return None


class ComfyListener:
    """One instance's listener: open on a free loopback port, then forward to a socket or answer 503."""

    def __init__(self, *, reason: str = "实例暂不可用") -> None:
        self._target = _Target(sock_path=None, reason=reason)
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def port(self) -> int:
        if self._httpd is None:
            raise RuntimeError("listener is not open")
        return int(self._httpd.server_address[1])

    @property
    def forwarding_to(self) -> Path | None:
        return self._target.sock_path

    def set_forwarding(self, sock_path: Path) -> None:
        self._target = _Target(sock_path=Path(sock_path), reason="")

    def set_unavailable(self, reason: str) -> None:
        self._target = _Target(sock_path=None, reason=reason)

    def open(self) -> int:
        """Bind 127.0.0.1:0 and start serving; OSError propagates to the caller as the reason."""
        listener = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            timeout = 60.0

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _text(self, status: int, message: str) -> None:
                raw = message.encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                if self.command.upper() != "HEAD":
                    self.wfile.write(raw)
                    self.wfile.flush()

            def _dispatch(self) -> None:
                refusal = check_request(self.headers, listener.port)
                if refusal is not None:
                    self.close_connection = True
                    self._text(403, refusal)
                    return
                target = listener._target
                if target.sock_path is None:
                    self.close_connection = True
                    self._text(503, target.reason)
                    return
                te = (self.headers.get("Transfer-Encoding") or "").lower()
                cl_raw = self.headers.get("Content-Length")
                req = ProxyRequest(
                    method=self.command.upper(),
                    target_path=self.path,
                    headers=list(self.headers.items()),
                    body_stream=self.rfile,
                    content_length=int(cl_raw) if cl_raw and cl_raw.strip().isdigit() else None,
                    chunked_request="chunked" in te,
                )
                is_ws = (self.headers.get("Upgrade") or "").strip().lower() == "websocket"
                try:
                    if is_ws:
                        proxy.forward_websocket(target.sock_path, req, self, drop_headers=WEBSOCKET_DROP_HEADERS)
                    else:
                        proxy.forward(target.sock_path, req, self, drop_headers=HTTP_DROP_HEADERS)
                except UpstreamUnreachableError as exc:
                    self.close_connection = True
                    self._text(502, f"ComfyUI 实例不可达：{exc}")

            do_GET = _dispatch
            do_POST = _dispatch
            do_PUT = _dispatch
            do_DELETE = _dispatch
            do_PATCH = _dispatch
            do_HEAD = _dispatch
            do_OPTIONS = _dispatch

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={"poll_interval": 0.1},
            daemon=True,
            name=f"comfy-listener-{self.port}",
        )
        self._thread.start()
        return self.port

    def close(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
