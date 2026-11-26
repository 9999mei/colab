"""Unified LAN API gateway (0.0.0.0:8000) with mandatory API key auth and prefix/model routing."""

from __future__ import annotations

import errno
import hmac
import http.server
import json
import secrets
import socketserver
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from manager import netinfo, procs, proxy
from manager.atomic_file import write_atomic
from manager.catalog import CatalogStore
from manager.contract import ModelKind, ROUTE_PREFIX, RouteState
from manager.http_handler import KeepAliveHandler
from manager.proxy import ProxyRequest, UpstreamUnreachableError
from manager.routes import RoutesSnapshot

GATEWAY_ERROR_STATUS: dict[str, int] = {
    "model_required": 400,
    "invalid_api_key": 401,
    "unknown_path": 404,
    "model_not_found": 404,
    "length_required": 411,
    "body_too_large": 413,
    "upstream_unreachable": 502,
    "not_deployed": 503,
    "not_ready": 503,
}

# Authoritative drop-headers lists defined here and passed to proxy (N2).
DROP_HEADERS: frozenset[str] = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "authorization",
        "x-api-key",
    }
)

WS_DROP_HEADERS: frozenset[str] = frozenset(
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

_PREFIX_TO_KIND: dict[str, ModelKind] = {
    prefix.lstrip("/"): kind for kind, prefix in ROUTE_PREFIX.items()
}


class PortInUseError(RuntimeError):
    """Raised when the gateway or manager TCP port is already held by a listener."""

    def __init__(self, port: int, message: str) -> None:
        super().__init__(message)
        self.port = port

    @classmethod
    def held_by(cls, port: int, holder: procs.PortHolder) -> PortInUseError:
        return cls(port, f"端口 {port} 被占用：{holder.description}")


class PortCheckError(RuntimeError):
    """Raised when whether a fixed port is held cannot be established before binding it."""

    def __init__(self, port: int, message: str) -> None:
        super().__init__(message)
        self.port = port


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    request_queue_size = 64

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_cls: type[http.server.BaseHTTPRequestHandler],
        bind_and_activate: bool = True,
    ) -> None:
        # A fixed port keeps address reuse, so a restart binds while the last run's connections sit in
        # TIME_WAIT. An OS-assigned port binds without it: with it, BSD may hand a wildcard socket a port
        # that another socket holds on a specific address.
        self.allow_reuse_address = server_address[1] != 0
        super().__init__(server_address, handler_cls, bind_and_activate)


def bind_tcp_server(
    host: str,
    port: int,
    handler_cls: type[http.server.BaseHTTPRequestHandler],
    *,
    lsof_bin: Path,
    port_holder_fn: Callable[..., procs.PortHolder] = procs.port_holder,
    server_factory: Callable[..., ThreadingHTTPServer] = ThreadingHTTPServer,
) -> ThreadingHTTPServer:
    """Bind `server_factory((host, port), handler_cls)`; a held port raises PortInUseError naming the holder.

    A fixed port is first probed on loopback: on macOS a wildcard bind with address reuse succeeds while
    another process listens on that port on loopback, and that process then gets this machine's local
    traffic. A port that answers is held, whoever owns it; the holder is named as after a bind error.
    """
    if port != 0:
        try:
            held = netinfo.loopback_answers(port)
        except OSError as exc:
            raise PortCheckError(port, f"无法检查端口 {port} 是否被占用：{exc}") from exc
        if held:
            raise PortInUseError.held_by(port, port_holder_fn(port, lsof_bin=lsof_bin))
    try:
        return server_factory((host, port), handler_cls)
    except OSError as exc:
        if exc.errno == errno.EADDRINUSE:
            raise PortInUseError.held_by(port, port_holder_fn(port, lsof_bin=lsof_bin)) from exc
        raise


class GatewayKeyStore:
    """Single source & sole writer for `~/.config/colab-manager/gateway.key` (0600)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.RLock()
        self._key = self._load_or_create_locked()

    def _write_key_locked(self, key: str) -> None:
        write_atomic(self.path, key + "\n", mode=0o600)

    def _load_or_create_locked(self) -> str:
        if self.path.is_file():
            existing = self.path.read_text(encoding="utf-8").strip()
            if existing:
                return existing
        new_key = f"sk-colab-{secrets.token_urlsafe(24)}"
        self._write_key_locked(new_key)
        return new_key

    def current_key(self) -> str:
        with self._lock:
            return self._key

    def masked(self) -> str:
        key = self.current_key()
        tail = key[-4:] if len(key) >= 4 else key
        return f"sk-colab-••••••••••••••••{tail}"

    def regenerate_key(self) -> str:
        """Sole write path for replacing gateway.key; invalidates old key immediately."""
        new_key = f"sk-colab-{secrets.token_urlsafe(24)}"
        with self._lock:
            self._write_key_locked(new_key)
            self._key = new_key
            return new_key

    def verify_headers(self, headers: Any) -> bool:
        candidate: str | None = None
        auth = headers.get("Authorization")
        if auth and auth.lower().startswith("bearer "):
            candidate = auth[7:].strip()
        if not candidate:
            x_key = headers.get("x-api-key")
            if x_key:
                candidate = x_key.strip()
        if not candidate:
            return False
        expected = self.current_key()
        return hmac.compare_digest(candidate, expected)


def _write_json(
    handler: http.server.BaseHTTPRequestHandler,
    status: int,
    payload: dict[str, Any],
) -> None:
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(raw)))
    handler.end_headers()
    if handler.command.upper() != "HEAD":
        handler.wfile.write(raw)
        handler.wfile.flush()


def _write_error(
    handler: http.server.BaseHTTPRequestHandler, code: str, message: str
) -> None:
    status = GATEWAY_ERROR_STATUS[code]
    _write_json(handler, status, {"error": {"code": code, "message": message}})


def build_gateway_handler(
    *,
    key_store: GatewayKeyStore,
    routes_fn: Callable[[], RoutesSnapshot],
    catalog_store: CatalogStore,
    max_body: int,
    on_access_log: Callable[[str, str], None] | None = None,
) -> type[http.server.BaseHTTPRequestHandler]:
    """Create the HTTP handler class bound to gateway dependencies."""
    access_log = on_access_log or (lambda _mid, _line: None)

    class GatewayHandler(KeepAliveHandler):
        timeout = 60.0

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _dispatch(self) -> None:
            # 1. Fail-closed API key check for ALL paths and ALL client origins (including 127.0.0.1).
            if not key_store.verify_headers(self.headers):
                _write_error(self, "invalid_api_key", "缺少或无效的 API Key")
                return

            split = urlsplit(self.path)
            path = split.path
            query = f"?{split.query}" if split.query else ""
            snapshot = routes_fn()
            method = self.command.upper()

            # 2. GET /v1/models generated directly from routes snapshot.
            v1_prefix = ROUTE_PREFIX[ModelKind.llm]
            if path == f"{v1_prefix}/models" and method in ("GET", "HEAD"):
                _write_json(self, 200, {"object": "list", "data": list(snapshot.llm_models)})
                return

            # 3. Parse route kind, served_name, forwarded path, and body handling.
            kind: ModelKind
            served_name: str
            target_path: str
            buffered_body: bytes | None = None
            body_stream: Any = None
            content_length: int | None = None
            chunked_req = False

            if path.startswith(f"{v1_prefix}/models/") and method in ("GET", "HEAD"):
                kind = ModelKind.llm
                served_name = path[len(f"{v1_prefix}/models/") :].strip("/")
                if not served_name or "/" in served_name:
                    _write_error(self, "unknown_path", f"未知路径：{path}")
                    return
                target_path = path + query
            elif path.startswith(f"{v1_prefix}/"):
                kind = ModelKind.llm
                cl_raw = self.headers.get("Content-Length")
                if cl_raw is None:
                    _write_error(self, "length_required", "/v1 请求必须提供 Content-Length")
                    return
                try:
                    cl_val = int(cl_raw.strip())
                    if cl_val < 0:
                        raise ValueError
                except ValueError:
                    _write_error(self, "length_required", f"无效的 Content-Length：{cl_raw}")
                    return
                if cl_val > max_body:
                    _write_error(
                        self,
                        "body_too_large",
                        f"请求体 {cl_val} 字节超过上限 {max_body} 字节",
                    )
                    return
                raw_body = self.rfile.read(cl_val) if cl_val > 0 else b""
                try:
                    parsed = json.loads(raw_body.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    _write_error(self, "model_required", "/v1 请求体必须为有效 JSON 且包含 model 字段")
                    return
                if not isinstance(parsed, dict) or not isinstance(parsed.get("model"), str) or not parsed["model"].strip():
                    _write_error(self, "model_required", "/v1 请求体缺少非空字符串字段 model")
                    return
                served_name = parsed["model"].strip()
                target_path = path + query
                buffered_body = raw_body
            else:
                parts = [p for p in path.split("/") if p]
                if len(parts) < 2 or parts[0] not in _PREFIX_TO_KIND or _PREFIX_TO_KIND[parts[0]] == ModelKind.llm:
                    _write_error(self, "unknown_path", f"未知路径：{path}")
                    return
                kind = _PREFIX_TO_KIND[parts[0]]
                served_name = parts[1]
                rest = "/" + "/".join(parts[2:]) if len(parts) > 2 else "/"
                target_path = rest + query
                te = (self.headers.get("Transfer-Encoding") or "").lower()
                chunked_req = "chunked" in te
                cl_raw = self.headers.get("Content-Length")
                if cl_raw is not None:
                    try:
                        content_length = int(cl_raw.strip())
                    except ValueError:
                        content_length = None
                body_stream = self.rfile

            # 4. Lookup order (N7): routes snapshot FIRST, then last valid catalog to distinguish 404 vs 503.
            target = snapshot.lookup(kind, served_name)
            if target is not None:
                if target.forwardable and target.sock_path is not None:
                    is_ws = (
                        kind in (ModelKind.image, ModelKind.video)
                        and method == "GET"
                        and (self.headers.get("Upgrade") or "").strip().lower() == "websocket"
                        and "upgrade" in (self.headers.get("Connection") or "").lower()
                    )
                    req = ProxyRequest(
                        method=method,
                        target_path=target_path,
                        headers=list(self.headers.items()),
                        body=buffered_body,
                        body_stream=body_stream,
                        content_length=content_length,
                        chunked_request=chunked_req,
                    )
                    try:
                        if is_ws:
                            status = proxy.forward_websocket(
                                target.sock_path, req, self, drop_headers=WS_DROP_HEADERS
                            )
                        else:
                            status = proxy.forward(
                                target.sock_path, req, self, drop_headers=DROP_HEADERS
                            )
                    except UpstreamUnreachableError as exc:
                        _write_error(self, "upstream_unreachable", str(exc))
                        status = 502
                    if target.machine_id:
                        client_ip = self.client_address[0] if self.client_address else "-"
                        access_log(
                            target.machine_id,
                            f"{client_ip} {method} {path} {served_name} {status}",
                        )
                    return

                if target.state == RouteState.not_running:
                    _write_error(
                        self,
                        "not_deployed",
                        f"{ROUTE_PREFIX[kind]} {served_name} 没有运行中的机器",
                    )
                    return
                _write_error(
                    self,
                    "not_ready",
                    f"{ROUTE_PREFIX[kind]} {served_name} 当前状态为 {target.state.value}，未就绪",
                )
                return

            # Not in routes snapshot -> check last valid catalog to separate 503 vs 404.
            last_cat = catalog_store.last_good
            if last_cat is not None:
                entry = last_cat.models_by_served.get(served_name)
                if entry is not None and entry.kind == kind:
                    _write_error(
                        self,
                        "not_deployed",
                        f"{ROUTE_PREFIX[kind]} {served_name} 没有运行中的机器",
                    )
                    return

            _write_error(
                self,
                "model_not_found",
                f"目录中不存在 {ROUTE_PREFIX[kind]} 模型：{served_name}",
            )

        do_GET = _dispatch
        do_POST = _dispatch
        do_PUT = _dispatch
        do_DELETE = _dispatch
        do_PATCH = _dispatch
        do_HEAD = _dispatch

    return GatewayHandler


class GatewayServer:
    """Lifecycle wrapper around the LAN API gateway HTTP server."""

    def __init__(
        self,
        *,
        host: str = "0.0.0.0",
        port: int = 8000,
        key_store: GatewayKeyStore,
        routes_fn: Callable[[], RoutesSnapshot],
        catalog_store: CatalogStore,
        max_body: int,
        lsof_bin: Path,
        on_access_log: Callable[[str, str], None] | None = None,
        port_holder_fn: Callable[..., procs.PortHolder] = procs.port_holder,
    ) -> None:
        self.host = host
        self.port = port
        self._key_store = key_store
        self._handler_cls = build_gateway_handler(
            key_store=key_store,
            routes_fn=routes_fn,
            catalog_store=catalog_store,
            max_body=max_body,
            on_access_log=on_access_log,
        )
        self._lsof_bin = lsof_bin
        self._port_holder_fn = port_holder_fn
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def bound_port(self) -> int:
        assert self._httpd is not None
        return int(self._httpd.server_address[1])

    def start(self) -> None:
        self._httpd = bind_tcp_server(
            self.host,
            self.port,
            self._handler_cls,
            lsof_bin=self._lsof_bin,
            port_holder_fn=self._port_holder_fn,
        )
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={"poll_interval": 0.1},
            daemon=True,
            name="colab-gateway",
        )
        self._thread.start()

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
