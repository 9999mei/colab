"""Local management HTTP server (127.0.0.1:8766) with single authoritative ROUTES table."""

from __future__ import annotations

import http.server
import json
import re
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

from pydantic import BaseModel, ValidationError

from manager import procs
from manager.app import ManagerApp
from manager.contract import (
    AccountAddRequest,
    AccountThresholdRequest,
    ApiError,
    DeployRequest,
    ErrorCode,
    ErrorDetail,
    ErrorResponse,
    GatewayTestRequest,
    IdleUpdateRequest,
    OAuthStartRequest,
    PresetCheckRequest,
    PresetDraft,
    UnmanagedReleaseRequest,
)
from manager.gateway import ThreadingHTTPServer, bind_tcp_server

_MAX_MGMT_BODY = 1024 * 1024
_WRITE_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})

RouteHandler = Callable[
    [ManagerApp, dict[str, str], dict[str, list[str]], dict[str, Any]],
    tuple[int, Any],
]


@dataclass(frozen=True)
class RouteSpec:
    method: str
    pattern: re.Pattern[str]
    handler: RouteHandler
    name: str


def _parse_model(cls: type[BaseModel], payload: dict[str, Any]) -> Any:
    try:
        return cls.model_validate(payload)
    except ValidationError as exc:
        first = exc.errors()[0] if exc.errors() else None
        detail = f"{'.'.join(str(p) for p in first['loc'])}: {first['msg']}" if first else str(exc)
        raise ApiError(ErrorCode.invalid_request, f"请求参数无效：{detail}") from exc


def _h_ping(app: ManagerApp, _p: dict[str, str], _q: dict[str, list[str]], _b: dict[str, Any]):
    return 200, app.ping()


def _h_state(app: ManagerApp, _p: dict[str, str], _q: dict[str, list[str]], _b: dict[str, Any]):
    return 200, app.state()


def _h_machine_log(app: ManagerApp, p: dict[str, str], q: dict[str, list[str]], _b: dict[str, Any]):
    raw_after = (q.get("after") or ["0"])[0]
    try:
        after = int(raw_after)
        if after < 0:
            raise ValueError
    except ValueError as exc:
        raise ApiError(ErrorCode.invalid_request, f"无效的 after 参数：{raw_after}") from exc
    return 200, app.machine_log(p["id"], after=after)


def _h_oauth(app: ManagerApp, _p: dict[str, str], _q: dict[str, list[str]], b: dict[str, Any]):
    req = _parse_model(OAuthStartRequest, b)
    return 200, app.start_oauth(req)


def _h_add_account(app: ManagerApp, _p: dict[str, str], _q: dict[str, list[str]], b: dict[str, Any]):
    req = _parse_model(AccountAddRequest, b)
    return 201, app.add_account(req)


def _h_update_threshold(
    app: ManagerApp, p: dict[str, str], _q: dict[str, list[str]], b: dict[str, Any]
):
    req = _parse_model(AccountThresholdRequest, b)
    return 200, app.update_threshold(p["email"], req)


def _h_delete_account(
    app: ManagerApp, p: dict[str, str], _q: dict[str, list[str]], _b: dict[str, Any]
):
    app.delete_account(p["email"])
    return 204, None


def _h_check_preset(app: ManagerApp, _p: dict[str, str], _q: dict[str, list[str]], b: dict[str, Any]):
    req = _parse_model(PresetCheckRequest, b)
    return 200, app.check_preset(req)


def _h_create_preset(
    app: ManagerApp, _p: dict[str, str], _q: dict[str, list[str]], b: dict[str, Any]
):
    draft = _parse_model(PresetDraft, b)
    return 201, app.create_preset(draft)


def _h_update_preset(
    app: ManagerApp, p: dict[str, str], _q: dict[str, list[str]], b: dict[str, Any]
):
    draft = _parse_model(PresetDraft, b)
    app.update_preset(p["id"], draft)
    return 200, {}


def _h_delete_preset(
    app: ManagerApp, p: dict[str, str], _q: dict[str, list[str]], _b: dict[str, Any]
):
    app.delete_preset(p["id"])
    return 204, None


def _h_deploy_preset(
    app: ManagerApp, p: dict[str, str], _q: dict[str, list[str]], _b: dict[str, Any]
):
    return 202, app.deploy_preset(p["id"])


def _h_deploy_draft(
    app: ManagerApp, _p: dict[str, str], _q: dict[str, list[str]], b: dict[str, Any]
):
    req = _parse_model(DeployRequest, b)
    return 202, app.deploy_draft(req)


def _h_stop_preset(
    app: ManagerApp, p: dict[str, str], _q: dict[str, list[str]], _b: dict[str, Any]
):
    app.stop_preset(p["id"])
    return 202, {}


def _h_stop_machine(
    app: ManagerApp, p: dict[str, str], _q: dict[str, list[str]], _b: dict[str, Any]
):
    app.stop_machine(p["id"])
    return 202, {}


def _h_clear_ended_machines(
    app: ManagerApp, _p: dict[str, str], _q: dict[str, list[str]], _b: dict[str, Any]
):
    return 200, app.clear_ended_machines()


def _h_update_idle(
    app: ManagerApp, p: dict[str, str], _q: dict[str, list[str]], b: dict[str, Any]
):
    req = _parse_model(IdleUpdateRequest, b)
    app.update_idle(p["id"], req)
    return 200, {}


def _h_release_unmanaged(
    app: ManagerApp, _p: dict[str, str], _q: dict[str, list[str]], b: dict[str, Any]
):
    req = _parse_model(UnmanagedReleaseRequest, b)
    return 200, app.release_unmanaged(req)


def _h_get_gateway_key(
    app: ManagerApp, _p: dict[str, str], _q: dict[str, list[str]], _b: dict[str, Any]
):
    return 200, app.get_gateway_key()


def _h_regen_gateway_key(
    app: ManagerApp, _p: dict[str, str], _q: dict[str, list[str]], _b: dict[str, Any]
):
    return 200, app.regenerate_gateway_key()


def _h_test_gateway(
    app: ManagerApp, _p: dict[str, str], _q: dict[str, list[str]], b: dict[str, Any]
):
    req = _parse_model(GatewayTestRequest, b)
    return 200, app.test_gateway(req)


def _h_reload_catalog(
    app: ManagerApp, _p: dict[str, str], _q: dict[str, list[str]], _b: dict[str, Any]
):
    return 200, app.reload_catalog()


# Single authoritative management API route table (22 endpoints).
ROUTES: tuple[RouteSpec, ...] = (
    RouteSpec("GET", re.compile(r"^/api/ping$"), _h_ping, "ping"),
    RouteSpec("GET", re.compile(r"^/api/state$"), _h_state, "state"),
    RouteSpec("GET", re.compile(r"^/api/machines/(?P<id>[^/]+)/log$"), _h_machine_log, "machine_log"),
    RouteSpec("POST", re.compile(r"^/api/oauth$"), _h_oauth, "oauth_start"),
    RouteSpec("POST", re.compile(r"^/api/accounts$"), _h_add_account, "account_add"),
    RouteSpec("PUT", re.compile(r"^/api/accounts/(?P<email>[^/]+)/threshold$"), _h_update_threshold, "account_threshold"),
    RouteSpec("DELETE", re.compile(r"^/api/accounts/(?P<email>[^/]+)$"), _h_delete_account, "account_delete"),
    RouteSpec("POST", re.compile(r"^/api/presets/check$"), _h_check_preset, "preset_check"),
    RouteSpec("POST", re.compile(r"^/api/presets$"), _h_create_preset, "preset_create"),
    RouteSpec("PUT", re.compile(r"^/api/presets/(?P<id>[^/]+)$"), _h_update_preset, "preset_update"),
    RouteSpec("DELETE", re.compile(r"^/api/presets/(?P<id>[^/]+)$"), _h_delete_preset, "preset_delete"),
    RouteSpec("POST", re.compile(r"^/api/presets/(?P<id>[^/]+)/deploy$"), _h_deploy_preset, "preset_deploy"),
    RouteSpec("POST", re.compile(r"^/api/deploy$"), _h_deploy_draft, "deploy_draft"),
    RouteSpec("POST", re.compile(r"^/api/presets/(?P<id>[^/]+)/stop$"), _h_stop_preset, "preset_stop"),
    RouteSpec("POST", re.compile(r"^/api/machines/(?P<id>[^/]+)/stop$"), _h_stop_machine, "machine_stop"),
    RouteSpec("DELETE", re.compile(r"^/api/machines/ended$"), _h_clear_ended_machines, "machines_clear_ended"),
    RouteSpec("PUT", re.compile(r"^/api/machines/(?P<id>[^/]+)/idle$"), _h_update_idle, "machine_idle"),
    RouteSpec("POST", re.compile(r"^/api/unmanaged/release$"), _h_release_unmanaged, "unmanaged_release"),
    RouteSpec("GET", re.compile(r"^/api/gateway/key$"), _h_get_gateway_key, "gateway_key_get"),
    RouteSpec("POST", re.compile(r"^/api/gateway/key$"), _h_regen_gateway_key, "gateway_key_regen"),
    RouteSpec("POST", re.compile(r"^/api/gateway/test$"), _h_test_gateway, "gateway_test"),
    RouteSpec("POST", re.compile(r"^/api/catalog/reload$"), _h_reload_catalog, "catalog_reload"),
)

STATIC_FILES: dict[str, tuple[str, str]] = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "application/javascript; charset=utf-8"),
}


def _check_host_and_origin(headers: Any, bound_port: int) -> None:
    allowed_hosts = {f"127.0.0.1:{bound_port}", f"localhost:{bound_port}"}
    host = (headers.get("Host") or "").strip().lower()
    if host not in allowed_hosts:
        raise ApiError(
            ErrorCode.forbidden_origin,
            f"禁止访问：Host {host!r} 不在允许列表（仅允许 127.0.0.1/localhost:{bound_port}）",
        )
    origin = (headers.get("Origin") or "").strip().lower()
    if origin:
        allowed_origins = {f"http://127.0.0.1:{bound_port}", f"http://localhost:{bound_port}"}
        if origin not in allowed_origins:
            raise ApiError(
                ErrorCode.forbidden_origin,
                f"禁止访问：Origin {origin!r} 不在允许列表",
            )


def _check_json_content_type(headers: Any) -> None:
    ctype = (headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
    if ctype != "application/json":
        raise ApiError(
            ErrorCode.unsupported_media_type,
            "写请求必须携带 Content-Type: application/json",
        )


def _serialize_payload(payload: Any) -> bytes:
    if isinstance(payload, BaseModel):
        obj = payload.model_dump(mode="json")
    else:
        obj = payload
    return json.dumps(obj, ensure_ascii=False).encode("utf-8")


def build_manager_handler(
    app: ManagerApp,
    *,
    web_dir: Path | None = None,
) -> type[http.server.BaseHTTPRequestHandler]:
    """Build the HTTP handler class for the local management server."""
    assets_dir = web_dir or (app.config.project_root / "manager" / "web")

    class ManagerHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = 30.0

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_bytes(
            self, status: int, content_type: str, raw: bytes | None = None
        ) -> None:
            self.send_response(status)
            self.send_header("Cache-Control", "no-store")
            if raw is None:
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            if self.command.upper() != "HEAD":
                self.wfile.write(raw)
                self.wfile.flush()

        def _send_api_error(self, err: ApiError) -> None:
            raw = _serialize_payload(err.to_response())
            self._send_bytes(err.status, "application/json; charset=utf-8", raw)

        def _read_json_body(self) -> dict[str, Any]:
            cl_raw = self.headers.get("Content-Length")
            if cl_raw is None:
                return {}
            try:
                length = int(cl_raw.strip())
                if length < 0:
                    raise ValueError
            except ValueError as exc:
                raise ApiError(
                    ErrorCode.invalid_request, f"无效的 Content-Length：{cl_raw}"
                ) from exc
            if length == 0:
                return {}
            if length > _MAX_MGMT_BODY:
                raise ApiError(
                    ErrorCode.invalid_request, f"请求体超过上限 {_MAX_MGMT_BODY} 字节"
                )
            raw = self.rfile.read(length)
            try:
                parsed = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ApiError(ErrorCode.invalid_request, f"无效的 JSON 请求体：{exc}") from exc
            if not isinstance(parsed, dict):
                raise ApiError(ErrorCode.invalid_request, "JSON 请求体必须为对象")
            return parsed

        def _dispatch(self) -> None:
            bound_port = int(self.server.server_address[1])
            method = self.command.upper()
            split = urlsplit(self.path)
            path = split.path
            query = parse_qs(split.query, keep_blank_values=False)

            try:
                _check_host_and_origin(self.headers, bound_port)

                # Static assets (GET / and GET /app.js).
                if method in ("GET", "HEAD") and path in STATIC_FILES:
                    filename, ctype = STATIC_FILES[path]
                    fpath = assets_dir / filename
                    if not fpath.is_file():
                        raise ApiError(ErrorCode.not_found, f"静态资源不存在：{filename}")
                    self._send_bytes(200, ctype, fpath.read_bytes())
                    return

                if method in _WRITE_METHODS:
                    _check_json_content_type(self.headers)

                matched_spec: RouteSpec | None = None
                params: dict[str, str] = {}
                for spec in ROUTES:
                    if spec.method != method:
                        continue
                    m = spec.pattern.match(path)
                    if m is not None:
                        matched_spec = spec
                        params = {k: unquote(v) for k, v in m.groupdict().items()}
                        break

                if matched_spec is None:
                    raise ApiError(ErrorCode.not_found, f"未知接口：{method} {path}")

                body = self._read_json_body() if method in _WRITE_METHODS else {}
                status, result = matched_spec.handler(app, params, query, body)
                if status == 204 or result is None:
                    self._send_bytes(status, "application/json; charset=utf-8", None)
                else:
                    self._send_bytes(
                        status, "application/json; charset=utf-8", _serialize_payload(result)
                    )
            except ApiError as err:
                self._send_api_error(err)
            except Exception as exc:  # noqa: BLE001
                err_resp = ErrorResponse(
                    error=ErrorDetail(code=ErrorCode.internal, message=f"内部错误：{exc}")
                )
                self._send_bytes(500, "application/json; charset=utf-8", _serialize_payload(err_resp))

        do_GET = _dispatch
        do_POST = _dispatch
        do_PUT = _dispatch
        do_DELETE = _dispatch
        do_PATCH = _dispatch
        do_HEAD = _dispatch

    return ManagerHandler


class ManagerServer:
    """Lifecycle wrapper around the local management HTTP server (127.0.0.1:8766)."""

    def __init__(
        self,
        app: ManagerApp,
        *,
        host: str = "127.0.0.1",
        port: int | None = None,
        web_dir: Path | None = None,
        port_holder_fn: Callable[..., procs.PortHolder | None] = procs.port_holder,
    ) -> None:
        self.app = app
        self.host = host
        self.port = app.config.manager_port if port is None else port
        self._handler_cls = build_manager_handler(app, web_dir=web_dir)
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
            ss_bin=self.app.config.ss_bin,
            port_holder_fn=self._port_holder_fn,
        )
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={"poll_interval": 0.1},
            daemon=True,
            name="colab-manager-http",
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
