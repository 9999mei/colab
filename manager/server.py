"""Management HTTP server (0.0.0.0:8766) with single authoritative ROUTES table.

Who may use it is the one rule of manager/local_access.py, applied by manager/local_listener.py: loopback
always, a private address only while 局域网访问管理页 is on (manager/page_access.py)."""

from __future__ import annotations

import functools
import http.server
import json
import re
import socket
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

from pydantic import BaseModel, ValidationError

from manager import procs, proxy
from manager.app import ManagerApp
from manager.contract import (
    AccountAddRequest,
    AccountMaxMachinesRequest,
    AccountThresholdRequest,
    ApiError,
    CatalogCheckRequest,
    CatalogDeleteRequest,
    CatalogSaveRequest,
    DeployRequest,
    ErrorCode,
    ErrorDetail,
    ErrorResponse,
    GatewayTestRequest,
    GenerateIdsRequest,
    GeneratePreviewRequest,
    GenerateSubmitRequest,
    IdleUpdateRequest,
    LocalComfyRequest,
    MachineSwitchRequest,
    LocalComfyTestRequest,
    OAuthStartRequest,
    PageAccessRequest,
    PresetCheckRequest,
    PresetDraft,
    TakeoverRequest,
    UnmanagedRef,
)
from manager.gateway import DROP_HEADERS, WS_DROP_HEADERS, bind_tcp_server
from manager.local_listener import LocalHandler, LocalHTTPServer
from manager.proxy import ProxyRequest, Upstream, UpstreamUnreachableError

_MAX_MGMT_BODY = 1024 * 1024
_WRITE_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})

RouteHandler = Callable[
    [ManagerApp, dict[str, str], dict[str, list[str]], dict[str, Any]],
    tuple[int, Any],
]
# A stream route answers on the handler itself (raw upload, ranged media, WebSocket frames).
StreamHandler = Callable[[ManagerApp, dict[str, str], http.server.BaseHTTPRequestHandler], None]
# A route that needs the request's own connection gets it as `conn` after the body (RouteSpec.connection).
ConnectionRouteHandler = Callable[
    [ManagerApp, dict[str, str], dict[str, list[str]], dict[str, Any], socket.socket],
    tuple[int, Any],
]


@dataclass(frozen=True)
class RouteSpec:
    method: str
    pattern: re.Pattern[str]
    handler: RouteHandler | StreamHandler | ConnectionRouteHandler
    name: str
    stream: bool = False
    # The request must come from a page: the one request rule then also requires Origin.
    origin_required: bool = False
    # The handler receives the request's own connection (`conn`).
    connection: bool = False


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


def _h_update_max_machines(
    app: ManagerApp, p: dict[str, str], _q: dict[str, list[str]], b: dict[str, Any]
):
    req = _parse_model(AccountMaxMachinesRequest, b)
    return 200, app.update_max_machines(p["email"], req)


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


def _h_page_access(
    app: ManagerApp, _p: dict[str, str], _q: dict[str, list[str]], b: dict[str, Any], conn: socket.socket
):
    req = _parse_model(PageAccessRequest, b)
    return 200, app.set_page_access(req, keep=conn)


def _h_update_idle(
    app: ManagerApp, p: dict[str, str], _q: dict[str, list[str]], b: dict[str, Any]
):
    req = _parse_model(IdleUpdateRequest, b)
    app.update_idle(p["id"], req)
    return 200, {}


def _h_check_switch(app: ManagerApp, p: dict[str, str], _q: dict[str, list[str]], b: dict[str, Any]):
    req = _parse_model(MachineSwitchRequest, b)
    return 200, app.check_switch(p["id"], req)


def _h_switch(app: ManagerApp, p: dict[str, str], _q: dict[str, list[str]], b: dict[str, Any]):
    req = _parse_model(MachineSwitchRequest, b)
    return 200, app.switch_models(p["id"], req)


def _h_release_unmanaged(
    app: ManagerApp, _p: dict[str, str], _q: dict[str, list[str]], b: dict[str, Any]
):
    req = _parse_model(UnmanagedRef, b)
    return 200, app.release_unmanaged(req)


def _h_inspect_unmanaged(
    app: ManagerApp, _p: dict[str, str], _q: dict[str, list[str]], b: dict[str, Any]
):
    req = _parse_model(UnmanagedRef, b)
    return 200, app.inspect_unmanaged(req)


def _h_check_takeover(
    app: ManagerApp, _p: dict[str, str], _q: dict[str, list[str]], b: dict[str, Any]
):
    req = _parse_model(TakeoverRequest, b)
    return 200, app.check_takeover(req)


def _h_take_over(
    app: ManagerApp, _p: dict[str, str], _q: dict[str, list[str]], b: dict[str, Any]
):
    req = _parse_model(TakeoverRequest, b)
    return 200, app.take_over(req)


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


def _h_catalog_options(app: ManagerApp, _p: dict[str, str], _q: dict[str, list[str]], _b: dict[str, Any]):
    return 200, app.catalog.options()


def _h_catalog_model(app: ManagerApp, p: dict[str, str], _q: dict[str, list[str]], _b: dict[str, Any]):
    return 200, app.catalog.model_detail(p["id"])


def _h_catalog_check(app: ManagerApp, _p: dict[str, str], _q: dict[str, list[str]], b: dict[str, Any]):
    req = _parse_model(CatalogCheckRequest, b)
    return 200, app.catalog.check(req.draft, req.editing_id)


def _h_catalog_create(app: ManagerApp, _p: dict[str, str], _q: dict[str, list[str]], b: dict[str, Any]):
    req = _parse_model(CatalogSaveRequest, b)
    return 201, app.catalog.create(req.draft, req.fingerprint)


def _h_catalog_update(app: ManagerApp, p: dict[str, str], _q: dict[str, list[str]], b: dict[str, Any]):
    req = _parse_model(CatalogSaveRequest, b)
    return 200, app.catalog.update(p["id"], req.draft, req.fingerprint)


def _h_catalog_delete(app: ManagerApp, p: dict[str, str], _q: dict[str, list[str]], b: dict[str, Any]):
    req = _parse_model(CatalogDeleteRequest, b)
    return 200, app.catalog.delete(p["id"], req.fingerprint)


def _h_local_comfy(app: ManagerApp, _p: dict[str, str], _q: dict[str, list[str]], _b: dict[str, Any]):
    return 200, app.local_comfy.view()


def _h_local_comfy_save(app: ManagerApp, _p: dict[str, str], _q: dict[str, list[str]], b: dict[str, Any]):
    return 200, app.local_comfy.save(_parse_model(LocalComfyRequest, b))


def _h_local_comfy_test(app: ManagerApp, _p: dict[str, str], _q: dict[str, list[str]], b: dict[str, Any]):
    return 200, app.local_comfy.test(_parse_model(LocalComfyTestRequest, b).url)


def _h_local_comfy_start(app: ManagerApp, _p: dict[str, str], _q: dict[str, list[str]], _b: dict[str, Any]):
    return 200, app.local_comfy.start_runtime()


def _h_local_comfy_stop(app: ManagerApp, _p: dict[str, str], _q: dict[str, list[str]], _b: dict[str, Any]):
    return 200, app.local_comfy.stop_runtime()


def _h_local_comfy_free(app: ManagerApp, _p: dict[str, str], _q: dict[str, list[str]], _b: dict[str, Any]):
    app.local_comfy.free()
    return 204, None


def _h_generate_schema(app: ManagerApp, p: dict[str, str], _q: dict[str, list[str]], _b: dict[str, Any]):
    return 200, app.generate.schema(p["m"], p["e"])


def _h_generate_preview(app: ManagerApp, p: dict[str, str], _q: dict[str, list[str]], b: dict[str, Any]):
    return 200, app.generate.preview(p["m"], p["e"], _parse_model(GeneratePreviewRequest, b))


def _h_generate_submit(app: ManagerApp, p: dict[str, str], _q: dict[str, list[str]], b: dict[str, Any]):
    req = _parse_model(GenerateSubmitRequest, b)
    return 200, app.generate.submit(p["m"], p["e"], req.client_id, req.params, req.source_id)


def _h_generate_jobs(app: ManagerApp, p: dict[str, str], _q: dict[str, list[str]], _b: dict[str, Any]):
    return 200, app.generate.jobs(p["m"], p["e"])


def _h_generate_job(app: ManagerApp, p: dict[str, str], _q: dict[str, list[str]], _b: dict[str, Any]):
    return 200, app.generate.job_detail(p["m"], p["e"], p["id"])


def _h_generate_cancel(app: ManagerApp, p: dict[str, str], _q: dict[str, list[str]], _b: dict[str, Any]):
    return 200, app.generate.cancel(p["m"], p["e"], p["id"])


def _h_generate_delete(app: ManagerApp, p: dict[str, str], _q: dict[str, list[str]], b: dict[str, Any]):
    return 200, app.generate.delete_jobs(p["m"], p["e"], _parse_model(GenerateIdsRequest, b).ids)


def _h_generate_clear(app: ManagerApp, p: dict[str, str], _q: dict[str, list[str]], _b: dict[str, Any]):
    return 200, app.generate.clear_jobs(p["m"], p["e"])


def _instance_request(handler: http.server.BaseHTTPRequestHandler, target_path: str) -> ProxyRequest:
    te = (handler.headers.get("Transfer-Encoding") or "").lower()
    cl_raw = handler.headers.get("Content-Length")
    return ProxyRequest(
        method=handler.command.upper(),
        target_path=target_path,
        headers=list(handler.headers.items()),  # Host and Origin unchanged: ComfyUI checks they agree
        body_stream=handler.rfile,
        content_length=int(cl_raw) if cl_raw and cl_raw.strip().isdigit() else None,
        chunked_request="chunked" in te,
    )


def _with_query(handler: http.server.BaseHTTPRequestHandler, path: str) -> str:
    query = urlsplit(handler.path).query
    return f"{path}?{query}" if query else path


def _forward_http(upstream: Upstream, handler: http.server.BaseHTTPRequestHandler, target_path: str) -> None:
    try:
        proxy.forward(upstream, _instance_request(handler, target_path), handler, drop_headers=DROP_HEADERS)
    except UpstreamUnreachableError as exc:
        raise ApiError(ErrorCode.upstream, f"实例不可达：{exc}") from exc


def _s_generate_upload(app: ManagerApp, p: dict[str, str], handler: http.server.BaseHTTPRequestHandler) -> None:
    _forward_http(app.generate.stream_upstream(p["m"], p["e"], offered=True), handler, "/upload/image")


def _s_generate_media(app: ManagerApp, p: dict[str, str], handler: http.server.BaseHTTPRequestHandler) -> None:
    site = (handler.headers.get("Sec-Fetch-Site") or "").strip().lower()
    if site and site not in ("same-origin", "none"):
        raise ApiError(ErrorCode.forbidden_origin, f"拒绝跨站读取实例输出（Sec-Fetch-Site: {site}）")
    _forward_http(app.generate.stream_upstream(p["m"], p["e"], offered=False), handler, _with_query(handler, "/view"))


def _s_generate_ws(app: ManagerApp, p: dict[str, str], handler: http.server.BaseHTTPRequestHandler) -> None:
    if (handler.headers.get("Upgrade") or "").strip().lower() != "websocket":
        raise ApiError(ErrorCode.invalid_request, "此接口只接受 WebSocket 升级请求")
    upstream = app.generate.stream_upstream(p["m"], p["e"], offered=False)
    try:
        proxy.forward_websocket(upstream, _instance_request(handler, _with_query(handler, "/ws")), handler, drop_headers=WS_DROP_HEADERS)
    except UpstreamUnreachableError as exc:
        raise ApiError(ErrorCode.upstream, f"实例不可达：{exc}") from exc


_GENERATE = r"^/api/generate/(?P<m>[^/]+)/(?P<e>[^/]+)"

# Single authoritative management API route table.
ROUTES: tuple[RouteSpec, ...] = (
    RouteSpec("GET", re.compile(r"^/api/ping$"), _h_ping, "ping"),
    RouteSpec("GET", re.compile(r"^/api/state$"), _h_state, "state"),
    RouteSpec("GET", re.compile(r"^/api/machines/(?P<id>[^/]+)/log$"), _h_machine_log, "machine_log"),
    RouteSpec("POST", re.compile(r"^/api/oauth$"), _h_oauth, "oauth_start"),
    RouteSpec("POST", re.compile(r"^/api/accounts$"), _h_add_account, "account_add"),
    RouteSpec("PUT", re.compile(r"^/api/accounts/(?P<email>[^/]+)/threshold$"), _h_update_threshold, "account_threshold"),
    RouteSpec(
        "PUT", re.compile(r"^/api/accounts/(?P<email>[^/]+)/max-machines$"), _h_update_max_machines, "account_max_machines"
    ),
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
    RouteSpec("POST", re.compile(r"^/api/machines/(?P<id>[^/]+)/switch/check$"), _h_check_switch, "machine_switch_check"),
    RouteSpec("POST", re.compile(r"^/api/machines/(?P<id>[^/]+)/switch$"), _h_switch, "machine_switch"),
    RouteSpec("POST", re.compile(r"^/api/unmanaged/release$"), _h_release_unmanaged, "unmanaged_release"),
    RouteSpec("POST", re.compile(r"^/api/unmanaged/inspect$"), _h_inspect_unmanaged, "unmanaged_inspect"),
    RouteSpec("POST", re.compile(r"^/api/unmanaged/takeover/check$"), _h_check_takeover, "unmanaged_takeover_check"),
    RouteSpec("POST", re.compile(r"^/api/unmanaged/takeover$"), _h_take_over, "unmanaged_takeover"),
    RouteSpec("GET", re.compile(r"^/api/gateway/key$"), _h_get_gateway_key, "gateway_key_get"),
    RouteSpec("POST", re.compile(r"^/api/gateway/key$"), _h_regen_gateway_key, "gateway_key_regen"),
    RouteSpec("POST", re.compile(r"^/api/gateway/test$"), _h_test_gateway, "gateway_test"),
    RouteSpec("POST", re.compile(r"^/api/catalog/reload$"), _h_reload_catalog, "catalog_reload"),
    RouteSpec("GET", re.compile(r"^/api/catalog/options$"), _h_catalog_options, "catalog_options"),
    RouteSpec("GET", re.compile(r"^/api/catalog/models/(?P<id>[^/]+)$"), _h_catalog_model, "catalog_model"),
    RouteSpec("POST", re.compile(r"^/api/catalog/check$"), _h_catalog_check, "catalog_check"),
    RouteSpec("POST", re.compile(r"^/api/catalog/models$"), _h_catalog_create, "catalog_create"),
    RouteSpec("PUT", re.compile(r"^/api/catalog/models/(?P<id>[^/]+)$"), _h_catalog_update, "catalog_update"),
    RouteSpec("DELETE", re.compile(r"^/api/catalog/models/(?P<id>[^/]+)$"), _h_catalog_delete, "catalog_delete"),
    RouteSpec("GET", re.compile(r"^/api/local-comfy$"), _h_local_comfy, "local_comfy"),
    RouteSpec("PUT", re.compile(r"^/api/local-comfy$"), _h_local_comfy_save, "local_comfy_save"),
    RouteSpec("POST", re.compile(r"^/api/local-comfy/test$"), _h_local_comfy_test, "local_comfy_test"),
    RouteSpec("POST", re.compile(r"^/api/local-comfy/start$"), _h_local_comfy_start, "local_comfy_start"),
    RouteSpec("POST", re.compile(r"^/api/local-comfy/stop$"), _h_local_comfy_stop, "local_comfy_stop"),
    RouteSpec("POST", re.compile(r"^/api/local-comfy/free$"), _h_local_comfy_free, "local_comfy_free"),
    RouteSpec("GET", re.compile(_GENERATE + r"/schema$"), _h_generate_schema, "generate_schema"),
    RouteSpec("POST", re.compile(_GENERATE + r"/preview$"), _h_generate_preview, "generate_preview"),
    RouteSpec("POST", re.compile(_GENERATE + r"/jobs$"), _h_generate_submit, "generate_submit"),
    RouteSpec("GET", re.compile(_GENERATE + r"/jobs$"), _h_generate_jobs, "generate_jobs"),
    RouteSpec("GET", re.compile(_GENERATE + r"/jobs/(?P<id>[^/]+)$"), _h_generate_job, "generate_job"),
    RouteSpec("POST", re.compile(_GENERATE + r"/jobs/delete$"), _h_generate_delete, "generate_jobs_delete"),
    RouteSpec("POST", re.compile(_GENERATE + r"/jobs/clear$"), _h_generate_clear, "generate_jobs_clear"),
    RouteSpec("POST", re.compile(_GENERATE + r"/jobs/(?P<id>[^/]+)/cancel$"), _h_generate_cancel, "generate_cancel"),
    RouteSpec(
        "POST", re.compile(_GENERATE + r"/upload$"), _s_generate_upload, "generate_upload", stream=True, origin_required=True
    ),
    RouteSpec("GET", re.compile(_GENERATE + r"/media$"), _s_generate_media, "generate_media", stream=True),
    RouteSpec("GET", re.compile(_GENERATE + r"/ws$"), _s_generate_ws, "generate_ws", stream=True, origin_required=True),
    RouteSpec("PUT", re.compile(r"^/api/page-access$"), _h_page_access, "page_access_set", connection=True),
)

_JS = "application/javascript; charset=utf-8"
_CSS = "text/css; charset=utf-8"

# Explicit allowlist of page assets under manager/web (path -> file relative to web dir, content type).
STATIC_FILES: dict[str, tuple[str, str]] = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", _JS),
    "/api.js": ("api.js", _JS),
    "/generate.js": ("generate.js", _JS),
    "/generate_gpu.js": ("generate_gpu.js", _JS),
    "/generate_view.js": ("generate_view.js", _JS),
    "/catalog_edit.js": ("catalog_edit.js", _JS),
    "/ui/schema_form.js": ("ui/schema_form.js", _JS),
    "/ui/gen_result.js": ("ui/gen_result.js", _JS),
    "/ui/gen_models.js": ("ui/gen_models.js", _JS),
    "/ui/gen_icons.js": ("ui/gen_icons.js", _JS),
    "/ui/gen_float.js": ("ui/gen_float.js", _JS),
    "/ui/gen_notify.js": ("ui/gen_notify.js", _JS),
    "/ui/gen_attach.js": ("ui/gen_attach.js", _JS),
    "/ui/gen_painter.js": ("ui/gen_painter.js", _JS),
    "/ui/gen_history.js": ("ui/gen_history.js", _JS),
    "/ui/gen_compare.js": ("ui/gen_compare.js", _JS),
    "/ui/gen_viewer.js": ("ui/gen_viewer.js", _JS),
    "/ui/gen_settings.js": ("ui/gen_settings.js", _JS),
    "/ui/switch_parts.js": ("ui/switch_parts.js", _JS),
    "/ui/dom.js": ("ui/dom.js", _JS),
    "/ui/catalog_common.js": ("ui/catalog_common.js", _JS),
    "/ui/catalog_cells.js": ("ui/catalog_cells.js", _JS),
    "/ui/catalog_detail.js": ("ui/catalog_detail.js", _JS),
    "/ui/catalog_form.js": ("ui/catalog_form.js", _JS),
    "/generate.css": ("generate.css", _CSS),
    "/catalog.css": ("catalog.css", _CSS),
    "/page_access.js": ("page_access.js", _JS),
}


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


def _match_route(method: str, path: str) -> tuple[RouteSpec | None, dict[str, str]]:
    for spec in ROUTES:
        if spec.method != method:
            continue
        m = spec.pattern.match(path)
        if m is not None:
            return spec, {k: unquote(v) for k, v in m.groupdict().items()}
    return None, {}


def build_manager_handler(
    app: ManagerApp,
    *,
    web_dir: Path | None = None,
) -> type[http.server.BaseHTTPRequestHandler]:
    """Build the HTTP handler class for the management server."""
    assets_dir = web_dir or (app.config.project_root / "manager" / "web")

    class ManagerHandler(LocalHandler):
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
            method = self.command.upper()
            split = urlsplit(self.path)
            path = split.path
            query = parse_qs(split.query, keep_blank_values=False)

            try:
                static = STATIC_FILES.get(path) if method in ("GET", "HEAD") else None
                matched_spec, params = (None, {}) if static is not None else _match_route(method, path)
                # Matching is pure, so the rule still decides before anything is served or reported missing;
                # it runs after it only to know whether this route also requires Origin.
                refusal = self.refusal(origin_required=matched_spec is not None and matched_spec.origin_required)
                if refusal is not None:
                    raise ApiError(ErrorCode.forbidden_origin, f"禁止访问：{refusal}")

                # Static assets (GET / and GET /app.js).
                if static is not None:
                    filename, ctype = static
                    fpath = assets_dir / filename
                    if not fpath.is_file():
                        raise ApiError(ErrorCode.not_found, f"静态资源不存在：{filename}")
                    self._send_bytes(200, ctype, fpath.read_bytes())
                    return

                if matched_spec is None:
                    if method in _WRITE_METHODS:
                        _check_json_content_type(self.headers)
                    raise ApiError(ErrorCode.not_found, f"未知接口：{method} {path}")
                if matched_spec.stream:
                    matched_spec.handler(app, params, self)  # type: ignore[call-arg]
                    return
                if method in _WRITE_METHODS:
                    _check_json_content_type(self.headers)

                body = self._read_json_body() if method in _WRITE_METHODS else {}
                if matched_spec.connection:
                    status, result = matched_spec.handler(app, params, query, body, self.connection)  # type: ignore[call-arg]
                else:
                    status, result = matched_spec.handler(app, params, query, body)  # type: ignore[call-arg]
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
    """Lifecycle wrapper around the management HTTP server, always on the wildcard address (0.0.0.0:8766);
    who is served is decided per connection and per request, never by rebinding."""

    def __init__(
        self,
        app: ManagerApp,
        *,
        port: int | None = None,
        web_dir: Path | None = None,
        port_holder_fn: Callable[..., procs.PortHolder] = procs.port_holder,
    ) -> None:
        self.app = app
        self.port = app.config.manager_port if port is None else port
        self._handler_cls = build_manager_handler(app, web_dir=web_dir)
        self._port_holder_fn = port_holder_fn
        self._httpd: LocalHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def bound_port(self) -> int:
        assert self._httpd is not None
        return int(self._httpd.server_address[1])

    def start(self) -> None:
        httpd = bind_tcp_server(
            "0.0.0.0",
            self.port,
            self._handler_cls,
            lsof_bin=self.app.config.lsof_bin,
            port_holder_fn=self._port_holder_fn,
            server_factory=functools.partial(LocalHTTPServer, lan_enabled=self.app.page_access.enabled),
        )
        assert isinstance(httpd, LocalHTTPServer)
        self._httpd = httpd
        self.app.page_access.serve(self.bound_port, httpd.close_lan_connections)
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={"poll_interval": 0.1},
            daemon=True,
            name="colab-manager-http",
        )
        self._thread.start()

    def stop(self) -> None:
        self.app.page_access.serve(None, None)
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
