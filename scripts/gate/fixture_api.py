"""Catalog-editing, local-connection, and 生成 endpoints of the screenshot tool's fixture server.

Answers from the fixtures in tests/fixtures/{catalog,generate} (written by scripts/gate/api_fixtures.py
from the real backend code) and from the current state fixture, with the manager's status codes:

  GET    /api/catalog/options                  options
  GET    /api/catalog/models/{id}              model_{id}, else 404
  POST   /api/catalog/check                    check_ok when every weight row is complete and the name is
                                               set, else check_reasons; fingerprint = the state's catalog
  POST   /api/catalog/models                   409 error_changed on a stale fingerprint, 422 error_invalid
                                               without a name, else 201 with the state's catalog
  PUT    /api/catalog/models/{id}              409 error_in_use when the state says edit is not allowed,
                                               409 error_changed, 404, else 200 with the state's catalog
  DELETE /api/catalog/models/{id}              the same with delete
  GET    /api/local-comfy                      the state's local_comfy
  PUT    /api/local-comfy                      400 error_local_url for an address that is not this PC or a
                                               private one; a save that switches the connection off while the
                                               state's runtime can be controlled and runs stops it (the page moves
                                               to local_disabled), one that switches it on while it can be and
                                               does not run starts it (local_connecting), and the page gets that
                                               state's local_comfy; else the state's local_comfy (nothing is stored)
  POST   /api/local-comfy/test                 the same 400, else local_test when the state's connection is
                                               up, else local_test_failed
  POST   /api/local-comfy/start                409 not_offered when the state's runtime cannot be controlled
                                               (its reason) or already runs, else the page moves to the state
                                               local_connecting (started, not answering yet) and gets its local_comfy
  POST   /api/local-comfy/stop                 409 not_offered when it cannot be controlled or does not run, else
                                               the page moves to local_stopped and gets its local_comfy
  POST   /api/local-comfy/free                 204 while the state's connection is up, else 409 not_offered
  GET    /api/generate/{m}/{e}/schema          404 for an unknown instance, 409 not_offered with the
                                               instance's reason, else schema_image / schema_video (for a
                                               local model whose optional weights are missing:
                                               schema_image_local)
  POST   /api/generate/{m}/{e}/preview         preview_* chosen by the images, reference mode, and mask the
                                               params hold (400 error_preview for more than one mask; nulls
                                               for a video instance); 409 when not offered
  POST   /api/generate/{m}/{e}/jobs            409 when not offered, 400 when a switch the target cannot run
                                               is on (the schema's requirement reason), 422 error_rejected
                                               when steps > 100, else submit (and the event stream of that
                                               client gets the scripted frames ready: ws_{kind}_failed when
                                               the prompt is that script's `prompt`, else ws_{kind})
  GET    /api/generate/{m}/{e}/jobs            jobs_image / jobs_video (jobs_local on the local ComfyUI);
                                               after a submit on that instance, jobs_{kind}_{status} with
                                               the status the frames released so far lead to
                                               (ws_{kind}.job_status)
  GET    /api/generate/{m}/{e}/jobs/{id}       the job_* fixture of that id, else 404 error_job_missing
  POST   /api/generate/{m}/{e}/jobs/{id}/cancel  cancel for a queued or running job, else cancel_nothing; the job a
                                               submit made, cancelled while still queued, leaves the job list
                                               (as ComfyUI drops a cancelled queue item)
  POST   /api/generate/{m}/{e}/jobs/delete     400 unless the ids look like job ids, else delete on the local
                                               ComfyUI (the records went with their files) and
                                               delete_records_only on a cloud instance (deployed before the
                                               routes that delete the files); the ids leave that instance's job
                                               list until the next reset
  POST   /api/generate/{m}/{e}/jobs/clear      clear on the local ComfyUI, delete_records_only on a cloud instance;
                                               the finished jobs leave the list the same way
  POST   /api/generate/{m}/{e}/upload          403 without Origin, else upload with the sent file name
  GET    /api/generate/{m}/{e}/media?...       a 1600×900 PNG (image) or an empty MP4 body (video)
  GET    /api/generate/{m}/{e}/ws?clientId=    WebSocket (Origin required); frames are sent only on
  POST   /__fixture/ws {client_id, count}        request: the next `count` frames, or all when null
  PUT    /api/page-access                      500 internal: the manager's answer when the setting cannot be
                                               saved, stating the state's value as the one in force (the page
                                               must redraw the switch from the state, not from the click)
  POST   /api/unmanaged/*                      the take-over endpoints (scripts/gate/fixture_takeover.py)
  POST   /api/machines/{id}/switch[/check]     更换模型 (scripts/gate/fixture_switch.py)

Every write route answers as manager/server.py does for a page request without a JSON body: 415
unsupported_media_type from the manager's own rule (server._check_json_content_type) on a write to a JSON route
(a stream route such as upload is exempt, as there). Each submit's body and each uploaded file (name, bytes, PNG
size) are recorded for the checks (submits(), uploads()).
"""

from __future__ import annotations

import base64
import hashlib
import ipaddress
import json
import queue
import re
import struct
import threading
import zlib
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, unquote, urlsplit

from manager import server as manager_server
from manager.contract import ApiError
from scripts.gate.fixture_switch import SwitchAnswers
from scripts.gate.fixture_takeover import TakeoverAnswers

_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
_GENERATE = re.compile(r"^/api/generate/(?P<m>[^/]+)/(?P<e>[^/]+)/(?P<what>schema|preview|jobs|upload|media|ws)(?:/(?P<rest>.+))?$")
_JOB_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_LAN_NETWORKS = tuple(ipaddress.IPv4Network(n) for n in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16"))
_IN_FLIGHT = ("pending", "in_progress")
# The states the manager shows right after the page started / stopped the local runtime, and after a save switched
# the connection off with it.
_STARTED, _STOPPED, _SWITCHED_OFF = "local_connecting", "local_stopped", "local_disabled"
_MODEL = re.compile(r"^/api/catalog/models/(?P<id>[^/]+)$")
# The one request rule's refusal for a page request without Origin, as the manager's page renders it
# ("禁止访问：" + manager.local_access.ORIGIN_MISSING); stdlib only here, so the text is repeated.
_ORIGIN_MISSING = "禁止访问：缺少 Origin：此请求只接受来自页面的请求"


def _media_png() -> bytes:
    """Every output and reference image: 16:9 like the fixture records, and larger than the window, so 放大查看 has
    something to zoom into and pan across."""
    def chunk(tag: bytes, payload: bytes) -> bytes:
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)

    width, height = 1600, 900
    raw = b"".join(b"\x00" + bytes((40, 90 + y * 120 // height, 160)) * width for y in range(height))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


def _png_size(data: bytes) -> tuple[int, int] | None:
    """Width and height from a PNG's header, None for anything else."""
    if data[:8] != b"\x89PNG\r\n\x1a\n" or len(data) < 24:
        return None
    width, height = struct.unpack(">II", data[16:24])
    return width, height


def _ws_frame(text: str) -> bytes:
    data = text.encode("utf-8")
    if len(data) < 126:
        head = struct.pack(">BB", 0x81, len(data))
    elif len(data) < 65536:
        head = struct.pack(">BBH", 0x81, 126, len(data))
    else:
        head = struct.pack(">BBQ", 0x81, 127, len(data))
    return head + data


class FixtureApi:
    def __init__(
        self, project_root: Path, state: Callable[[], dict[str, Any]],
        select_state: Callable[[str], None] = lambda _name: None,
    ) -> None:
        self._state = state
        self.takeover = TakeoverAnswers(project_root, select_state)
        self.switch = SwitchAnswers(project_root, state, select_state)
        self._select_state = select_state
        self._catalog = self._load(project_root / "tests" / "fixtures" / "catalog")
        self._generate = self._load(project_root / "tests" / "fixtures" / "generate")
        self._png = _media_png()
        self._lock = threading.Lock()
        self._streams: dict[str, queue.Queue[str | None]] = {}
        self._connections: dict[str, int] = {}
        # client id -> the scripted run of its last submit: {"kind", "frames", "job_status", "sent"}
        self._scripts: dict[str, dict[str, Any]] = {}
        self._submitted: dict[tuple[str, str], str] = {}  # instance -> client id of its last submit
        self._submits: list[dict[str, Any]] = []  # {"machine", "entry", "body"} of every submit, in order
        self._uploads: list[dict[str, Any]] = []  # {"machine", "entry", "name", "bytes", "png"} of every upload
        self._dropped: set[tuple[str, str]] = set()  # instances whose submitted job was cancelled while queued
        self._deleted: set[tuple[str, str, str]] = set()  # (machine, entry, job id) deleted or cleared since the last reset
        self._power: list[str] = []  # "start" / "stop" / "free" asked of the local runtime since the last reset

    @staticmethod
    def _load(folder: Path) -> dict[str, Any]:
        return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("*.json"))}

    @staticmethod
    def handles(path: str) -> bool:
        return SwitchAnswers.handles(path) or path.startswith(
            ("/api/catalog/options", "/api/catalog/check", "/api/catalog/models", "/api/generate/", "/api/unmanaged/",
             "/api/local-comfy", "/__fixture/")
        )

    # ---------------------------------------------------------------- dispatch

    @staticmethod
    def _write_refusal(method: str, path: str, headers: Any) -> ApiError | None:
        """The manager's answer to a write without a JSON body on a JSON route (its own rule and route table)."""
        if method not in manager_server._WRITE_METHODS or not path.startswith("/api/"):
            return None
        spec, _ = manager_server._match_route(method, path)
        if spec is not None and spec.stream:
            return None
        try:
            manager_server._check_json_content_type(headers)
        except ApiError as exc:
            return exc
        return None

    def respond(self, handler: BaseHTTPRequestHandler) -> None:
        path = urlsplit(handler.path).path
        method = handler.command.upper()
        refusal = self._write_refusal(method, path, handler.headers)
        if refusal is not None:
            return self._json(handler, refusal.status, refusal.to_response().model_dump(mode="json"))
        upload = path.endswith("/upload")  # multipart: read by the upload route itself
        body = self._json_body(handler) if method in ("POST", "PUT", "DELETE") and not upload else {}
        if path == "/__fixture/ws" and method == "POST":
            return self._json(handler, 200, {"sent": self.release_frames(body.get("client_id", ""), body.get("count"))})
        if path.startswith("/api/unmanaged/") and method == "POST":
            return self._json(handler, *self.takeover.answer(path, body))
        if SwitchAnswers.handles(path) and method == "POST":
            return self._json(handler, *self.switch.answer(path, handler.headers, body))
        if path.startswith("/api/catalog/"):
            return self._catalog_route(handler, method, path, body)
        if path.startswith("/api/local-comfy"):
            return self._local_route(handler, method, path, body)
        if path == "/api/page-access" and method == "PUT":
            in_force = "开启" if self._state()["page_access"]["lan_enabled"] else "关闭"
            message = f"设置未能保存，当前生效：{in_force}。原因：[Errno 28] No space left on device"
            return self._json(handler, 500, self._error("internal", message))
        match = _GENERATE.match(path)
        if match:
            rest = unquote(match["rest"]) if match["rest"] else None
            return self._generate_route(handler, method, unquote(match["m"]), unquote(match["e"]), match["what"], rest, body)
        self._json(handler, 404, self._error("not_found", f"未知接口：{method} {path}"))

    # ---------------------------------------------------------------- catalog

    def _catalog_route(self, handler: BaseHTTPRequestHandler, method: str, path: str, body: dict[str, Any]) -> None:
        catalog = self._state()["catalog"]
        if path == "/api/catalog/options" and method == "GET":
            return self._json(handler, 200, self._catalog["options"])
        if path == "/api/catalog/check" and method == "POST":
            draft = body.get("draft") if isinstance(body.get("draft"), dict) else None
            if draft is None:
                return self._json(handler, 400, self._error("invalid_request", "请求参数无效：draft 必须为对象"))
            files = ((draft.get("comfyui") or {}).get("files")) or []
            complete = bool(draft.get("name")) and all(f.get("repo") and f.get("path") and f.get("folder") for f in files)
            result = dict(self._catalog["check_ok" if complete else "check_reasons"], fingerprint=catalog["fingerprint"])
            return self._json(handler, 200, result)
        if path == "/api/catalog/models" and method == "POST":
            if body.get("fingerprint") != catalog["fingerprint"]:
                return self._json(handler, 409, self._catalog["error_changed"])
            if not (body.get("draft") or {}).get("name"):
                return self._json(handler, 422, self._catalog["error_invalid"])
            return self._json(handler, 201, catalog)
        match = _MODEL.match(path)
        if match is None:
            return self._json(handler, 404, self._error("not_found", f"未知接口：{method} {path}"))
        model_id = unquote(match["id"])
        model = next((m for m in catalog["models"] if m["id"] == model_id), None)
        if method == "GET":
            detail = self._catalog.get(f"model_{model_id}")
            return self._json(handler, 200, detail) if detail else self._json(handler, 404, self._error("not_found", f"目录中没有模型 {model_id}"))
        if model is None:
            return self._json(handler, 404, self._error("not_found", f"目录中没有模型 {model_id}"))
        action = model["edit"] if method == "PUT" else model["delete"]
        if not action["allowed"]:
            return self._json(handler, 409, self._catalog["error_in_use"])
        if body.get("fingerprint") != catalog["fingerprint"]:
            return self._json(handler, 409, self._catalog["error_changed"])
        self._json(handler, 200, catalog)

    # ---------------------------------------------------------------- local ComfyUI

    @staticmethod
    def _local_url_ok(url: str) -> bool:
        """This PC or a private address (stdlib only here; the manager's own rule is manager/local_comfy.py)."""
        host = urlsplit(str(url)).hostname or ""
        if host == "localhost":
            return True
        try:
            ip = ipaddress.IPv4Address(host)
        except ValueError:
            return False
        return ip.is_loopback or any(ip in net for net in _LAN_NETWORKS)

    def _local_route(self, handler: BaseHTTPRequestHandler, method: str, path: str, body: dict[str, Any]) -> None:
        local = self._state()["local_comfy"]
        if path == "/api/local-comfy" and method == "GET":
            return self._json(handler, 200, local)
        if path == "/api/local-comfy" and method == "PUT":
            if not self._local_url_ok(body.get("url", "")):
                return self._json(handler, 400, self._generate["error_local_url"])
            on, runtime = body.get("enabled") is True, local["runtime"]
            if on != local["enabled"] and runtime["controls"] and runtime["running"] != on:  # the runtime follows the switch
                with self._lock:
                    self._power.append("start" if on else "stop")
                self._select_state(_STARTED if on else _SWITCHED_OFF)
                return self._json(handler, 200, self._state()["local_comfy"])
            return self._json(handler, 200, local)
        if path == "/api/local-comfy/test" and method == "POST":
            if not self._local_url_ok(body.get("url", "")):
                return self._json(handler, 400, self._generate["error_local_url"])
            return self._json(handler, 200, self._generate["local_test" if local["status"] == "connected" else "local_test_failed"])
        if path in ("/api/local-comfy/start", "/api/local-comfy/stop") and method == "POST":
            runtime = local["runtime"]
            start = path.endswith("/start")
            with self._lock:
                self._power.append("start" if start else "stop")
            if not runtime["controls"]:
                return self._json(handler, 409, self._error("not_offered", runtime["reason"]))
            if runtime["running"] == start:
                return self._json(handler, 409, self._error("not_offered", "本机 ComfyUI 已在运行" if start else "本机 ComfyUI 没有在运行"))
            self._select_state(_STARTED if start else _STOPPED)
            return self._json(handler, 200, self._state()["local_comfy"])
        if path == "/api/local-comfy/free" and method == "POST":
            with self._lock:
                self._power.append("free")
            if local["status"] != "connected":
                return self._json(handler, 409, self._error("not_offered", local["reason"] or "本机 ComfyUI 未连接"))
            return self._empty(handler, 204)
        self._json(handler, 404, self._error("not_found", f"未知接口：{method} {path}"))

    # ---------------------------------------------------------------- 生成

    def _instance(self, machine_id: str, entry_id: str) -> dict[str, Any] | None:
        for machine in self._state().get("machines", []):
            if machine["id"] == machine_id:
                for inst in machine["instances"]:
                    if inst["entry_id"] == entry_id and inst.get("generate") is not None:
                        return inst
        return None

    def _local_model(self, entry_id: str) -> tuple[dict[str, Any] | None, int, dict[str, Any] | None]:
        """The local model `entry_id` as the state shows it, or the status and error the manager answers instead."""
        local = self._state()["local_comfy"]
        if not local["enabled"]:
            return None, 409, self._error("not_offered", "本机 ComfyUI 未启用")
        model = next((m for m in local["models"] if m["entry_id"] == entry_id), None)
        if model is None:
            return None, 404, self._error("not_found", f"本机没有可用于生成的模型 {entry_id}")
        return model, 200, None

    def _schema_name(self, machine_id: str, kind: str) -> str:
        """The schema fixture of a target: the local one when the local ComfyUI lacks an optional weight."""
        if machine_id == "local":
            weights = next(m for m in self._state()["local_comfy"]["models"] if m["kind"] == kind)["weights"]
            if any(w["current"] is None for w in weights):
                return f"schema_{kind}_local"
        return f"schema_{kind}"

    @staticmethod
    def _refusal(schema: dict[str, Any], params: dict[str, Any]) -> str | None:
        """The reason of a requirement that applies to a switch that is on (what fill() refuses), if any."""
        for param in schema["params"]:
            if params.get(param["name"]) is not True:
                continue
            for req in param["requires"]:
                present = isinstance(params.get(req["media_param"]), list) and bool(params.get(req["media_param"]))
                if req["reason"] and (req["media_param"] is None or present == req["media_present"]):
                    return req["reason"]
        return None

    def _preview(self, kind: str, body: dict[str, Any]) -> tuple[int, Any]:
        if kind != "image":
            return 200, {"mode": None, "mode_label": None, "width": None, "height": None, "summary": None, "ignored": [], "base": None}
        params = body.get("params") if isinstance(body.get("params"), dict) else {}
        images, masks = params.get("images") or [], params.get("mask") or []
        if len(masks) > 1:
            return 400, self._generate["error_preview"]
        if not images:
            return 200, self._generate["preview_t2i"]
        if params.get("ref_mode") == "reference":
            return 200, self._generate["preview_mask_ignored" if masks else "preview_reference"]
        known = bool((body.get("media_sizes") or {}).get("images"))
        if masks:
            return 200, self._generate["preview_inpaint"]
        return 200, self._generate["preview_edit" if known else "preview_unknown_size"]

    def _job_route(
        self, handler: BaseHTTPRequestHandler, method: str, instance: tuple[str, str], kind: str, rest: str, body: dict[str, Any]
    ) -> None:
        details = {d["job"]["id"]: d for name, d in self._generate.items() if name.startswith("job_")}
        if method == "POST" and rest in ("delete", "clear"):
            ids = body.get("ids")
            if rest == "delete" and not (isinstance(ids, list) and 0 < len(ids) <= 200 and all(isinstance(i, str) and _JOB_ID.match(i) for i in ids)):
                return self._json(handler, 400, self._error("invalid_request", "请求参数无效：ids: 需要 1 到 200 个任务 ID"))
            if rest == "clear":
                ids = [j["id"] for j in self._jobs(*instance, kind)["jobs"] if j["status"] not in _IN_FLIGHT]
            with self._lock:
                self._deleted.update((*instance, i) for i in ids)
            return self._json(handler, 200, self._generate[rest if instance[0] == "local" else "delete_records_only"])
        job_id, _, action = rest.partition("/")
        if not _JOB_ID.match(job_id):
            return self._json(handler, 400, self._error("invalid_request", f"无效的任务 ID：{job_id}"))
        if method == "POST" and action == "cancel":
            if job_id == self._generate["submit"]["prompt_id"] and self._own_status(instance) == "pending":
                with self._lock:
                    self._dropped.add(instance)
                return self._json(handler, 200, self._generate["cancel"])
            running = job_id in details and details[job_id]["job"]["status"] in _IN_FLIGHT
            return self._json(handler, 200, self._generate["cancel" if running else "cancel_nothing"])
        if method == "GET" and not action:
            if job_id in details:
                return self._json(handler, 200, details[job_id])
            return self._json(handler, 404, self._generate["error_job_missing"])
        self._json(handler, 404, self._error("not_found", f"未知接口：{method} /jobs/{rest}"))

    def _generate_route(
        self, handler: BaseHTTPRequestHandler, method: str, machine_id: str, entry_id: str, what: str, rest: str | None,
        body: dict[str, Any],
    ) -> None:
        if machine_id == "local":
            model, status, error = self._local_model(entry_id)
            if model is None:
                return self._json(handler, status, error)
            inst = {"kind": model["kind"], "generate": model["generate"]}
            # a target that cannot be reached answers the same for everything: its reason
            if self._state()["local_comfy"]["status"] != "connected":
                return self._json(handler, 409, self._error("not_offered", model["generate"]["reason"]))
        else:
            inst = self._instance(machine_id, entry_id)
        if inst is None:
            return self._json(handler, 404, self._error("not_found", f"机器 {machine_id} 上没有图像/视频实例 {entry_id}"))
        kind = inst["kind"]
        offered = inst["generate"]["allowed"]
        if what == "schema":
            if not offered:
                return self._json(handler, 409, self._error("not_offered", inst["generate"]["reason"]))
            return self._json(handler, 200, self._generate[self._schema_name(machine_id, kind)])
        if what == "preview":
            if not offered:
                return self._json(handler, 409, self._error("not_offered", inst["generate"]["reason"]))
            return self._json(handler, *self._preview(kind, body))
        if what == "jobs" and rest is not None:
            return self._job_route(handler, method, (machine_id, entry_id), kind, rest, body)
        if what == "jobs" and method == "POST":
            if not offered:
                return self._json(handler, 409, self._error("not_offered", inst["generate"]["reason"]))
            params = body.get("params") if isinstance(body.get("params"), dict) else {}
            refusal = self._refusal(self._generate[self._schema_name(machine_id, kind)], params)
            if refusal is not None:
                return self._json(handler, 400, self._error("invalid_request", refusal))
            if isinstance(params.get("steps"), int) and params["steps"] > 100:
                return self._json(handler, 422, self._generate["error_rejected"])
            client_id = str(body.get("client_id", ""))
            with self._lock:
                self._submits.append({"machine": machine_id, "entry": entry_id, "body": body})
                self._dropped.discard((machine_id, entry_id))
                self._deleted.discard((machine_id, entry_id, self._generate["submit"]["prompt_id"]))
            failing = self._generate[f"ws_{kind}_failed"]
            script = failing if params.get("prompt") == failing["prompt"] else self._generate[f"ws_{kind}"]
            with self._lock:
                self._scripts[client_id] = {"kind": kind, "frames": script["frames"], "job_status": script["job_status"], "sent": 0}
                self._submitted[(machine_id, entry_id)] = client_id
            return self._json(handler, 200, self._generate["submit"])
        if what == "jobs":
            return self._json(handler, 200, self._jobs(machine_id, entry_id, kind))
        if what == "upload":
            if not (handler.headers.get("Origin") or "").strip():
                return self._json(handler, 403, self._error("forbidden_origin", _ORIGIN_MISSING))
            name, data = self._uploaded_file(handler)
            with self._lock:
                self._uploads.append({"machine": machine_id, "entry": entry_id, "name": name, "bytes": len(data), "png": _png_size(data)})
            return self._json(handler, 200, dict(self._generate["upload"], name=name))
        if what == "media":
            if kind == "video":
                return self._send(handler, 200, "video/mp4", b"")
            return self._send(handler, 200, "image/png", self._png)
        return self._websocket(handler)

    def _own_status(self, instance: tuple[str, str]) -> str | None:
        """The status the released frames give the job of that instance's last submit (None before any)."""
        with self._lock:
            client_id = self._submitted.get(instance)
            script = self._scripts.get(client_id) if client_id is not None else None
            if script is None:
                return None
            return script["job_status"][script["sent"] - 1] if script["sent"] else "pending"

    def _jobs(self, machine_id: str, entry_id: str, kind: str) -> dict[str, Any]:
        doc = self._generate[self._jobs_fixture(machine_id, entry_id, kind)]
        own = self._generate["submit"]["prompt_id"]
        with self._lock:
            gone = {i for m, e, i in self._deleted if (m, e) == (machine_id, entry_id)}
            if (machine_id, entry_id) in self._dropped:
                gone.add(own)
        return {**doc, "jobs": [j for j in doc["jobs"] if j["id"] not in gone]} if gone else doc

    def _jobs_fixture(self, machine_id: str, entry_id: str, kind: str) -> str:
        with self._lock:
            client_id = self._submitted.get((machine_id, entry_id))
            script = self._scripts.get(client_id) if client_id is not None else None
            if script is None:
                return "jobs_local" if machine_id == "local" else f"jobs_{kind}"
            status = script["job_status"][script["sent"] - 1] if script["sent"] else "pending"
        return f"jobs_{kind}_{status}"

    @staticmethod
    def _json_body(handler: BaseHTTPRequestHandler) -> dict[str, Any]:
        length = int(handler.headers.get("Content-Length", "0") or "0")
        raw = handler.rfile.read(length) if length else b""
        doc = json.loads(raw.decode("utf-8")) if raw else {}
        return doc if isinstance(doc, dict) else {}

    @staticmethod
    def _uploaded_file(handler: BaseHTTPRequestHandler) -> tuple[str, bytes]:
        """The multipart body's file: its name and its bytes."""
        length = int(handler.headers.get("Content-Length", "0") or "0")
        raw = handler.rfile.read(length) if length else b""
        match = re.search(rb'filename="([^"]+)"', raw)
        name = match.group(1).decode("utf-8", errors="replace") if match else "upload.png"
        boundary = (handler.headers.get("Content-Type") or "").partition("boundary=")[2].strip('"').encode()
        part = raw.split(b"--" + boundary)[1] if boundary and raw.count(b"--" + boundary) >= 2 else b""
        data = part.partition(b"\r\n\r\n")[2].removesuffix(b"\r\n")
        return name, data

    # ---------------------------------------------------------------- scripted event stream

    def _websocket(self, handler: BaseHTTPRequestHandler) -> None:
        if not (handler.headers.get("Origin") or "").strip():
            return self._json(handler, 403, self._error("forbidden_origin", _ORIGIN_MISSING))
        key = handler.headers.get("Sec-WebSocket-Key", "")
        client_id = (parse_qs(urlsplit(handler.path).query).get("clientId") or [""])[0]
        accept = base64.b64encode(hashlib.sha1((key + _WS_GUID).encode()).digest()).decode()
        handler.send_response(101, "Switching Protocols")
        handler.send_header("Upgrade", "websocket")
        handler.send_header("Connection", "Upgrade")
        handler.send_header("Sec-WebSocket-Accept", accept)
        handler.end_headers()
        handler.close_connection = True
        frames: queue.Queue[str | None] = queue.Queue()
        with self._lock:
            old = self._streams.get(client_id)
            if old is not None:
                old.put(None)
            self._streams[client_id] = frames
            self._connections[client_id] = self._connections.get(client_id, 0) + 1
        try:
            while True:
                text = frames.get()
                if text is None:
                    return
                handler.wfile.write(_ws_frame(text))
                handler.wfile.flush()
        except OSError:
            return
        finally:
            with self._lock:
                if self._streams.get(client_id) is frames:
                    del self._streams[client_id]

    def release_frames(self, client_id: str, count: int | None) -> int:
        """Send the next `count` scripted frames (all when None) to that client's open stream."""
        with self._lock:
            stream = self._streams.get(client_id)
            script = self._scripts.get(client_id)
            if stream is None or script is None:
                return 0
            rest = script["frames"][script["sent"]:]
            take = rest if count is None else rest[: max(0, int(count))]
            script["sent"] += len(take)
        for frame in take:
            stream.put(json.dumps(frame, ensure_ascii=False))
        return len(take)

    def submitted_client(self, machine_id: str, entry_id: str) -> str | None:
        """The client id that last submitted on that instance (None before any submit)."""
        with self._lock:
            return self._submitted.get((machine_id, entry_id))

    def connections(self, client_id: str) -> int:
        """How many event streams that client has opened (a reload opens a new one)."""
        with self._lock:
            return self._connections.get(client_id, 0)

    def fixture(self, folder: str, name: str) -> Any:
        """A loaded catalog / generate fixture, for the checks' expected values."""
        return {"catalog": self._catalog, "generate": self._generate}[folder][name]

    def reset(self) -> None:
        """Forget every submit, upload, delete, and local runtime request (open streams stay)."""
        with self._lock:
            self._scripts.clear()
            self._submitted.clear()
            self._submits.clear()
            self._uploads.clear()
            self._dropped.clear()
            self._deleted.clear()
            self._power.clear()

    def power(self) -> list[str]:
        """What was asked of the local runtime since the last reset ("start" / "stop" / "free"), in order."""
        with self._lock:
            return list(self._power)

    def submits(self, machine_id: str, entry_id: str) -> list[dict[str, Any]]:
        """The bodies of the submits on that instance since the last reset, in order."""
        with self._lock:
            return [dict(s["body"]) for s in self._submits if (s["machine"], s["entry"]) == (machine_id, entry_id)]

    def uploads(self, machine_id: str, entry_id: str) -> list[dict[str, Any]]:
        """The files uploaded to that instance since the last reset: {name, bytes, png: (width, height) | None}."""
        with self._lock:
            return [dict(u) for u in self._uploads if (u["machine"], u["entry"]) == (machine_id, entry_id)]

    def close(self) -> None:
        with self._lock:
            for stream in self._streams.values():
                stream.put(None)

    # ---------------------------------------------------------------- responses

    @staticmethod
    def _error(code: str, message: str) -> dict[str, Any]:
        return {"error": {"code": code, "message": message, "details": None}}

    @staticmethod
    def _empty(handler: BaseHTTPRequestHandler, status: int) -> None:
        handler.send_response(status)
        handler.send_header("Cache-Control", "no-store")
        handler.send_header("Content-Length", "0")
        handler.end_headers()

    @staticmethod
    def _send(handler: BaseHTTPRequestHandler, status: int, ctype: str, raw: bytes) -> None:
        handler.send_response(status)
        handler.send_header("Cache-Control", "no-store")
        handler.send_header("Content-Type", ctype)
        handler.send_header("Content-Length", str(len(raw)))
        handler.end_headers()
        handler.wfile.write(raw)

    def _json(self, handler: BaseHTTPRequestHandler, status: int, doc: Any) -> None:
        self._send(handler, status, "application/json; charset=utf-8", json.dumps(doc, ensure_ascii=False).encode("utf-8"))
