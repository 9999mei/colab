"""Catalog-editing and 生成 endpoints of the screenshot tool's fixture server.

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
  GET    /api/generate/{m}/{e}/schema          404 for an unknown instance, 409 not_offered with the
                                               instance's reason, else schema_image / schema_video
  POST   /api/generate/{m}/{e}/jobs            409 when not offered, 422 error_rejected when steps > 100,
                                               else submit (and the event stream of that client gets the
                                               scripted frames ready: ws_{kind}_failed when the prompt is
                                               that script's `prompt`, else ws_{kind})
  GET    /api/generate/{m}/{e}/jobs            jobs_image / jobs_video; after a submit on that instance,
                                               jobs_{kind}_{status} with the status the frames released so
                                               far lead to (ws_{kind}.job_status)
  POST   /api/generate/{m}/{e}/upload          403 without Origin, else upload with the sent file name
  GET    /api/generate/{m}/{e}/media?...       a small PNG (image) or an empty MP4 body (video)
  GET    /api/generate/{m}/{e}/ws?clientId=    WebSocket (Origin required); frames are sent only on
  POST   /__fixture/ws {client_id, count}        request: the next `count` frames, or all when null
  PUT    /api/page-access                      500 internal: the manager's answer when the setting cannot be
                                               saved, stating the state's value as the one in force (the page
                                               must redraw the switch from the state, not from the click)
  POST   /api/unmanaged/*                      the take-over endpoints (scripts/gate/fixture_takeover.py)

Stdlib only (runs inside the screenshot tool).
"""

from __future__ import annotations

import base64
import hashlib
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

from scripts.gate.fixture_takeover import TakeoverAnswers

_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
_GENERATE = re.compile(r"^/api/generate/(?P<m>[^/]+)/(?P<e>[^/]+)/(?P<what>schema|jobs|upload|media|ws)$")
_MODEL = re.compile(r"^/api/catalog/models/(?P<id>[^/]+)$")
# The one request rule's refusal for a page request without Origin, as the manager's page renders it
# ("禁止访问：" + manager.local_access.ORIGIN_MISSING); stdlib only here, so the text is repeated.
_ORIGIN_MISSING = "禁止访问：缺少 Origin：此请求只接受来自页面的请求"


def _tiny_png() -> bytes:
    def chunk(tag: bytes, payload: bytes) -> bytes:
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)

    width, height = 64, 36
    raw = b"".join(b"\x00" + bytes((40, 90 + y * 3, 160)) * width for y in range(height))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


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
        self._catalog = self._load(project_root / "tests" / "fixtures" / "catalog")
        self._generate = self._load(project_root / "tests" / "fixtures" / "generate")
        self._png = _tiny_png()
        self._lock = threading.Lock()
        self._streams: dict[str, queue.Queue[str | None]] = {}
        self._connections: dict[str, int] = {}
        # client id -> the scripted run of its last submit: {"kind", "frames", "job_status", "sent"}
        self._scripts: dict[str, dict[str, Any]] = {}
        self._submitted: dict[tuple[str, str], str] = {}  # instance -> client id of its last submit

    @staticmethod
    def _load(folder: Path) -> dict[str, Any]:
        return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("*.json"))}

    @staticmethod
    def handles(path: str) -> bool:
        return path.startswith(
            ("/api/catalog/options", "/api/catalog/check", "/api/catalog/models", "/api/generate/", "/api/unmanaged/", "/__fixture/")
        )

    # ---------------------------------------------------------------- dispatch

    def respond(self, handler: BaseHTTPRequestHandler) -> None:
        path = urlsplit(handler.path).path
        method = handler.command.upper()
        upload = path.endswith("/upload")  # multipart: read by the upload route itself
        body = self._json_body(handler) if method in ("POST", "PUT", "DELETE") and not upload else {}
        if path == "/__fixture/ws" and method == "POST":
            return self._json(handler, 200, {"sent": self.release_frames(body.get("client_id", ""), body.get("count"))})
        if path.startswith("/api/unmanaged/") and method == "POST":
            return self._json(handler, *self.takeover.answer(path, body))
        if path.startswith("/api/catalog/"):
            return self._catalog_route(handler, method, path, body)
        if path == "/api/page-access" and method == "PUT":
            in_force = "开启" if self._state()["page_access"]["lan_enabled"] else "关闭"
            message = f"设置未能保存，当前生效：{in_force}。原因：[Errno 28] No space left on device"
            return self._json(handler, 500, self._error("internal", message))
        match = _GENERATE.match(path)
        if match:
            return self._generate_route(handler, method, unquote(match["m"]), unquote(match["e"]), match["what"], body)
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

    # ---------------------------------------------------------------- 生成

    def _instance(self, machine_id: str, entry_id: str) -> dict[str, Any] | None:
        for machine in self._state().get("machines", []):
            if machine["id"] == machine_id:
                for inst in machine["instances"]:
                    if inst["entry_id"] == entry_id and inst.get("generate") is not None:
                        return inst
        return None

    def _generate_route(
        self, handler: BaseHTTPRequestHandler, method: str, machine_id: str, entry_id: str, what: str, body: dict[str, Any]
    ) -> None:
        inst = self._instance(machine_id, entry_id)
        if inst is None:
            return self._json(handler, 404, self._error("not_found", f"机器 {machine_id} 上没有图像/视频实例 {entry_id}"))
        kind = inst["kind"]
        offered = inst["generate"]["allowed"]
        if what == "schema":
            if not offered:
                return self._json(handler, 409, self._error("not_offered", inst["generate"]["reason"]))
            return self._json(handler, 200, self._generate[f"schema_{kind}"])
        if what == "jobs" and method == "POST":
            if not offered:
                return self._json(handler, 409, self._error("not_offered", inst["generate"]["reason"]))
            params = body.get("params") if isinstance(body.get("params"), dict) else {}
            if isinstance(params.get("steps"), int) and params["steps"] > 100:
                return self._json(handler, 422, self._generate["error_rejected"])
            client_id = str(body.get("client_id", ""))
            failing = self._generate[f"ws_{kind}_failed"]
            script = failing if params.get("prompt") == failing["prompt"] else self._generate[f"ws_{kind}"]
            with self._lock:
                self._scripts[client_id] = {"kind": kind, "frames": script["frames"], "job_status": script["job_status"], "sent": 0}
                self._submitted[(machine_id, entry_id)] = client_id
            return self._json(handler, 200, self._generate["submit"])
        if what == "jobs":
            return self._json(handler, 200, self._generate[self._jobs_fixture(machine_id, entry_id, kind)])
        if what == "upload":
            if not (handler.headers.get("Origin") or "").strip():
                return self._json(handler, 403, self._error("forbidden_origin", _ORIGIN_MISSING))
            return self._json(handler, 200, dict(self._generate["upload"], name=self._uploaded_name(handler)))
        if what == "media":
            if kind == "video":
                return self._send(handler, 200, "video/mp4", b"")
            return self._send(handler, 200, "image/png", self._png)
        return self._websocket(handler)

    def _jobs_fixture(self, machine_id: str, entry_id: str, kind: str) -> str:
        with self._lock:
            client_id = self._submitted.get((machine_id, entry_id))
            script = self._scripts.get(client_id) if client_id is not None else None
            if script is None:
                return f"jobs_{kind}"
            status = script["job_status"][script["sent"] - 1] if script["sent"] else "pending"
        return f"jobs_{kind}_{status}"

    @staticmethod
    def _json_body(handler: BaseHTTPRequestHandler) -> dict[str, Any]:
        length = int(handler.headers.get("Content-Length", "0") or "0")
        raw = handler.rfile.read(length) if length else b""
        doc = json.loads(raw.decode("utf-8")) if raw else {}
        return doc if isinstance(doc, dict) else {}

    @staticmethod
    def _uploaded_name(handler: BaseHTTPRequestHandler) -> str:
        length = int(handler.headers.get("Content-Length", "0") or "0")
        raw = handler.rfile.read(length) if length else b""
        match = re.search(rb'filename="([^"]+)"', raw)
        return match.group(1).decode("utf-8", errors="replace") if match else "upload.png"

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
        """Forget every submit (open streams stay)."""
        with self._lock:
            self._scripts.clear()
            self._submitted.clear()

    def close(self) -> None:
        with self._lock:
            for stream in self._streams.values():
                stream.put(None)

    # ---------------------------------------------------------------- responses

    @staticmethod
    def _error(code: str, message: str) -> dict[str, Any]:
        return {"error": {"code": code, "message": message, "details": None}}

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
