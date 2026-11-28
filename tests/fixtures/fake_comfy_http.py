"""A ComfyUI on a TCP port that answers from the in-memory fakes: a PC's node definitions and device
(tests/fixtures/local_pc.py) and an instance's queue and history (tests/fixtures/fake_instance.py), plus the
upload, view, and event-stream endpoints the page's own requests go to. Every request it gets is recorded.
"""

from __future__ import annotations

import http.server
import json
from typing import Any
from urllib.parse import parse_qs, urlsplit

from comfy_assets.custom_nodes.colab_routers.history import CLEAR_PATH, DELETE_PATH
from manager.comfy_api import DeletedRecord, JobNotFound, NodeMissing, PromptRejected, RouteMissing
from tests.fixtures.fake_instance import FakeInstance
from tests.fixtures.local_pc import LocalPc

Seen = list[tuple[str, str, dict[str, str], bytes]]  # method, path, headers, body


def _results(records: list[DeletedRecord]) -> dict[str, Any]:
    """The answer of the colab_routers delete routes (comfy_assets/custom_nodes/colab_routers/history.py)."""
    return {"results": [
        {"id": r.id, "record": r.record, "deleted": list(r.deleted), "missing": list(r.missing),
         "refused": [{"file": file, "reason": why} for file, why in r.refused]}
        for r in records
    ]}


def comfy_handler(pc: LocalPc, instance: FakeInstance, seen: Seen) -> type[http.server.BaseHTTPRequestHandler]:
    class _Comfy(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_a: Any) -> None:
            return

        def _send(self, status: int, body: bytes, ctype: str = "application/json") -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, doc: Any) -> None:
            self._send(status, json.dumps(doc).encode("utf-8"))

        def _record(self) -> bytes:
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            seen.append((self.command, self.path, dict(self.headers), body))
            return body

        def do_GET(self) -> None:
            self._record()
            path, query = urlsplit(self.path).path, urlsplit(self.path).query
            if path == "/queue":
                state = instance.queue(None)
                row = lambda n, item: [n, item.id, item.prompt, item.extra_data, []]  # noqa: E731
                self._json(200, {
                    "queue_running": [row(i, q) for i, q in enumerate(state.running)],
                    "queue_pending": [row(i, q) for i, q in enumerate(state.pending)],
                })
            elif path == "/system_stats":
                self._json(200, {"devices": [{"name": pc.device.name, "type": "cuda", "vram_total": pc.device.vram_total, "vram_free": pc.device.vram_free}]})
            elif path.startswith("/object_info/"):
                class_type = path.removeprefix("/object_info/")
                try:
                    self._json(200, {class_type: pc.object_info(None, class_type, timeout=1)})
                except NodeMissing:
                    self._json(200, {})
            elif path == "/api/jobs":
                self._json(200, {"jobs": instance.list_jobs(None, limit=int(parse_qs(query)["limit"][0]))})
            elif path.startswith("/api/jobs/"):
                try:
                    self._json(200, instance.get_job(None, path.removeprefix("/api/jobs/")))
                except JobNotFound:
                    self._json(404, {"error": "Job not found"})
            elif path == "/view":
                self._send(200, b"PNGDATA", "image/png")
            elif path == "/ws":
                self.send_response(101)
                self.send_header("Upgrade", "websocket")
                self.send_header("Connection", "Upgrade")
                self.end_headers()
                self.wfile.flush()
                self.close_connection = True
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self) -> None:
            raw = self._record()
            body = json.loads(raw.decode("utf-8")) if raw.startswith(b"{") else None
            if self.path == "/prompt":
                try:
                    result = instance.submit_prompt(None, body["prompt"], body.get("client_id", ""), extra_data=body.get("extra_data"))
                except PromptRejected as exc:
                    self._json(400, {"error": {"message": "Prompt outputs failed validation", "details": ""}, "node_errors": {}, "reasons": exc.reasons})
                else:
                    self._json(200, {"prompt_id": result.prompt_id, "number": result.number, "node_errors": {}})
            elif self.path.startswith("/api/jobs/") and self.path.endswith("/cancel"):
                self._json(200, {"cancelled": instance.cancel_job(None, self.path.split("/")[3])})
            elif self.path == "/history":
                if body.get("clear"):
                    instance.clear_history(None)
                if "delete" in body:
                    instance.delete_history(None, body["delete"])
                self._send(200, b"")
            elif self.path in (DELETE_PATH, CLEAR_PATH):
                try:
                    done = instance.delete_with_outputs(None, body["ids"]) if self.path == DELETE_PATH else instance.clear_with_outputs(None)
                except RouteMissing:
                    self._json(405, {"error": "Method Not Allowed"})  # what ComfyUI's static root answers a POST
                else:
                    self._json(200, _results(done))
            elif self.path == "/free":
                self._send(200, b"")
            elif self.path == "/upload/image":
                self._json(200, {"name": "x.png", "subfolder": "", "type": "input"})
            else:
                self._json(404, {"error": "not found"})

    return _Comfy
