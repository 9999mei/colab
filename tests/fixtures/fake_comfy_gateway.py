"""A loopback stand-in for one model behind the API gateway, for client tests.

Serves the deployed workflow (`/api/userdata/workflows%2F<file>`), entry node definitions
(`/object_info/<class>`, classic INPUT_TYPES as ComfyUI returns them), `/upload/image`, `/prompt`,
`/history/<id>`, and `/system_stats`; records the Authorization header, uploads, and prompts.
"""

from __future__ import annotations

import http.server
import json
import threading
import urllib.parse
from dataclasses import dataclass, field
from typing import Any


@dataclass
class GatewayScript:
    workflows: dict[str, dict[str, Any]] = field(default_factory=dict)
    node_classes: dict[str, Any] = field(default_factory=dict)
    history: dict[str, Any] = field(default_factory=dict)
    statuses: dict[str, int] = field(default_factory=dict)  # path -> forced status with an error body
    auth: list[str | None] = field(default_factory=list)
    uploads: list[dict[str, str]] = field(default_factory=list)
    prompts: list[dict[str, Any]] = field(default_factory=list)


class FakeComfyGateway:
    def __init__(self, script: GatewayScript) -> None:
        self.script = script
        handler = self._handler()
        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self._thread = threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)

    def __enter__(self) -> FakeComfyGateway:
        self._thread.start()
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()

    def _handler(self) -> type[http.server.BaseHTTPRequestHandler]:
        script = self.script

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_a: Any) -> None:
                return

            def _json(self, status: int, doc: Any) -> None:
                body = json.dumps(doc).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _forced(self) -> bool:
                status = script.statuses.get(self.path)
                if status is None:
                    return False
                self._json(status, {"error": {"code": "forced", "message": f"status-{status}"}})
                return True

            def do_GET(self) -> None:
                script.auth.append(self.headers.get("Authorization"))
                if self._forced():
                    return
                path = urllib.parse.unquote(self.path)
                if path.startswith("/api/userdata/workflows/"):
                    name = path.removeprefix("/api/userdata/workflows/")
                    if name in script.workflows:
                        return self._json(200, script.workflows[name])
                if path.startswith("/object_info/"):
                    cls = script.node_classes.get(path.removeprefix("/object_info/"))
                    if cls is not None:
                        return self._json(200, {path.removeprefix("/object_info/"): {"input": cls.INPUT_TYPES()}})
                if path.startswith("/history/"):
                    pid = path.removeprefix("/history/")
                    return self._json(200, {pid: script.history[pid]} if pid in script.history else {})
                if path == "/system_stats":
                    return self._json(200, {"system": {}})
                self._json(404, {"error": {"code": "not_found", "message": path}})

            def do_POST(self) -> None:
                script.auth.append(self.headers.get("Authorization"))
                body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                if self._forced():
                    return
                if self.path == "/prompt":
                    script.prompts.append(json.loads(body.decode("utf-8")))
                    return self._json(200, {"prompt_id": f"pid-{len(script.prompts)}", "number": len(script.prompts)})
                if self.path == "/upload/image":
                    text = body.decode("latin-1")
                    name = text.split('filename="', 1)[1].split('"', 1)[0]
                    subfolder = text.split('name="subfolder"\r\n\r\n', 1)[1].split("\r\n", 1)[0]
                    script.uploads.append({"name": name, "subfolder": subfolder})
                    return self._json(200, {"name": name, "subfolder": subfolder, "type": "input"})
                self._json(404, {"error": {"code": "not_found", "message": self.path}})

        return Handler
