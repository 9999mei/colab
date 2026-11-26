"""Unit tests for manager/comfy_api.py against a fake ComfyUI on a Unix socket."""

from __future__ import annotations

import http.server
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from manager.comfy_api import (
    ComfyApiError,
    InstanceTimeout,
    PromptRejected,
    SubmitResult,
    list_jobs,
    object_info,
    submit_prompt,
)
from tests.fixtures.fakes import start_silent_unix_server, start_unix_http_server

ROUTER_INFO = {"input": {"required": {"prompt": ["STRING", {"multiline": True, "display_name": "提示词"}]}}, "name": "QwenImageRouter"}
REJECTION = {
    "error": {"type": "prompt_outputs_failed_validation", "message": "Prompt outputs failed validation", "details": ""},
    "node_errors": {
        "router": {
            "errors": [{"type": "value_bigger_than_max", "message": "Value bigger than max", "details": "steps: 999 > 100"}],
            "dependent_outputs": ["save"],
            "class_type": "QwenImageRouter",
        }
    },
}


class _FakeComfy(http.server.BaseHTTPRequestHandler):
    seen: list[tuple[str, str, Any]] = []
    submit_status = 200

    def log_message(self, *_a: Any) -> None:
        return

    def _json(self, status: int, doc: Any) -> None:
        raw = json.dumps(doc).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        type(self).seen.append(("GET", self.path, None))
        url = urlsplit(self.path)
        if url.path == "/object_info/QwenImageRouter":
            self._json(200, {"QwenImageRouter": ROUTER_INFO})
        elif url.path == "/object_info/Broken":
            self.send_response(500)
            self.send_header("Content-Length", "4")
            self.end_headers()
            self.wfile.write(b"boom")
        elif url.path.startswith("/object_info/"):
            self._json(200, {})
        elif url.path == "/api/jobs":
            q = parse_qs(url.query)
            self._json(200, {"jobs": [{"id": "b", "status": "pending"}, "junk", {"id": "a", "status": "completed"}][: int(q["limit"][0])], "pagination": {}})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode("utf-8"))
        type(self).seen.append(("POST", self.path, body))
        if type(self).submit_status == 400:
            self._json(400, REJECTION)
        else:
            self._json(200, {"prompt_id": "p-1", "number": 7, "node_errors": {}})


class TestComfyApi(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        _FakeComfy.seen = []
        _FakeComfy.submit_status = 200
        self.sock = Path(self._td.name) / "c.sock"
        self.srv = start_unix_http_server(self.sock, _FakeComfy)

    def tearDown(self) -> None:
        self.srv.close()
        self._td.cleanup()

    def test_object_info_returns_the_instance_definition(self) -> None:
        self.assertEqual(object_info(self.sock, "QwenImageRouter"), ROUTER_INFO)
        with self.assertRaises(ComfyApiError) as ctx:
            object_info(self.sock, "Missing Node")
        self.assertIn("实例上没有节点 Missing Node", ctx.exception.message)
        self.assertEqual(_FakeComfy.seen[-1][1], "/object_info/Missing%20Node")
        with self.assertRaises(ComfyApiError) as ctx:
            object_info(self.sock, "Broken")
        self.assertIn("HTTP 500", ctx.exception.message)

    def test_submit_sends_graph_with_stream_id_and_lists_every_rejection_reason(self) -> None:
        graph = {"router": {"class_type": "QwenImageRouter", "inputs": {"prompt": "猫"}}}
        self.assertEqual(submit_prompt(self.sock, graph, "tab-1"), SubmitResult(prompt_id="p-1", number=7))
        self.assertEqual(_FakeComfy.seen[-1], ("POST", "/prompt", {"prompt": graph, "client_id": "tab-1"}))

        _FakeComfy.submit_status = 400
        with self.assertRaises(PromptRejected) as ctx:
            submit_prompt(self.sock, graph, "tab-1")
        self.assertEqual(
            ctx.exception.reasons,
            ["Prompt outputs failed validation", "节点 router（QwenImageRouter）：Value bigger than max：steps: 999 > 100"],
        )

    def test_jobs_list_newest_first(self) -> None:
        self.assertEqual(list_jobs(self.sock, limit=3), [{"id": "b", "status": "pending"}, {"id": "a", "status": "completed"}])
        query = parse_qs(urlsplit(_FakeComfy.seen[-1][1]).query)
        self.assertEqual(query, {"sort_by": ["created_at"], "sort_order": ["desc"], "limit": ["3"]})

    def test_an_instance_that_does_not_answer_in_time_is_an_error_that_says_so(self) -> None:
        silent = start_silent_unix_server(Path(self._td.name) / "busy.sock")
        try:
            with self.assertRaises(InstanceTimeout) as ctx:
                submit_prompt(silent.server.sock_path, {}, "tab-1", timeout=0.2)
        finally:
            silent.close()
        self.assertIn("实例 0.2 秒内未应答（POST /prompt）", ctx.exception.message)
        self.assertIn("任务仍可能排队", ctx.exception.message)

    def test_unreachable_instance_is_an_error(self) -> None:
        with self.assertRaises(ComfyApiError) as ctx:
            list_jobs(Path(self._td.name) / "gone.sock")
        self.assertIn("实例不可达", ctx.exception.message)


if __name__ == "__main__":
    unittest.main()
