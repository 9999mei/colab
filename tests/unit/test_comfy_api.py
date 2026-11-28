"""Unit tests for manager/comfy_api.py against a fake ComfyUI, over a Unix socket and over TCP."""

from __future__ import annotations

import http.server
import json
import socket
import tempfile
import unittest
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from manager.comfy_api import (
    device_name,
    ComfyApiError,
    DeletedRecord,
    DeviceInfo,
    InstanceTimeout,
    JobNotFound,
    NodeMissing,
    PromptRejected,
    QueueItem,
    RouteMissing,
    SubmitResult,
    cancel_job,
    clear_history,
    clear_with_outputs,
    combo_options,
    delete_history,
    delete_with_outputs,
    get_job,
    list_jobs,
    object_info,
    queue,
    queue_counts,
    submit_prompt,
    system_stats,
)
from manager.proxy import TcpUpstream, Upstream
from tests.fixtures.fakes import start_silent_unix_server, start_tcp_http_server, start_unix_http_server

ROUTER_INFO = {"input": {"required": {"prompt": ["STRING", {"multiline": True, "display_name": "提示词"}]}}, "name": "QwenImageRouter"}
LOADER_INFO = {"input": {"required": {"unet_name": [["a.safetensors", "b.safetensors"], {}], "weight_dtype": [["default", "fp8"]]}}}
SCHEMA_COMBO_INFO = {"input": {"required": {"clip_name": ["COMBO", {"options": ["c.safetensors"]}], "type": ["STRING", {}]}, "optional": {"lora": ["COMBO", {"options": []}]}}}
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
FINISHED = {
    "id": "done-1", "status": "completed", "outputs": {"save": {"images": []}},
    "workflow": {"prompt": {"router": {"class_type": "QwenImageRouter", "inputs": {"prompt": "猫"}}}, "extra_data": {"colab_page": True}},
}
QUEUE = {
    "queue_running": [[0, "run-1", {"router": {"class_type": "QwenImageRouter", "inputs": {}}}, {"colab_page": True}, ["save"]]],
    "queue_pending": [[1, "wait-1", {}, {}, []], [2, "wait-2", {}, {}, []]],
}
DELETED = {"results": [
    {"id": "a", "record": True, "deleted": ["QwenImage/a.png"], "missing": ["b.png"], "refused": [{"file": "../x.png", "reason": "path escapes the output directory"}]},
    {"id": "run-1", "record": False, "deleted": [], "missing": [], "refused": []},
]}
STATS = {"system": {"os": "linux"}, "devices": [{"name": "cuda:0 NVIDIA GeForce RTX 3090 : cudaMallocAsync", "type": "cuda", "vram_total": 25769803776, "vram_free": 1}, {"name": "second"}]}


class _FakeComfy(http.server.BaseHTTPRequestHandler):
    seen: list[tuple[str, str, Any]] = []
    submit_status = 200
    cancel_answer: Any = {"cancelled": True}
    stats_doc: Any = STATS
    delete_answer: tuple[int, Any] = (200, DELETED)  # the colab_routers delete routes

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
        elif url.path == "/object_info/UNETLoader":
            self._json(200, {"UNETLoader": LOADER_INFO})
        elif url.path.startswith("/object_info/"):
            self._json(200, {})
        elif url.path == "/api/jobs":
            q = parse_qs(url.query)
            self._json(200, {"jobs": [{"id": "b", "status": "pending"}, "junk", {"id": "a", "status": "completed"}][: int(q["limit"][0])], "pagination": {}})
        elif url.path == "/api/jobs/done-1":
            self._json(200, FINISHED)
        elif url.path.startswith("/api/jobs/"):
            self._json(404, {"error": "Job not found"})
        elif url.path == "/queue":
            self._json(200, QUEUE)
        elif url.path == "/system_stats":
            self._json(200, type(self).stats_doc)
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self) -> None:
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        body = json.loads(raw.decode("utf-8")) if raw else None
        type(self).seen.append(("POST", self.path, body))
        if self.path == "/prompt":
            if type(self).submit_status == 400:
                self._json(400, REJECTION)
            else:
                self._json(200, {"prompt_id": "p-1", "number": 7, "node_errors": {}})
        elif self.path.endswith("/cancel"):
            self._json(200, type(self).cancel_answer)
        elif self.path == "/history":
            self.send_response(200)  # an empty 200, as ComfyUI answers
            self.send_header("Content-Length", "0")
            self.end_headers()
        elif self.path in ("/colab/history/delete", "/colab/history/clear"):
            self._json(*type(self).delete_answer)
        else:
            self._json(404, {"error": "not found"})


class _ApiCases:
    """What every transport must do; the subclasses say where the fake ComfyUI is (`self.up`) and which address nothing answers."""

    up: Upstream
    gone: Upstream

    def setUp(self) -> None:  # noqa: N802
        _FakeComfy.seen = []
        _FakeComfy.submit_status = 200
        _FakeComfy.cancel_answer = {"cancelled": True}
        _FakeComfy.stats_doc = STATS
        _FakeComfy.delete_answer = (200, DELETED)

    def test_object_info_returns_the_instance_definition(self) -> None:
        self.assertEqual(object_info(self.up, "QwenImageRouter"), ROUTER_INFO)
        with self.assertRaises(NodeMissing) as ctx:  # a missing class is an answer, not a broken instance
            object_info(self.up, "Missing Node")
        self.assertIn("实例上没有节点 Missing Node", ctx.exception.message)
        self.assertIsInstance(ctx.exception, ComfyApiError)
        self.assertEqual(_FakeComfy.seen[-1][1], "/object_info/Missing%20Node")
        with self.assertRaises(ComfyApiError) as ctx:
            object_info(self.up, "Broken")
        self.assertNotIsInstance(ctx.exception, NodeMissing)
        self.assertIn("HTTP 500", ctx.exception.message)

    def test_combo_inputs_are_read_in_both_forms(self) -> None:
        self.assertEqual(combo_options(LOADER_INFO, "unet_name"), ["a.safetensors", "b.safetensors"])  # [[...], {...}]
        self.assertEqual(combo_options(SCHEMA_COMBO_INFO, "clip_name"), ["c.safetensors"])  # ["COMBO", {"options": [...]}]
        self.assertEqual(combo_options(SCHEMA_COMBO_INFO, "lora"), [])  # an optional combo with nothing listed
        self.assertIsNone(combo_options(SCHEMA_COMBO_INFO, "type"))  # not a combo
        self.assertIsNone(combo_options(LOADER_INFO, "nope"))
        self.assertIsNone(combo_options({}, "unet_name"))
        self.assertEqual(combo_options(object_info(self.up, "UNETLoader"), "unet_name"), ["a.safetensors", "b.safetensors"])

    def test_submit_sends_graph_with_stream_id_and_lists_every_rejection_reason(self) -> None:
        graph = {"router": {"class_type": "QwenImageRouter", "inputs": {"prompt": "猫"}}}
        self.assertEqual(submit_prompt(self.up, graph, "tab-1"), SubmitResult(prompt_id="p-1", number=7))
        self.assertEqual(_FakeComfy.seen[-1], ("POST", "/prompt", {"prompt": graph, "client_id": "tab-1"}))
        # extra_data is sent only when given: ComfyUI keeps it with the job
        submit_prompt(self.up, graph, "tab-1", extra_data={"colab_page": True, "colab_source": "src-1"})
        self.assertEqual(
            _FakeComfy.seen[-1], ("POST", "/prompt", {"prompt": graph, "client_id": "tab-1", "extra_data": {"colab_page": True, "colab_source": "src-1"}})
        )

        _FakeComfy.submit_status = 400
        with self.assertRaises(PromptRejected) as ctx:
            submit_prompt(self.up, graph, "tab-1")
        self.assertEqual(
            ctx.exception.reasons,
            ["Prompt outputs failed validation", "节点 router（QwenImageRouter）：Value bigger than max：steps: 999 > 100"],
        )

    def test_jobs_list_newest_first_and_a_record_by_id(self) -> None:
        self.assertEqual(list_jobs(self.up, limit=3), [{"id": "b", "status": "pending"}, {"id": "a", "status": "completed"}])
        query = parse_qs(urlsplit(_FakeComfy.seen[-1][1]).query)
        self.assertEqual(query, {"sort_by": ["created_at"], "sort_order": ["desc"], "limit": ["3"]})
        self.assertEqual(get_job(self.up, "done-1"), FINISHED)  # a finished job carries its graph and extra_data
        with self.assertRaises(JobNotFound) as ctx:
            get_job(self.up, "gone/../x")
        self.assertIn("实例上没有任务", ctx.exception.message)
        self.assertEqual(_FakeComfy.seen[-1][1], "/api/jobs/gone%2F..%2Fx")  # an id cannot change the path

    def test_cancel_tells_whether_anything_was_cancelled(self) -> None:
        self.assertIs(cancel_job(self.up, "run-1"), True)
        self.assertEqual(_FakeComfy.seen[-1], ("POST", "/api/jobs/run-1/cancel", None))
        _FakeComfy.cancel_answer = {"cancelled": False}  # already ended, or unknown: a no-op, not an error
        self.assertIs(cancel_job(self.up, "done-1"), False)
        _FakeComfy.cancel_answer = {"cancelled": "yes"}
        with self.assertRaisesRegex(ComfyApiError, "未返回 cancelled"):
            cancel_job(self.up, "run-1")

    def test_history_is_deleted_by_id_or_cleared_and_the_empty_answer_is_fine(self) -> None:
        delete_history(self.up, ["a", "b"])
        self.assertEqual(_FakeComfy.seen[-1], ("POST", "/history", {"delete": ["a", "b"]}))
        clear_history(self.up)
        self.assertEqual(_FakeComfy.seen[-1], ("POST", "/history", {"clear": True}))

    def test_records_are_deleted_with_their_files_where_the_instance_has_the_route(self) -> None:
        records = [
            DeletedRecord("a", True, ("QwenImage/a.png",), ("b.png",), (("../x.png", "path escapes the output directory"),)),
            DeletedRecord("run-1", False, (), (), ()),
        ]
        self.assertEqual(delete_with_outputs(self.up, ["a", "run-1"]), records)
        self.assertEqual(_FakeComfy.seen[-1], ("POST", "/colab/history/delete", {"ids": ["a", "run-1"]}))
        self.assertEqual(clear_with_outputs(self.up), records)
        self.assertEqual(_FakeComfy.seen[-1], ("POST", "/colab/history/clear", {}))
        for status in (404, 405):  # an instance whose colab_routers predates the routes
            _FakeComfy.delete_answer = (status, {"error": "no route"})
            with self.subTest(status=status), self.assertRaises(RouteMissing):
                delete_with_outputs(self.up, ["a"])
        for answer in ((500, {"error": "boom"}), (200, {"results": [{"id": "a", "record": "yes"}]}), (200, {})):
            _FakeComfy.delete_answer = answer
            with self.subTest(answer=answer), self.assertRaises(ComfyApiError) as ctx:
                clear_with_outputs(self.up)
            self.assertNotIsInstance(ctx.exception, RouteMissing)

    def test_the_queue_has_the_prompts_and_the_counts(self) -> None:
        state = queue(self.up)
        self.assertEqual([i.id for i in state.running], ["run-1"])
        self.assertEqual([i.id for i in state.pending], ["wait-1", "wait-2"])
        self.assertEqual(state.running[0], QueueItem("run-1", QUEUE["queue_running"][0][2], {"colab_page": True}))
        self.assertEqual(queue_counts(self.up), (1, 2))

    def test_the_device_is_the_first_one_listed_by_its_gpus_own_name(self) -> None:
        self.assertEqual(system_stats(self.up), DeviceInfo("NVIDIA GeForce RTX 3090", 25769803776, 1))
        for raw, name in {
            "cuda:0 NVIDIA GeForce RTX 3090 : cudaMallocAsync": "NVIDIA GeForce RTX 3090",
            "cuda:1 NVIDIA A100-SXM4-80GB : native": "NVIDIA A100-SXM4-80GB",
            "cuda:0 Tesla T4 : ": "Tesla T4",  # no allocator reported
            "xpu:0 Intel(R) Arc(TM) A770 Graphics": "Intel(R) Arc(TM) A770 Graphics",
            "CUDA 0: NVIDIA L4": "NVIDIA L4",
            "cpu": "cpu",
            "NVIDIA GeForce RTX 4090": "NVIDIA GeForce RTX 4090",
        }.items():
            self.assertEqual(device_name(raw), name, raw)
        for devices in ([], [{"name": "cuda:0 NVIDIA GeForce RTX 3090 : cudaMallocAsync", "vram_total": 25769803776}]):  # none; no free memory
            _FakeComfy.stats_doc = {"devices": devices}
            with self.assertRaisesRegex(ComfyApiError, "没有可用的设备信息"):
                system_stats(self.up)

    def test_unreachable_instance_is_an_error(self) -> None:
        for call in (lambda: list_jobs(self.gone), lambda: queue_counts(self.gone), lambda: system_stats(self.gone)):
            with self.assertRaises(ComfyApiError) as ctx:
                call()
            self.assertIn("实例不可达", ctx.exception.message)


class TestComfyApiOverUnixSocket(_ApiCases, unittest.TestCase):
    def setUp(self) -> None:
        super().setUp()
        self._td = tempfile.TemporaryDirectory()
        self.up = Path(self._td.name) / "c.sock"
        self.gone = Path(self._td.name) / "gone.sock"
        self.srv = start_unix_http_server(self.up, _FakeComfy)

    def tearDown(self) -> None:
        self.srv.close()
        self._td.cleanup()

    def test_an_instance_that_does_not_answer_in_time_is_an_error_that_says_so(self) -> None:
        silent = start_silent_unix_server(Path(self._td.name) / "busy.sock")
        try:
            with self.assertRaises(InstanceTimeout) as ctx:
                submit_prompt(silent.server.sock_path, {}, "tab-1", timeout=0.2)
        finally:
            silent.close()
        self.assertIn("实例 0.2 秒内未应答（POST /prompt）", ctx.exception.message)
        self.assertIn("任务仍可能排队", ctx.exception.message)


class TestComfyApiOverTcp(_ApiCases, unittest.TestCase):
    def setUp(self) -> None:
        super().setUp()
        self.srv = start_tcp_http_server(_FakeComfy)
        self.up = self.srv.upstream
        with socket.socket() as probe:  # a port nothing listens on
            probe.bind(("127.0.0.1", 0))
            self.gone = TcpUpstream("127.0.0.1", probe.getsockname()[1])

    def tearDown(self) -> None:
        self.srv.close()


if __name__ == "__main__":
    unittest.main()
