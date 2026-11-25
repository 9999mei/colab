"""Unit tests for clients/comfy_gateway.py, the transport both model clients share (each behavior once)."""

from __future__ import annotations

import http.server
import os
import re
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from clients import comfy_gateway
from clients.comfy_gateway import ComfyGatewayClient, GatewayError, resolve_api_key
from comfy_assets.custom_nodes.colab_routers.media import join_specs, split_specs
from comfy_assets.custom_nodes.colab_routers.nodes_qwen_image import QwenImageRouter
from comfy_assets.workflows.workflow_format import mark_entry
from tests.fixtures.fake_comfy_gateway import FakeComfyGateway, GatewayScript


class _Client(ComfyGatewayClient):
    workflow_file = "test_wf.json"
    default_base_url = "http://127.0.0.1:9/unused"
    upload_subfolder = "tests"


def _workflow() -> dict:
    defaults = {n: spec[1]["default"] for n, spec in QwenImageRouter.INPUT_TYPES()["required"].items()}
    return {
        "save": {"class_type": "SaveImage", "inputs": {"images": ["entry", 9], "filename_prefix": ["entry", 8]}},
        "entry": mark_entry({"class_type": "QwenImageRouter", "inputs": defaults}),
    }


def _script() -> GatewayScript:
    return GatewayScript(workflows={"test_wf.json": _workflow()}, node_classes={"QwenImageRouter": QwenImageRouter})


class TestComfyGatewayClient(unittest.TestCase):
    def test_api_key_resolution_priority_and_missing_key_raises(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            key_path = Path(td) / "gateway.key"
            key_path.write_text("file-key-123\n", encoding="utf-8")
            with patch.dict(os.environ, {"COLAB_GATEWAY_KEY": "env-key-456"}, clear=False):
                self.assertEqual(resolve_api_key("arg-key-789", key_file=key_path), "arg-key-789")
                self.assertEqual(resolve_api_key(None, key_file=key_path), "env-key-456")
            with patch.dict(os.environ, {"COLAB_GATEWAY_KEY": ""}, clear=False):
                self.assertEqual(resolve_api_key(None, key_file=key_path), "file-key-123")
                with self.assertRaisesRegex(GatewayError, "API Key"):
                    resolve_api_key(None, key_file=Path(td) / "missing.key")

    def test_submit_sends_only_given_params_on_the_marked_entry_node(self) -> None:
        script = _script()
        with tempfile.TemporaryDirectory() as td, FakeComfyGateway(script) as gw:
            local = Path(td) / "ref one.png"
            local.write_bytes(b"png")
            client = _Client(gw.url, api_key="secret-gw-key")
            pid = client.submit("a lighthouse", images=[str(local), "already/uploaded.png"], steps=12)
            self.assertEqual(pid, "pid-1")
            sent = script.prompts[0]["prompt"]
            expected = _workflow()
            expected["entry"]["inputs"].update(
                prompt="a lighthouse", images=join_specs([f"tests/{script.uploads[0]['name']}", "already/uploaded.png"]), steps=12
            )
            self.assertEqual(sent, expected)
            client.submit("x", images=["[draft].png"])
            self.assertEqual(split_specs(script.prompts[1]["prompt"]["entry"]["inputs"]["images"]), ["[draft].png"])
            self.assertTrue(script.uploads[0]["name"].endswith("_ref_one.png"))
            self.assertEqual(script.uploads[0]["subfolder"], "tests")
            self.assertEqual(set(script.auth), {"Bearer secret-gw-key"})
            # A non-media input is never treated as a file, even when a file of that name exists.
            client.submit(str(local))
            self.assertEqual(script.prompts[2]["prompt"]["entry"]["inputs"]["prompt"], str(local))
            self.assertEqual(len(script.uploads), 1)
            with self.assertRaisesRegex(TypeError, "bogus_option"):
                client.submit("x", bogus_option=1)

    def test_instance_deployed_before_the_upgrade_fails_with_expected_and_found(self) -> None:
        old_definition = GatewayScript(
            workflows={"test_wf.json": _workflow()},
            node_classes={"QwenImageRouter": type("OldRouter", (), {"INPUT_TYPES": staticmethod(
                lambda: {"required": {"prompt": ["STRING", {}], "images": ["STRING", {"multiline": True}]}}
            )})},
        )
        with tempfile.TemporaryDirectory() as td, FakeComfyGateway(old_definition) as gw:
            local = Path(td) / "face.png"
            local.write_bytes(b"png")
            with self.assertRaisesRegex(GatewayError, "期望至少一个输入带 colab_media，实际输入为 prompt, images"):
                _Client(gw.url, api_key="k").submit("x", images=[str(local)])
            self.assertEqual(old_definition.prompts, [])  # nothing was sent with a local path in it
        unmarked = _script()
        del unmarked.workflows["test_wf.json"]["entry"]["_meta"]
        with FakeComfyGateway(unmarked) as gw:
            with self.assertRaisesRegex(GatewayError, "期望一个节点带 _meta.colab_entry=true"):
                _Client(gw.url, api_key="k").submit("x")

    def test_unified_401_503_and_wait_execution_error_handling(self) -> None:
        script = _script()
        script.statuses = {"/system_stats": 503, "/prompt": 401}
        script.history["pid-err"] = {
            "status": {
                "status_str": "error",
                "messages": [["execution_error", {"node_id": "entry", "node_type": "QwenImageRouter", "exception_message": "at most 10 images"}]],
            }
        }
        with FakeComfyGateway(script) as gw:
            client = _Client(gw.url, api_key="k")
            with self.assertRaisesRegex(GatewayError, r"^503 service unavailable:.*status-503"):
                client.system_stats()
            with self.assertRaisesRegex(GatewayError, r"^401 unauthorized:"):
                client.submit("a cat")
            script.statuses["/prompt"] = 503
            with self.assertRaisesRegex(GatewayError, r"^503 service unavailable:.*status-503"):
                client.submit("a cat")
            script.statuses["/prompt"] = 400
            with self.assertRaisesRegex(GatewayError, r"^workflow rejected: status-400"):
                client.submit("a cat")
            with self.assertRaisesRegex(GatewayError, "at most 10 images"):
                client.wait("pid-err", poll=0.01, verbose=False)

    def test_download_resumes_range_after_drops_and_cleans_part_on_failure(self) -> None:
        payload = os.urandom(2 * 1024 * 1024 + 123)

        def make_server(drops: int):
            state = {"drops": drops, "ranges": []}

            class Handler(http.server.BaseHTTPRequestHandler):
                def log_message(self, *a):
                    pass

                def do_GET(self):
                    m = re.match(r"bytes=(\d+)-", self.headers.get("Range", ""))
                    start = int(m.group(1)) if m else 0
                    state["ranges"].append(start)
                    body = payload[start:]
                    self.send_response(206 if m else 200)
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Accept-Ranges", "bytes")
                    self.end_headers()
                    if state["drops"] > 0:
                        state["drops"] -= 1
                        self.wfile.write(body[: len(body) // 2])
                        self.wfile.flush()
                        self.connection.shutdown(2)
                        return
                    self.wfile.write(body)

            srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            return srv, state

        with tempfile.TemporaryDirectory() as td, patch.object(comfy_gateway.time, "sleep", lambda _s: None):
            srv1, st1 = make_server(drops=2)
            try:
                c1 = _Client(f"http://127.0.0.1:{srv1.server_address[1]}", api_key="k")
                out_path = Path(c1.download({"filename": "v.mp4", "subfolder": "H3"}, td))
                self.assertEqual(out_path.read_bytes(), payload)
                self.assertEqual(st1["ranges"][0], 0)
                self.assertTrue(all(off > 0 for off in st1["ranges"][1:]))
                self.assertFalse(Path(str(out_path) + ".part").exists())
            finally:
                srv1.shutdown()
                srv1.server_close()

            srv2, _ = make_server(drops=99)
            try:
                c2 = _Client(f"http://127.0.0.1:{srv2.server_address[1]}", api_key="k")
                out_dir2 = Path(td) / "fail"
                with self.assertRaisesRegex(GatewayError, "failed after 2 retries"):
                    c2.download({"filename": "v.mp4"}, out_dir2, retries=2)
                self.assertFalse((out_dir2 / "v.mp4").exists())
            finally:
                srv2.shutdown()
                srv2.server_close()


if __name__ == "__main__":
    unittest.main()
