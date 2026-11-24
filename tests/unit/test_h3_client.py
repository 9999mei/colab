"""Isolated unit tests for clients/h3_client.py (Bearer auth, errors, CLI flags, Range resume)."""

from __future__ import annotations

import http.server
import json
import os
import re
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from clients import h3_client
from clients.h3_client import H3Client, H3Error, build_arg_parser, resolve_api_key
from comfy_assets.workflows import build_h3_workflow


class TestH3Client(unittest.TestCase):
    def test_api_key_resolution_priority_and_missing_key_raises(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            key_path = Path(td) / "gateway.key"
            key_path.write_text("file-key-123\n", encoding="utf-8")

            with patch.dict(os.environ, {"COLAB_GATEWAY_KEY": "env-key-456"}, clear=False):
                self.assertEqual(resolve_api_key("arg-key-789", key_file=key_path), "arg-key-789")
                self.assertEqual(resolve_api_key(None, key_file=key_path), "env-key-456")

            with patch.dict(os.environ, {"COLAB_GATEWAY_KEY": ""}, clear=False):
                self.assertEqual(resolve_api_key(None, key_file=key_path), "file-key-123")
                with self.assertRaisesRegex(H3Error, "API Key"):
                    resolve_api_key(None, key_file=Path(td) / "missing.key")

    def test_submit_auth_options_and_cli_flags(self) -> None:
        captured: dict = {}
        wf_bytes = json.dumps(build_h3_workflow.build()).encode("utf-8")

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                captured.setdefault("auth_headers", []).append(self.headers.get("Authorization"))
                if self.path == "/api/userdata/workflows%2Fh3_auto_api.json":
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(wf_bytes)))
                    self.end_headers()
                    self.wfile.write(wf_bytes)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self):
                captured.setdefault("auth_headers", []).append(self.headers.get("Authorization"))
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length)
                if self.path == "/prompt":
                    captured["prompt_payload"] = json.loads(body.decode("utf-8"))
                    resp = json.dumps({"prompt_id": "pid-42"}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(resp)))
                    self.end_headers()
                    self.wfile.write(resp)
                    return
                self.send_response(404)
                self.end_headers()

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            url = f"http://127.0.0.1:{srv.server_address[1]}"
            client = H3Client(url, api_key="secret-gw-key")
            pid = client.submit(
                "a dragon",
                turbo=False,
                sparse_attn=False,
                fast_decode=False,
                seed=123,
                ref_image_size="max",
                control_strength=0.6,
            )
            self.assertEqual(pid, "pid-42")
            self.assertEqual(captured["auth_headers"], ["Bearer secret-gw-key", "Bearer secret-gw-key"])
            submitted = captured["prompt_payload"]["prompt"]
            self.assertEqual(submitted["router"]["inputs"]["turbo"], False)
            self.assertEqual(submitted["router"]["inputs"]["sparse_attn"], False)
            self.assertEqual(submitted["router"]["inputs"]["fast_decode"], False)
            self.assertEqual(submitted["r2v"]["inputs"]["ref_image_size"], "max")
            self.assertEqual(submitted["cn_apply"]["inputs"]["strength"], 0.6)

            with self.assertRaises(TypeError):
                client.submit("x", bogus_option=1)
        finally:
            srv.shutdown()
            srv.server_close()

        # CLI parser has new toggle flags and no legacy Basic Auth flags
        parser = build_arg_parser()
        parsed = parser.parse_args(
            ["--prompt", "hi", "--no-turbo", "--no-sparse-attn", "--no-fast-decode", "--api-key", "k"]
        )
        self.assertTrue(parsed.no_turbo and parsed.no_sparse_attn and parsed.no_fast_decode)
        option_strings = {s for a in parser._actions for s in a.option_strings}
        self.assertNotIn("--password", option_strings)
        self.assertNotIn("--user", option_strings)

    def test_unified_401_503_and_wait_execution_error_handling(self) -> None:
        wf_bytes = json.dumps(build_h3_workflow.build()).encode("utf-8")
        mode = {"prompt_status": 401}

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                if self.path == "/api/userdata/workflows%2Fh3_auto_api.json":
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(wf_bytes)))
                    self.end_headers()
                    self.wfile.write(wf_bytes)
                    return
                if self.path == "/system_stats":
                    body = json.dumps({"error": {"code": "not_deployed", "message": "未部署"}}).encode("utf-8")
                    self.send_response(503)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if self.path == "/history/pid-err":
                    hist = {
                        "pid-err": {
                            "status": {
                                "status_str": "error",
                                "messages": [
                                    [
                                        "execution_error",
                                        {
                                            "node_id": "router",
                                            "node_type": "H3AutoRouter",
                                            "exception_message": "flf2v needs 2 images",
                                        },
                                    ]
                                ],
                            }
                        }
                    }
                    raw = json.dumps(hist).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                st = mode["prompt_status"]
                body = json.dumps({"error": {"code": "err", "message": f"status-{st}"}}).encode("utf-8")
                self.send_response(st)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            client = H3Client(f"http://127.0.0.1:{srv.server_address[1]}", api_key="k")
            with self.assertRaisesRegex(H3Error, r"^503 service unavailable:.*未部署"):
                client.system_stats()
            with self.assertRaisesRegex(H3Error, r"^401 unauthorized:"):
                client.submit("a cat")
            mode["prompt_status"] = 503
            with self.assertRaisesRegex(H3Error, r"^503 service unavailable:.*status-503"):
                client.submit("a cat")
            with self.assertRaisesRegex(H3Error, "flf2v needs 2 images"):
                client.wait("pid-err", poll=0.01, verbose=False)
        finally:
            srv.shutdown()
            srv.server_close()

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

        with tempfile.TemporaryDirectory() as td, patch.object(h3_client.time, "sleep", lambda _s: None):
            srv1, st1 = make_server(drops=2)
            try:
                c1 = H3Client(f"http://127.0.0.1:{srv1.server_address[1]}", api_key="k")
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
                c2 = H3Client(f"http://127.0.0.1:{srv2.server_address[1]}", api_key="k")
                out_dir2 = Path(td) / "fail"
                with self.assertRaisesRegex(H3Error, "failed after 2 retries"):
                    c2.download({"filename": "v.mp4"}, out_dir2, retries=2)
                self.assertFalse((out_dir2 / "v.mp4").exists())
            finally:
                srv2.shutdown()
                srv2.server_close()


if __name__ == "__main__":
    unittest.main()
