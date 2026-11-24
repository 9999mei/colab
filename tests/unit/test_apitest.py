"""Unit tests for lightweight 64x48 image gateway self-test (manager/apitest.py)."""

from __future__ import annotations

import http.server
import json
import socketserver
import struct
import threading
import unittest
from typing import Any

from manager.apitest import ApiTestError, test_image_via_gateway
from manager.contract import ImageTestResult


def _minimal_png(width: int, height: int) -> bytes:
    ihdr_data = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + struct.pack(">I", len(ihdr_data)) + b"IHDR" + ihdr_data + b"\x00\x00\x00\x00"


class _ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


class TestApiTestImage(unittest.TestCase):
    def _run_mock_gateway(self, handler_cls: type[http.server.BaseHTTPRequestHandler]):
        httpd = _ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        port = httpd.server_address[1]
        t = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        t.start()
        return httpd, port

    def test_image_smoke_happy_path_verifies_auth_and_png_ihdr(self) -> None:
        seen_auth: list[str | None] = []
        seen_graph: dict[str, Any] = {}
        polls = [0]
        png_bytes = _minimal_png(64, 48)

        class _MockGateway(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_a: Any) -> None:
                return

            def do_POST(self) -> None:
                seen_auth.append(self.headers.get("Authorization"))
                n = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(n).decode("utf-8"))
                seen_graph["prompt"] = body["prompt"]
                resp = json.dumps({"prompt_id": "job-42"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

            def do_GET(self) -> None:
                seen_auth.append(self.headers.get("Authorization"))
                if self.path == "/image/qwen-image-2.1/api/jobs/job-42":
                    polls[0] += 1
                    if polls[0] == 1:
                        doc = {"id": "job-42", "status": "in_progress"}
                    else:
                        doc = {
                            "id": "job-42",
                            "status": "completed",
                            "preview_output": {
                                "filename": "consolesmoke_deadbeef_00001_.png",
                                "subfolder": "",
                                "type": "output",
                            },
                        }
                    raw = json.dumps(doc).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                elif self.path.startswith("/image/qwen-image-2.1/view?"):
                    self.send_response(200)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Content-Length", str(len(png_bytes)))
                    self.end_headers()
                    self.wfile.write(png_bytes)
                else:
                    self.send_response(404)
                    self.end_headers()

        httpd, port = self._run_mock_gateway(_MockGateway)
        try:
            res = test_image_via_gateway(
                gateway_port=port,
                api_key="sk-test-key",
                served_name="qwen-image-2.1",
                prefix="consolesmoke_deadbeef",
                sleep_fn=lambda _s: None,
            )
            self.assertIsInstance(res, ImageTestResult)
            self.assertEqual(res.kind, "image")
            self.assertEqual((res.width, res.height), (64, 48))
            self.assertGreaterEqual(res.elapsed_s, 0.0)
            self.assertEqual(seen_auth, ["Bearer sk-test-key"] * 4)
            self.assertEqual(seen_graph["prompt"]["3"]["inputs"]["filename_prefix"], "consolesmoke_deadbeef")
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_image_smoke_failed_job_and_invalid_png_raise_api_test_error(self) -> None:
        mode = ["failed"]

        class _ErrGateway(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_a: Any) -> None:
                return

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length", "0"))
                self.rfile.read(n)
                raw = json.dumps({"prompt_id": "job-err"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                if "/api/jobs/" in self.path:
                    if mode[0] == "failed":
                        doc = {
                            "id": "job-err",
                            "status": "failed",
                            "execution_error": {"exception_message": "OOM"},
                        }
                    else:
                        doc = {
                            "id": "job-err",
                            "status": "completed",
                            "preview_output": {"filename": "bad.png", "subfolder": "", "type": "output"},
                        }
                    raw = json.dumps(doc).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                else:
                    bad = b"not-a-png-file-padded-beyond-24-bytes!!"
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(bad)))
                    self.end_headers()
                    self.wfile.write(bad)

        httpd, port = self._run_mock_gateway(_ErrGateway)
        try:
            with self.assertRaises(ApiTestError) as ctx1:
                test_image_via_gateway(
                    gateway_port=port, api_key="k", served_name="img", sleep_fn=lambda _s: None
                )
            self.assertIn("OOM", str(ctx1.exception))

            mode[0] = "bad_png"
            with self.assertRaises(ApiTestError) as ctx2:
                test_image_via_gateway(
                    gateway_port=port, api_key="k", served_name="img", sleep_fn=lambda _s: None
                )
            self.assertIn("PNG", str(ctx2.exception))
        finally:
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    unittest.main()
