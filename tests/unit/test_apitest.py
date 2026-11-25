"""Unit tests for lightweight 64x48 image gateway self-test (manager/apitest.py)."""

from __future__ import annotations

import http.server
import json
import socketserver
import struct
import threading
import unittest
from typing import Any

from manager.apitest import (
    ApiTestError,
    _parse_mp4_dimensions,
    test_image_via_gateway,
    test_video_via_gateway,
)
from manager.contract import ImageTestResult, VideoTestResult


def _minimal_png(width: int, height: int) -> bytes:
    ihdr_data = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + struct.pack(">I", len(ihdr_data)) + b"IHDR" + ihdr_data + b"\x00\x00\x00\x00"


def _mp4_box(btype: bytes, payload: bytes, *, large64: bool = False, size_zero: bool = False) -> bytes:
    if size_zero:
        return struct.pack(">I4s", 0, btype) + payload
    if large64:
        return struct.pack(">I4sQ", 1, btype, 16 + len(payload)) + payload
    return struct.pack(">I4s", 8 + len(payload), btype) + payload


def _tkhd_box(
    width: int,
    height: int,
    *,
    version: int = 0,
    matrix: tuple[int, int, int, int, int, int, int, int, int] = (
        0x00010000, 0, 0, 0, 0x00010000, 0, 0, 0, 0x40000000
    ),
) -> bytes:
    mat_bytes = struct.pack(">9i", *matrix)
    dims = struct.pack(">II", width << 16, height << 16)
    if version == 0:
        header = struct.pack(">B3sIIIII8sHHHH", 0, b"\x00\x00\x03", 0, 0, 1, 0, 100, b"\x00" * 8, 0, 0, 0, 0)
    else:
        header = struct.pack(">B3sQQIIQ8sHHHH", 1, b"\x00\x00\x03", 0, 0, 1, 0, 100, b"\x00" * 8, 0, 0, 0, 0)
    return _mp4_box(b"tkhd", header + mat_bytes + dims)


def _minimal_mp4(
    width: int,
    height: int,
    *,
    version: int = 0,
    large64_moov: bool = False,
    size_zero_moov: bool = False,
    audio_track_first: bool = False,
    rotate_90: bool = False,
) -> bytes:
    ftyp = _mp4_box(b"ftyp", b"isom" + struct.pack(">I", 512) + b"isomiso2avc1mp41")
    matrix = (
        (0, 0x00010000, 0, -0x00010000, 0, 0, 0, 0, 0x40000000)
        if rotate_90
        else (0x00010000, 0, 0, 0, 0x00010000, 0, 0, 0, 0x40000000)
    )
    traks = []
    if audio_track_first:
        traks.append(_mp4_box(b"trak", _tkhd_box(0, 0, version=version)))
    traks.append(_mp4_box(b"trak", _tkhd_box(width, height, version=version, matrix=matrix)))
    moov = _mp4_box(b"moov", b"".join(traks), large64=large64_moov, size_zero=size_zero_moov)
    return ftyp + moov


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
                seen_graph["extra_data"] = body.get("extra_data")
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
            self.assertEqual(seen_graph["extra_data"], {"extra_pnginfo": {"workflow": {"id": "consolesmoke_deadbeef"}}})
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

    def test_video_smoke_happy_path_verifies_auth_save_video_and_mp4_dimensions(self) -> None:
        seen_auth: list[str | None] = []
        seen_graph: dict[str, Any] = {}
        mp4_bytes = _minimal_mp4(64, 48)

        class _MockVideoGateway(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_a: Any) -> None:
                return

            def do_POST(self) -> None:
                seen_auth.append(self.headers.get("Authorization"))
                seen_graph["path"] = self.path
                n = int(self.headers.get("Content-Length", "0"))
                seen_graph["prompt"] = json.loads(self.rfile.read(n).decode("utf-8"))["prompt"]
                resp = json.dumps({"prompt_id": "vjob-7"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

            def do_GET(self) -> None:
                seen_auth.append(self.headers.get("Authorization"))
                if self.path == "/video/minimax-h3/api/jobs/vjob-7":
                    doc = {
                        "id": "vjob-7",
                        "status": "completed",
                        "outputs": {
                            "3": {
                                "images": [
                                    {
                                        "filename": "consolesmoke_cafebabe_00001_.mp4",
                                        "subfolder": "",
                                        "type": "output",
                                    }
                                ],
                                "animated": [True],
                            }
                        },
                    }
                    raw = json.dumps(doc).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                elif self.path.startswith("/video/minimax-h3/view?"):
                    self.send_response(200)
                    self.send_header("Content-Type", "video/mp4")
                    self.send_header("Content-Length", str(len(mp4_bytes)))
                    self.end_headers()
                    self.wfile.write(mp4_bytes)
                else:
                    self.send_response(404)
                    self.end_headers()

        httpd, port = self._run_mock_gateway(_MockVideoGateway)
        try:
            res = test_video_via_gateway(
                gateway_port=port,
                api_key="sk-vid-key",
                served_name="minimax-h3",
                prefix="consolesmoke_cafebabe",
                sleep_fn=lambda _s: None,
            )
            self.assertIsInstance(res, VideoTestResult)
            self.assertEqual(res.kind, "video")
            self.assertEqual((res.width, res.height, res.bytes_size), (64, 48, len(mp4_bytes)))
            self.assertEqual(seen_auth, ["Bearer sk-vid-key"] * 3)
            self.assertEqual(seen_graph["path"], "/video/minimax-h3/prompt")
            save_node = seen_graph["prompt"]["3"]
            self.assertEqual(save_node["class_type"], "SaveVideo")
            self.assertEqual(save_node["inputs"]["format"], "mp4")
            self.assertEqual(save_node["inputs"]["format.codec"], "h264")
            self.assertEqual(save_node["inputs"]["filename_prefix"], "consolesmoke_cafebabe")
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_parse_mp4_dimensions_v0_v1_64bit_audio_first_size0_rotation_and_malformed(self) -> None:
        self.assertEqual(_parse_mp4_dimensions(_minimal_mp4(64, 48, version=0)), (64, 48))
        self.assertEqual(_parse_mp4_dimensions(_minimal_mp4(1920, 1088, version=1)), (1920, 1088))
        self.assertEqual(_parse_mp4_dimensions(_minimal_mp4(1280, 720, large64_moov=True)), (1280, 720))
        self.assertEqual(_parse_mp4_dimensions(_minimal_mp4(640, 360, audio_track_first=True)), (640, 360))
        self.assertEqual(_parse_mp4_dimensions(_minimal_mp4(320, 240, size_zero_moov=True)), (320, 240))
        # 90-degree rotation swaps display width/height
        self.assertEqual(_parse_mp4_dimensions(_minimal_mp4(640, 360, rotate_90=True)), (360, 640))
        # 270-degree rotation swaps display width/height
        ftyp = _mp4_box(b"ftyp", b"isom\x00\x00\x02\x00")
        mat_270 = (0, -0x00010000, 0, 0x00010000, 0, 0, 0, 0, 0x40000000)
        mp4_270 = ftyp + _mp4_box(b"moov", _mp4_box(b"trak", _tkhd_box(800, 400, version=1, matrix=mat_270)))
        self.assertEqual(_parse_mp4_dimensions(mp4_270), (400, 800))

        # Malformed containers MUST raise ApiTestError
        bad_payloads = [
            b"short",
            _mp4_box(b"moov", _mp4_box(b"trak", _tkhd_box(64, 48))),  # missing leading ftyp
            struct.pack(">I4s", 4, b"ftyp") + b"\x00" * 20,  # 0 < size < 8
            struct.pack(">I4sQ", 1, b"ftyp", 12) + b"\x00" * 20,  # 64-bit largesize < 16
            _minimal_mp4(64, 48)[:-10],  # truncated box
            ftyp + _mp4_box(b"free", b"01234567"),  # no moov
            ftyp + _mp4_box(b"moov", _mp4_box(b"trak", _tkhd_box(0, 0))),  # audio-only 0x0 track
        ]
        for bad in bad_payloads:
            with self.assertRaises(ApiTestError):
                _parse_mp4_dimensions(bad)


if __name__ == "__main__":
    unittest.main()
