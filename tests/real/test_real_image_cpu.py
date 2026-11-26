"""Zero-unit real check of the unified image workflow through the manager's 生成 endpoints.

A real local CPU ComfyUI (scripts/gate/comfy_cpu.py) loads the real `colab_routers` package and the
test-only stand-ins in tests/real/fake_qwen_image_stand_ins/ (heavy model nodes only); a real manager
(ManagerApp + ManagerServer on loopback port 0) forwards to it through a real AF_UNIX socket. The
page's whole path is driven: state -> schema -> upload -> event stream -> submit -> job list -> media,
for text-to-image (prompt enhancer on), reference edit (enhancer off) and the 4K branch. ComfyUI's own
validation and its lazy switches decide which nodes run; the stand-ins record what they received.

Run: PATH="$PWD/.pp/tmp/venv/bin:$PATH" python3 -m unittest -v tests.real.test_real_image_cpu
"""

from __future__ import annotations

import json
import struct
import threading
import unittest
from pathlib import Path
from typing import Any

from comfy_assets.custom_nodes.colab_routers.qwen_image import NATIVE_PIXELS
from manager.catalog import load_catalog
from manager.server import ManagerServer
from scripts.gate import comfy_cpu
from tests.real import PROJECT_ROOT, build_real_app, isolated_real_dir, make_isolated_config, persist_running_machine, say
from tests.real.generate_jobs import submit_job, wait_job
from tests.real.test_real_comfy_cpu import _SimpleWsClient, _UnixToTcpBridge, _http_call, _make_solid_rgb_png, _multipart_png
from tests.real.test_real_video_cpu import (
    StandInInstance,
    _calls_by_node,
    _read_fake_calls,
    _stop_proc,
    start_stand_in_instance,
)

ENTRY_ID = "qwen-image-2.1-uc"
STAND_INS = PROJECT_ROOT / "tests" / "real" / "fake_qwen_image_stand_ins"


def _png_size(raw: bytes) -> tuple[int, int]:
    assert raw.startswith(b"\x89PNG\r\n\x1a\n"), raw[:16]
    width, height = struct.unpack(">II", raw[16:24])
    return width, height


def start_stand_in_image_instance(work: Path) -> StandInInstance:
    """qwen-image-2.1-uc with its stand-ins (fake_qwen_image_stand_ins), which must report that they loaded
    and replaced every node they list."""
    entry = load_catalog(PROJECT_ROOT / "models.json", PROJECT_ROOT).models[ENTRY_ID].to_plan_entry()
    inst = start_stand_in_instance(work, ENTRY_ID, entry, deployment_id="dep-img", stand_ins=STAND_INS,
                                   log_env="QWEN_IMAGE_FAKE_LOG")
    loaded = _read_fake_calls(inst.fake_log)
    if loaded[:1] != [{"node": "__loaded__", "inputs": {"missing": []}}]:
        _stop_proc(inst.proc)
        raise AssertionError(f"the image stand-ins did not load: {loaded[:1]}\n{inst.log_path.read_text()[-3000:]}")
    return inst


class _Frames:
    """Collects the event stream's text frames in a thread."""

    def __init__(self, ws: _SimpleWsClient) -> None:
        self.ws = ws
        self.items: list[dict[str, Any]] = []
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while True:
            try:
                opcode, payload = self.ws.recv_frame(timeout=600)
            except Exception:  # noqa: BLE001 - the stream ends when the test closes it
                return
            if opcode == 0x1:
                self.items.append(json.loads(payload.decode("utf-8")))
            elif opcode == 0x8:
                return

    def executed_nodes(self, prompt_id: str) -> list[str]:
        return [f["data"]["node"] for f in self.items if f.get("type") == "executing" and f["data"].get("prompt_id") == prompt_id and f["data"].get("node")]


class TestRealImageCpu(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        missing = comfy_cpu.missing()
        if missing is not None:
            raise unittest.SkipTest(missing)

    def test_image_graph_on_cpu_comfyui_through_generate_endpoints(self) -> None:
        with isolated_real_dir("image-cpu") as work:
            stand_in: StandInInstance | None = None
            bridge: _UnixToTcpBridge | None = None
            srv: ManagerServer | None = None
            ws: _SimpleWsClient | None = None
            try:
                stand_in = start_stand_in_image_instance(work)
                comfy_port, fake_log = stand_in.port, stand_in.fake_log
                bridge = _UnixToTcpBridge(work / "c.sock", comfy_port)
                app, srv = build_real_app(make_isolated_config(work / "mgr"), spawn_workers=False)
                mid = persist_running_machine(app, "image-cpu@example.test", {ENTRY_ID: work / "c.sock"})
                srv.start()
                port = srv.bound_port
                base = f"/api/generate/{mid}/{ENTRY_ID}"
                page = {"Host": f"127.0.0.1:{port}", "Origin": f"http://127.0.0.1:{port}"}

                def call(method: str, path: str, body: Any = None) -> tuple[int, Any]:
                    raw = json.dumps(body).encode() if body is not None else None
                    st, data = _http_call(port, method, path, headers={**page, "Content-Type": "application/json"}, body=raw, timeout=60)
                    return st, json.loads(data) if data.startswith((b"{", b"[")) else data

                st, state = call("GET", "/api/state")
                inst = state["machines"][0]["instances"][0]
                self.assertEqual((st, inst["generate"]), (200, {"allowed": True, "reason": None}))

                st, schema = call("GET", base + "/schema")
                self.assertEqual((st, schema["entry_class"]), (200, "QwenImageRouter"), schema)
                defaults = {p["name"]: ([] if p["type"] == "media" else p["default"]) for p in schema["params"]}

                body, ctype = _multipart_png("image", "[draft] ref.png", _make_solid_rgb_png(320, 180, (200, 40, 40)))
                st, raw = _http_call(port, "POST", base + "/upload", headers={**page, "Content-Type": ctype}, body=body, timeout=60)
                self.assertEqual(st, 200, raw)
                uploaded = json.loads(raw)["name"]
                self.assertTrue(uploaded.endswith("ref.png"))

                ws = _SimpleWsClient("127.0.0.1", port, f"{base}/ws?clientId=rt-d-tab", {"Origin": page["Origin"]})
                self.assertEqual(ws.status_code, 101)
                frames = _Frames(ws)

                def run(case: str, **params: Any) -> tuple[dict[str, Any], list[dict[str, Any]], list[str]]:
                    st_free, _ = _http_call(comfy_port, "POST", "/free", headers={"Content-Type": "application/json"},
                                            body=b'{"free_memory": true, "unload_models": true}')
                    self.assertEqual(st_free, 200)  # drop ComfyUI's cache: every branch runs its own nodes
                    fake_log.write_text("", encoding="utf-8")
                    body = {"client_id": "rt-d-tab", "params": {**defaults, **params}}
                    prompt_id = submit_job(call, base, body, case, timeout_s=600, poll_s=0.2, log=say)
                    job = wait_job(call, base, prompt_id, case, timeout_s=600, poll_s=0.2, log=say)
                    self.assertEqual(job["status"], "completed", f"{case}: {job['error']}\n{stand_in.log_path.read_text()[-3000:]}")
                    return job, _read_fake_calls(fake_log), frames.executed_nodes(prompt_id)

                # 1. Text-to-image, prompt enhancer on (the node's default): the t2i enhancer runs.
                job, calls, executed = run("t2i", prompt="雨后江南古镇", aspect_ratio="16:9", seed=7, steps=3)
                gen = _calls_by_node(calls, "TextGenerateV2")
                self.assertEqual(len(gen), 1)
                self.assertEqual(gen[0]["clip"], "CLIP(qwen3.5_9b_qwen_image_2.1_pe_t2i.int8_convrot.safetensors,stable_diffusion)")
                self.assertEqual(gen[0]["prompt"], "雨后江南古镇")
                encode = _calls_by_node(calls, "TextEncodeQwenImage21")[0]
                self.assertEqual(encode["prompt"], "ENHANCED(雨后江南古镇|images=0)")
                sample = _calls_by_node(calls, "KSampler")[0]
                self.assertEqual((sample["seed"], sample["steps"], sample["cfg"], sample["sampler_name"]), (7, 3, 1.0, "euler"))
                self.assertEqual(sample["latent_image"], "latent[1, 4, 192, 340]")  # EmptyLatentImage at 2720x1536
                self.assertEqual(sample["model"], "CACHE<-UNET(qwen-image-2.1-UC-BF16.safetensors)")
                self.assertEqual(_calls_by_node(calls, "SeedVR2Preprocess"), [])
                self.assertEqual(self._media_size(call, job), (64, 48))
                self.assertIn("router", executed)
                self.assertIn("save", executed)

                # 2. Reference edit (the uploaded image, name starting with "["), enhancer off, 4K on.
                job, calls, executed = run("edit_4k", prompt="把衣服换成蓝色", images=[uploaded], enhance=False, upscale_4k=True, seed=8)
                self.assertEqual(_calls_by_node(calls, "TextGenerateV2"), [])
                encode = _calls_by_node(calls, "TextEncodeQwenImage21")[0]
                self.assertEqual(encode["prompt"], "把衣服换成蓝色")
                self.assertEqual(encode["images"], {"image_1": "tensor[1, 180, 320, 3]"} | {f"image_{i}": None for i in range(2, 11)})
                sample = _calls_by_node(calls, "KSampler")
                self.assertEqual(sample[0]["steps"], 25)  # 0 = auto: the official templates' 25
                self.assertTrue(sample[0]["latent_image"].startswith("latent[1, 64, "))  # the encoder's image-1 canvas
                self.assertEqual(len(sample), 2)  # the SeedVR2 restore sample too
                self.assertEqual(len(_calls_by_node(calls, "SeedVR2Conditioning")), 1)
                self.assertEqual(self._media_size(call, job), (128, 96))

                # 3. Reference edit with the enhancer on: the i2i enhancer sees the image.
                job, calls, _ = run("edit_enhanced", prompt="同一个人，换成夜景", images=[uploaded], seed=9)
                gen = _calls_by_node(calls, "TextGenerateV2")
                self.assertEqual(len(gen), 1)
                self.assertEqual(gen[0]["clip"], "CLIP(qwen3.5_9b_qwen_image_2.1_pe_i2i.int8_convrot.safetensors,qwen_image)")
                self.assertEqual(gen[0]["images"]["image1"], "tensor[1, 180, 320, 3]")

                st, jobs = call("GET", base + "/jobs")
                self.assertEqual([j["status"] for j in jobs["jobs"]][:3], ["completed"] * 3)
                self.assertEqual(NATIVE_PIXELS, 2048 * 2048)
            finally:
                if ws is not None:
                    ws.close()
                if srv is not None:
                    srv.stop()
                if bridge is not None:
                    bridge.close()
                _stop_proc(stand_in.proc if stand_in is not None else None)

    def _media_size(self, call: Any, job: dict[str, Any]) -> tuple[int, int]:
        self.assertEqual(job["media"]["kind"], "image")
        st, raw = call("GET", job["media"]["url"])
        self.assertEqual(st, 200)
        return _png_size(raw)


if __name__ == "__main__":
    unittest.main()
