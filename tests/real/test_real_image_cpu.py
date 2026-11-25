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

import hashlib
import json
import shutil
import struct
import subprocess
import threading
import time
import unittest
from pathlib import Path
from typing import Any

from agent.engines.comfy_assets import sync_custom_nodes
from agent.plan import InstancePlan
from comfy_assets.custom_nodes.colab_routers.qwen_image import NATIVE_PIXELS
from manager import vm
from manager.catalog import load_catalog
from manager.colab_lib import CcuSnapshot
from manager.contract import AuthStatus, InstanceState, MachinePhase, PresetDraft, PresetMachineDraft
from manager.server import ManagerServer
from scripts.gate import comfy_cpu
from tests.real import PROJECT_ROOT, build_real_app, isolated_real_dir, make_isolated_config
from tests.real.test_real_comfy_cpu import _SimpleWsClient, _UnixToTcpBridge, _http_call, _make_solid_rgb_png, _multipart_png
from tests.real.test_real_video_cpu import _calls_by_node, _read_fake_calls, _start_comfy_cpu, _stop_proc, _unpack_bundle_extra

ENTRY_ID = "qwen-image-2.1-uc"
STAND_INS = PROJECT_ROOT / "tests" / "real" / "fake_qwen_image_stand_ins"
WORKFLOW = PROJECT_ROOT / "comfy_assets" / "workflows" / "qwen_image_auto_api.json"


def _png_size(raw: bytes) -> tuple[int, int]:
    assert raw.startswith(b"\x89PNG\r\n\x1a\n"), raw[:16]
    width, height = struct.unpack(">II", raw[16:24])
    return width, height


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
            entry = load_catalog(PROJECT_ROOT / "models.json", PROJECT_ROOT).models[ENTRY_ID].to_plan_entry()
            base_dir, models_dir, bundle = work / "base", work / "models", work / "bundle"
            io_dir = work / "io"
            fake_log = work / "stand_ins.jsonl"

            # The instance gets exactly what a deployment bundles: colab_routers (+ test-only stand-ins).
            extra = vm.collect_comfy_bundle_files(PROJECT_ROOT, {"instances": [{"entry_id": ENTRY_ID, "engine": "comfyui", "entry": entry}]})
            _unpack_bundle_extra(bundle, extra)
            inst_plan = InstancePlan(index=0, port=0, entry_id=ENTRY_ID, served_name=entry["served_name"], kind="image",
                                     engine="comfyui", vram_share=0.6, deployment_id="dep-img", entry=entry)
            sync_custom_nodes([inst_plan], bundle, base_dir, lambda _m: None)
            shutil.copytree(STAND_INS, base_dir / "custom_nodes" / "fake_qwen_image_stand_ins")
            # Empty files under every declared target, so ComfyUI's own loader-name validation passes.
            for row in entry["engine_args"]["files"] + entry["engine_args"].get("convert", []):
                path = models_dir / row["target"]
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"")

            comfy_proc: subprocess.Popen[Any] | None = None
            bridge: _UnixToTcpBridge | None = None
            srv: ManagerServer | None = None
            ws: _SimpleWsClient | None = None
            try:
                comfy_proc, comfy_port = _start_comfy_cpu(
                    base_dir=base_dir, models_dir=models_dir, user_dir=io_dir / "user", input_dir=io_dir / "input",
                    output_dir=io_dir / "output", temp_dir=io_dir / "temp", log_path=work / "comfy.log",
                    env_extra={"QWEN_IMAGE_FAKE_LOG": str(fake_log)},
                )
                loaded = _read_fake_calls(fake_log)
                self.assertEqual(loaded[:1], [{"node": "__loaded__", "inputs": {"missing": []}}], (work / "comfy.log").read_text()[-3000:])
                bridge = _UnixToTcpBridge(work / "c.sock", comfy_port)
                app, srv = build_real_app(make_isolated_config(work / "mgr"), spawn_workers=False)
                mid = self._running_image_machine(app, work / "c.sock")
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
                    st_sub, sub = call("POST", base + "/jobs", {"client_id": "rt-d-tab", "params": {**defaults, **params}})
                    self.assertEqual(st_sub, 200, f"{case}: {sub}")
                    job = self._wait_job(call, base, sub["prompt_id"], case, work)
                    return job, _read_fake_calls(fake_log), frames.executed_nodes(sub["prompt_id"])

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
                _stop_proc(comfy_proc)

    def _running_image_machine(self, app: Any, sock: Path) -> str:
        """A machine as a finished deployment leaves it: forwardable, with the bundled workflow's hash."""
        app.catalog_store.reload()
        app.accounts._store.update(lambda d: d.setdefault("accounts", {}).__setitem__("image-cpu@example.test", {"threshold": 0.0, "action": "remind"}))
        app.accounts.record_facts("image-cpu@example.test", auth=AuthStatus.ok, assignments=[],
                                  ccu=CcuSnapshot(100.0, 0.0, 0, frozenset({"G4"}), frozenset()))
        pid = app.presets.create(PresetDraft(name="CPU 生图", idle_minutes=30, machines=[
            PresetMachineDraft(account="image-cpu@example.test", gpu="G4", models=[ENTRY_ID])]))
        mid = app.deploy.start_preset(pid)[0]
        with app.deploy._lock:
            rec = app.deploy._machines[mid]
            rec.phase = MachinePhase.running
            rec.workflow_sha256 = {WORKFLOW.name: hashlib.sha256(WORKFLOW.read_bytes()).hexdigest()}
            rec.instances[0].state = InstanceState.ready
            rec.instances[0].forward_ready = True
            rec.instances[0].sock_path = str(sock)
            app.deploy._persist_locked()
            app.deploy._republish_routes()
        return mid

    def _wait_job(self, call: Any, base: str, prompt_id: str, case: str, work: Path) -> dict[str, Any]:
        deadline = time.monotonic() + 600
        while time.monotonic() < deadline:
            st, jobs = call("GET", base + "/jobs")
            self.assertEqual(st, 200, jobs)
            job = next((j for j in jobs["jobs"] if j["id"] == prompt_id), None)
            if job is not None and job["status"] in ("completed", "failed", "cancelled"):
                self.assertEqual(job["status"], "completed", f"{case}: {job['error']}\n{(work / 'comfy.log').read_text()[-3000:]}")
                return job
            time.sleep(0.2)  # polling the instance's job list until the condition holds
        self.fail(f"{case}: job {prompt_id} did not finish in 600 s")

    def _media_size(self, call: Any, job: dict[str, Any]) -> tuple[int, int]:
        self.assertEqual(job["media"]["kind"], "image")
        st, raw = call("GET", job["media"]["url"])
        self.assertEqual(st, 200)
        return _png_size(raw)


if __name__ == "__main__":
    unittest.main()
