"""Zero-unit real check of the unified image workflow through the manager's 生成 endpoints.

A real local CPU ComfyUI (scripts/gate/comfy_cpu.py) loads the real `colab_routers` package and the
test-only stand-ins in tests/real/fake_qwen_image_stand_ins/ (heavy model nodes only, sizes kept as the real
chain keeps them); a real manager (ManagerApp + ManagerServer on loopback port 0) forwards to it through a real
AF_UNIX socket. The page's whole path is driven: state -> schema -> upload -> event stream -> submit -> job list
-> record -> media, for text-to-image (prompt enhancer on), edit with the 4K branch (enhancer off), edit with
the enhancer, repaint under a drawn mask, and the reference mode (the enhancer is off by default, so the cases
that use it switch it on). Then, with the enhancer and SeedVR2 files gone, the same ComfyUI as the local
connection (`/api/generate/local/...`): the graph the manager sends has no loader of the missing files, ComfyUI
accepts it, and a repaint runs on it. Each record's width and height are those of the PNG it saved. ComfyUI's
own validation and its lazy switches decide which nodes run; the stand-ins record what they received.
Between the two, the v7 scenario runs through the 生成 page itself in headless Chrome (tests/real/generate_page.py):
the corner keys insert the tags the real ComfyUI's /object_info declares, the 底图 mark follows the manager's
preview, the job goes from its progress card straight to the picture, and the full-screen compare shows the inputs
the manager's records name, fitted whole when their shape differs from the result's.

Run: PATH="$PWD/.pp/tmp/venv/bin:$PATH" python3 -m unittest -v tests.real.test_real_image_cpu
"""

from __future__ import annotations

import json
import threading
import unittest
from pathlib import Path
from typing import Any

from comfy_assets.custom_nodes.colab_routers.media import MASK_BLANK_GREY
from comfy_assets.custom_nodes.colab_routers.qwen_image import NATIVE_PIXELS
from comfy_assets.workflows.catalog_weights import weight_names
from comfy_assets.workflows.workflow_format import weights
from manager.catalog import load_catalog
from manager.server import ManagerServer
from scripts.gate import comfy_cpu
from scripts.gate.ui_shots import _HeadlessChrome
from scripts.gate.ui_shots_generate import straight_to_picture
from tests.real import PROJECT_ROOT, build_real_app, isolated_real_dir, make_isolated_config, persist_running_machine, say
from tests.real.generate_jobs import submit_job, wait_job
from tests.real.generate_page import run_base_and_compare
from tests.real.test_real_comfy_cpu import (
    _decode_first_png_pixel,
    _http_call,
    _make_solid_rgb_png,
    _multipart_png,
    _SimpleWsClient,
    _UnixToTcpBridge,
)
from tests.real.test_real_video_cpu import (
    StandInInstance,
    _calls_by_node,
    _read_fake_calls,
    _stop_proc,
    start_stand_in_instance,
)

ENTRY_ID = "qwen-image-2.1-uc"
WEIGHTS = weight_names(ENTRY_ID)
STAND_INS = PROJECT_ROOT / "tests" / "real" / "fake_qwen_image_stand_ins"
REFERENCE = (200, 40, 40)  # the colour of the uploaded image 1
# The roles a PC may lack and still generate: the prompt enhancer and the SeedVR2 4K files.
OPTIONAL_ROLES = ("pe_t2i", "pe_i2i", "upscale_unet", "upscale_vae")


def _entry() -> dict[str, Any]:
    return load_catalog(PROJECT_ROOT / "models.json", PROJECT_ROOT).models[ENTRY_ID].to_plan_entry()


def start_stand_in_image_instance(work: Path) -> StandInInstance:
    """qwen-image-2.1-uc with its stand-ins (fake_qwen_image_stand_ins), which must report that they loaded
    and replaced every node they list."""
    entry = _entry()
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

                def upload(name: str, png: bytes) -> str:
                    body, ctype = _multipart_png("image", name, png)
                    st, raw = _http_call(port, "POST", base + "/upload", headers={**page, "Content-Type": ctype}, body=body, timeout=60)
                    self.assertEqual(st, 200, raw)
                    return str(json.loads(raw)["name"])

                uploaded = upload("[draft] ref.png", _make_solid_rgb_png(320, 180, REFERENCE))
                self.assertTrue(uploaded.endswith("ref.png"))
                # the mask drawn on image 1: its lower half white (repaint), the upper half black (kept as it is)
                mask = upload("mask.png", _make_solid_rgb_png(320, 180, (0, 0, 0), lower=(255, 255, 255)))

                ws = _SimpleWsClient("127.0.0.1", port, f"{base}/ws?clientId=rt-d-tab", {"Origin": page["Origin"]})
                self.assertEqual(ws.status_code, 101)
                frames = _Frames(ws)

                def run(case: str, target: str = base, **params: Any) -> tuple[dict[str, Any], list[dict[str, Any]], list[str]]:
                    st_free, _ = _http_call(comfy_port, "POST", "/free", headers={"Content-Type": "application/json"},
                                            body=b'{"free_memory": true, "unload_models": true}')
                    self.assertEqual(st_free, 200)  # drop ComfyUI's cache: every branch runs its own nodes
                    fake_log.write_text("", encoding="utf-8")
                    body = {"client_id": "rt-d-tab", "params": {**defaults, **params}}
                    prompt_id = submit_job(call, target, body, case, timeout_s=600, poll_s=0.2, log=say)
                    job = wait_job(call, target, prompt_id, case, timeout_s=600, poll_s=0.2, log=say)
                    self.assertEqual(job["status"], "completed", f"{case}: {job['error']}\n{stand_in.log_path.read_text()[-3000:]}")
                    return job, _read_fake_calls(fake_log), frames.executed_nodes(prompt_id)

                def saved(job: dict[str, Any], target: str = base) -> tuple[dict[str, Any], tuple[int, int], tuple[int, int, int]]:
                    """The job's record, and the size and top-left pixel of the PNG it saved; the record's size is the PNG's."""
                    st, detail = call("GET", f"{target}/jobs/{job['id']}")
                    self.assertEqual(st, 200, detail)
                    self.assertEqual(job["media"]["kind"], "image")
                    st, raw = call("GET", job["media"]["url"])
                    self.assertEqual(st, 200)
                    width, height, pixel = _decode_first_png_pixel(raw)
                    self.assertEqual((detail["width"], detail["height"]), (width, height))
                    return detail, (width, height), pixel

                # 1. Text-to-image, prompt enhancer switched on: the t2i enhancer runs.
                job, calls, executed = run("t2i", prompt="雨后江南古镇", aspect_ratio="16:9", seed=7, steps=3, enhance=True)
                gen = _calls_by_node(calls, "TextGenerateV2")
                self.assertEqual(len(gen), 1)
                self.assertEqual(gen[0]["clip"], f"CLIP({WEIGHTS['pe_t2i']},stable_diffusion)")
                self.assertEqual(gen[0]["prompt"], "雨后江南古镇")
                encode = _calls_by_node(calls, "TextEncodeQwenImage21")[0]
                self.assertEqual(encode["prompt"], "ENHANCED(雨后江南古镇|images=0)")
                sample = _calls_by_node(calls, "KSampler")[0]
                self.assertEqual((sample["seed"], sample["steps"], sample["cfg"], sample["sampler_name"]), (7, 3, 1.0, "euler"))
                self.assertEqual(sample["latent_image"], "latent[1, 4, 192, 340]")  # EmptyLatentImage at 2720x1536
                self.assertEqual(sample["model"], "CACHE<-UNET(qwen-image-2.1-UC-BF16.safetensors)")
                self.assertEqual(_calls_by_node(calls, "SeedVR2Preprocess"), [])
                detail, size, _pixel = saved(job)
                self.assertEqual((detail["job"]["mode"], detail["seed"], size), ("t2i", 7, (2720, 1536)))
                self.assertIn("router", executed)
                self.assertIn("save", executed)

                # 2. Edit of the uploaded image (its name starts with "["), enhancer off, 4K on.
                job, calls, executed = run("edit_4k", prompt="把衣服换成蓝色", images=[uploaded], enhance=False, upscale_4k=True, seed=8)
                self.assertEqual(_calls_by_node(calls, "TextGenerateV2"), [])
                encode = _calls_by_node(calls, "TextEncodeQwenImage21")[0]
                self.assertEqual(encode["prompt"], "把衣服换成蓝色")
                self.assertEqual(encode["images"], {"image_1": "tensor[1, 180, 320, 3]"} | {f"image_{i}": None for i in range(2, 11)})
                sample = _calls_by_node(calls, "KSampler")
                self.assertEqual(sample[0]["steps"], 25)  # 0 = auto: the official templates' 25
                self.assertEqual(sample[0]["latent_image"], "latent[1, 64, 96, 170]")  # the encoder's image-1 canvas, 2720x1536
                self.assertEqual(len(sample), 2)  # the SeedVR2 restore sample too
                self.assertEqual(len(_calls_by_node(calls, "SeedVR2Conditioning")), 1)
                detail, size, _pixel = saved(job)
                self.assertEqual((detail["job"]["mode"], size), ("edit", (5440, 3072)))  # the 2x picture SeedVR2 saved

                # 3. Edit with the enhancer on: the i2i enhancer sees the image.
                job, calls, _ = run("edit_enhanced", prompt="同一个人，换成夜景", images=[uploaded], seed=9, enhance=True)
                gen = _calls_by_node(calls, "TextGenerateV2")
                self.assertEqual(len(gen), 1)
                self.assertEqual(gen[0]["clip"], f"CLIP({WEIGHTS['pe_i2i']},qwen_image)")
                self.assertEqual(gen[0]["images"]["image1"], "tensor[1, 180, 320, 3]")

                # 4. Repaint under the drawn mask: image 1 on the edit canvas, noise only under the mask, and the
                # decoded part laid over the untouched canvas.
                self._repaint(run, saved, base, uploaded, mask, seed=10)

                # 5. The reference mode: both images are references for a new picture at the aspect; the mask is ignored.
                job, calls, executed = run("reference", prompt="<image1> 的人物站在 <image2> 前", images=[uploaded, uploaded],
                                           ref_mode="reference", aspect_ratio="3:4", mask=[mask], seed=11, steps=2)
                encode = _calls_by_node(calls, "TextEncodeQwenImage21")[0]
                self.assertEqual([k for k, v in encode["images"].items() if v is not None], ["image_1", "image_2"])
                self.assertEqual(_calls_by_node(calls, "KSampler")[0]["latent_image"], "latent[1, 4, 296, 220]")  # EmptyLatentImage at 1760x2368
                self.assertEqual(_calls_by_node(calls, "VAEEncode"), [])
                self.assertFalse({"inp_enc", "inp_latent", "inp_comp"} & set(executed))
                detail, size, _pixel = saved(job)
                self.assertEqual((detail["job"]["mode"], size), ("reference", (1760, 2368)))

                st, jobs = call("GET", base + "/jobs")
                self.assertEqual([j["status"] for j in jobs["jobs"]][:5], ["completed"] * 5)
                self.assertEqual(NATIVE_PIXELS, 2048 * 2048)
                self._page_scenario(work, port, base, inst["served_name"], call, reference=job["id"])

                # 6. The same ComfyUI as the local connection, on a PC without the enhancer and SeedVR2 files.
                rows = {row["role"]: row for row in _entry()["engine_args"]["files"]}
                for role in OPTIONAL_ROLES:
                    (work / "models" / rows[role]["target"]).unlink()
                st, view = call("PUT", "/api/local-comfy", {"enabled": True, "url": f"http://127.0.0.1:{comfy_port}", "weights": {}})
                self.assertEqual((st, view["status"]), (200, "connected"), view)
                model = next(m for m in view["models"] if m["entry_id"] == ENTRY_ID)
                self.assertEqual(model["generate"], {"allowed": True, "reason": None})
                self.assertEqual({w["role"] for w in model["weights"] if w["current"] is None}, set(OPTIONAL_ROLES))
                local = f"/api/generate/local/{ENTRY_ID}"
                st, schema = call("GET", local + "/schema")
                self.assertEqual(st, 200, schema)
                unavailable = {p["name"] for p in schema["params"] for r in p["requires"] if r["reason"]}
                self.assertEqual(unavailable, {"enhance", "upscale_4k"})
                st, err = call("POST", local + "/jobs", {"client_id": "rt-d-tab", "params": {**defaults, "upscale_4k": True}})
                self.assertEqual((st, err["error"]["code"]), (400, "invalid_request"), err)
                prompt_id = self._repaint(run, saved, local, uploaded, mask, seed=12)
                # what ComfyUI ran: the bundled graph without the loaders of the missing files and what hung on them
                st, raw = _http_call(comfy_port, "GET", f"/api/jobs/{prompt_id}")
                self.assertEqual(st, 200)
                graph = json.loads(raw)["workflow"]["prompt"]
                self.assertEqual({w.role for w in weights(graph)}, {"clip", "vae", "unet_gguf"})
                self.assertFalse([node_id for node_id in graph if node_id.startswith(("pe_", "up_"))])

                # 7. Deleting a record deletes the file it saved, through the bundled colab_routers' own route; a clear
                # deletes every other record with its file; the uploads stay.
                st, detail = call("GET", f"{local}/jobs/{prompt_id}")
                png = stand_in.output_dir / detail["output"]["spec"].removesuffix(" [output]")
                self.assertTrue(png.is_file(), png)
                st, done = call("POST", local + "/jobs/delete", {"ids": [prompt_id]})
                self.assertEqual((st, done), (200, {"deleted": 1, "files_deleted": 1, "records_only": False, "reason": None}))
                self.assertFalse(png.exists())
                self.assertEqual(call("GET", f"{local}/jobs/{prompt_id}")[0], 404)
                left = sorted(stand_in.output_dir.rglob("*.png"))
                st, done = call("POST", base + "/jobs/clear", {})
                self.assertEqual((st, done["deleted"], done["files_deleted"], done["reason"]), (200, 6, len(left), None), (done, left))
                self.assertEqual((list(stand_in.output_dir.rglob("*.png")), call("GET", base + "/jobs")[1]["jobs"]), ([], []))
                self.assertTrue((stand_in.output_dir.parent / "input" / uploaded).is_file())
                st, raw = _http_call(comfy_port, "POST", "/colab/history/delete", headers={"Content-Type": "application/json"}, body=b'{"ids": "x"}')
                self.assertEqual(st, 400, raw)
                # what an instance whose colab_routers predates the routes answers (the manager then deletes the records only)
                st, _raw = _http_call(comfy_port, "POST", "/colab/history/no-such-route", headers={"Content-Type": "application/json"}, body=b"{}")
                self.assertEqual(st, 405)
            finally:
                if ws is not None:
                    ws.close()
                if srv is not None:
                    srv.stop()
                if bridge is not None:
                    bridge.close()
                _stop_proc(stand_in.proc if stand_in is not None else None)

    def _page_scenario(self, work: Path, port: int, base: str, served_name: str, call: Any, *, reference: str) -> None:
        """5b. Scenario 9 of the v7 plan through the page: a sharp but incomplete screenshot and a complete but blurry
        photo go in; the 底图 mark shows the screenshot is the base; Alt + ← puts the photo first; its corner key and
        the screenshot's write 「以<image1>为底图，参考<image2>的细节」; 生成; full screen, 对比 against 图1, the divider
        dragged, 图2 (another shape: fitted whole, with the note); → to the reference record of case 5, still compared."""
        screenshot = work / "sharp-screenshot.png"  # landscape
        photo = work / "complete-blurry.png"  # portrait: the picture follows it once it is image 1
        screenshot.write_bytes(_make_solid_rgb_png(320, 180, (40, 120, 200)))
        photo.write_bytes(_make_solid_rgb_png(180, 320, (60, 160, 90)))
        with _HeadlessChrome(work / "chrome") as cdp:
            shown = run_base_and_compare(cdp, page_url=f"http://127.0.0.1:{port}", served_name=served_name, first=screenshot, second=photo)
            self.assertEqual((cdp.console_errors, cdp.page_errors), ([], []))
        tips = lambda chips: [next(f.name for f in (screenshot, photo) if f.name in c["tip"]) for c in chips]  # noqa: E731
        # the tags are the ones the real ComfyUI declares; the mark is the manager's preview of the edit mode
        self.assertEqual([(c["insert"], c["base"], c["ring"]) for c in shown["chips"]], [("插入 <image1>", True, True), ("插入 <image2>", False, False)], shown)
        self.assertEqual(tips(shown["chips"]), [screenshot.name, photo.name])
        self.assertIn("<image1> 是底图", shown["usage"] or "", shown)
        self.assertEqual(tips(shown["chips_moved"]), [photo.name, screenshot.name], shown)  # Alt + ←: the photo is image 1
        self.assertEqual([(c["insert"], c["base"]) for c in shown["chips_moved"]], [("插入 <image1>", True), ("插入 <image2>", False)], shown)
        self.assertEqual(shown["prompt"], "以<image1>为底图，参考<image2>的细节")
        self.assertTrue(straight_to_picture(shown["seen"]), shown["seen"])  # no end card between the progress and the picture

        st, jobs = call("GET", base + "/jobs")
        made = next(j for j in jobs["jobs"] if j["media"] and j["media"]["url"] == shown["result"])
        st, detail = call("GET", f"{base}/jobs/{made['id']}")
        self.assertEqual(st, 200, detail)
        images = detail["params"]["images"]
        self.assertEqual((detail["job"]["mode"], detail["params"]["prompt"]), ("edit", shown["prompt"]))
        self.assertEqual([r["spec"].endswith(f.name) for r, f in zip(images, (photo, screenshot))], [True, True], images)  # the order as moved
        size = [detail["width"], detail["height"]]
        one, two, nxt = shown["view_1"], shown["view_2"], shown["view_next"]
        # 图1 is the photo the picture follows: same shape, scaled to the result
        self.assertEqual((one["result"], one["left"]["src"], one["left"]["size"], one["pick"]), (size, images[0]["url"], [180, 320], "图1"), one)
        self.assertTrue(one["frameCmp"] and one["left"]["fit"] == "contain", one)
        self.assertNotIn("画幅与结果不同", one["foot"], one)
        self.assertLess(shown["line_moved"][1], shown["line_moved"][0] - 50, shown["line_moved"])  # the divider was dragged
        # 图2, the screenshot: another shape, fitted whole into the result's frame, and the foot says so
        self.assertEqual((two["left"]["src"], two["left"]["size"], two["pick"]), (images[1]["url"], [320, 180], "图2"), two)
        self.assertEqual(two["foot"], f"结果 {size[0]}×{size[1]} · 图2 320×180 · 画幅与结果不同：完整放进结果画面，格纹处没有图", two)
        # the reference record of case 5 (two 320×180 inputs, a 3:4 picture): compare stays on, its 图1 fitted whole
        st, ref = call("GET", f"{base}/jobs/{reference}")
        self.assertEqual(st, 200, ref)
        self.assertTrue(nxt["title"].startswith(f"#{reference[-6:]}"), nxt)
        self.assertEqual((nxt["left"]["src"], nxt["result"]), (ref["params"]["images"][0]["url"], [ref["width"], ref["height"]]), nxt)
        self.assertEqual(nxt["foot"], f"结果 {ref['width']}×{ref['height']} · 图1 320×180 · 画幅与结果不同：完整放进结果画面，格纹处没有图", nxt)
        say(f"[v7 page] tags, 底图, reorder, prompt {shown['prompt']!r}, straight to the picture, compare 图1 / 图2 / the reference record")

    def _repaint(self, run: Any, saved: Any, target: str, image: str, mask: str, *, seed: int) -> str:
        """A repaint of `image` under `mask` on `target`, checked; its prompt id."""
        job, calls, executed = run(f"inpaint@{target}", target, prompt="把下半部分换成草地", images=[image], mask=[mask], seed=seed, steps=2)
        encoded = _calls_by_node(calls, "VAEEncode")
        self.assertEqual([c["pixels"] for c in encoded], ["tensor[1, 1536, 2720, 3]"])  # image 1 on the edit canvas
        # the canvas's latent with the mask as the noise mask (SetLatentNoiseMask, real)
        self.assertEqual(_calls_by_node(calls, "KSampler")[0]["latent_image"], "latent[1, 64, 96, 170]+noise_mask[1, 1, 1536, 2720]")
        self.assertTrue({"inp_enc", "inp_latent", "inp_comp"} <= set(executed), executed)
        # the model sees image 1 with the painted lower half blanked to grey, the upper half as it is
        seen = _calls_by_node(calls, "TextEncodeQwenImage21.image_1")[0]
        self.assertTrue(all(abs(a - b) <= 2 for a, b in zip(seen["top_left"], REFERENCE)), seen)
        self.assertEqual(seen["bottom_left"], [round(MASK_BLANK_GREY * 255)] * 3)
        detail, size, pixel = saved(job, target)
        self.assertEqual((detail["job"]["mode"], detail["seed"], size), ("inpaint", seed, (2720, 1536)))
        self.assertEqual(detail["params"]["mask"][0]["spec"], mask)
        # outside the mask the canvas stays: the top-left pixel is image 1's colour, not the decoded grey
        self.assertTrue(all(abs(a - b) <= 2 for a, b in zip(pixel, REFERENCE)), pixel)
        return str(job["id"])


if __name__ == "__main__":
    unittest.main()
