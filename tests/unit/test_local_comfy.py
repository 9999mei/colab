"""Unit tests for manager/local_comfy.py: the address rule, the settings file, what a local ComfyUI offers
(weights, reasons, the workflow to run), the background look at it, and the project's runtime: when the page may
start and stop it, what the connection says while it starts or is stopped, the connection's switch starting and
stopping it, and freeing its memory; and the GPU memory the connection shows."""

from __future__ import annotations

import json
import stat
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from comfy_assets.workflows import build_qwen_image_workflow
from comfy_assets.workflows.workflow_format import weights as workflow_weights
from manager import local_comfy
from manager.catalog import CatalogStore
from manager.comfy_api import ComfyApiError, DeviceInfo
from manager.contract import ApiError, ErrorCode, LocalComfyRequest
from manager.local_comfy import LocalComfy, LocalConfigError, parse_url
from manager.store import JsonStore
from tests.fixtures.catalog import PROJECT_ROOT, REAL_CATALOG_PATH
from tests.fixtures.local_pc import RTX_3090, USER_PC_CHOICES, USER_PC_FILES, LocalPc, PcGpu, PcRuntime, connect, restarted

QWEN = "qwen-image-2.1-uc"
URL = "http://127.0.0.1:8188"


def _store() -> CatalogStore:
    store = CatalogStore(REAL_CATALOG_PATH, PROJECT_ROOT)
    store.reload()
    return store


def _model(local: LocalComfy, model_id: str = QWEN):
    return next(m for m in local.view().models if m.entry_id == model_id)


def _rows(local: LocalComfy, model_id: str = QWEN):
    return {w.role: w for w in _model(local, model_id).weights}


class TestAddressRule(unittest.TestCase):
    def test_only_this_pc_or_a_private_address_is_accepted(self) -> None:
        for url, canonical in (
            ("http://127.0.0.1:8188", "http://127.0.0.1:8188"),
            ("http://127.5.4.3:9/", "http://127.5.4.3:9"),  # one slash after the port is the same address
            ("http://LOCALHOST:8188", "http://localhost:8188"),
            ("http://localhost", "http://localhost:80"),  # the default port is made explicit
            ("http://10.1.2.3:8188", "http://10.1.2.3:8188"),
            ("http://172.16.0.9:8188", "http://172.16.0.9:8188"),
            ("http://172.31.255.1:8188", "http://172.31.255.1:8188"),
            ("http://192.168.1.20:8188", "http://192.168.1.20:8188"),
        ):
            with self.subTest(url=url):
                self.assertEqual(parse_url(url).url, canonical)
        for url, why in (
            ("http://8.8.8.8:8188", "8.8.8.8"),
            ("http://172.32.0.1:8188", "172.32.0.1"),  # just outside 172.16/12
            ("http://100.64.0.2:8188", "100.64.0.2"),
            ("http://169.254.1.1:8188", "169.254.1.1"),
            ("http://example.com:8188", "example.com"),
            ("http://0.0.0.0:8188", "0.0.0.0"),
            ("http://[::1]:8188", "::1"),  # IPv4 only, as the pages' own rule
            ("https://127.0.0.1:8188", "http://"),
            ("http://user:pw@127.0.0.1:8188", "用户名"),
            ("http://127.0.0.1:8188/prompt", "路径"),
            ("http://127.0.0.1:8188?x=1", "查询"),
            ("http://127.0.0.1:8188#a", "片段"),
            ("http://127.0.0.1:99999", "99999"),
            ("", "http://"),
        ):
            with self.subTest(url=url):
                with self.assertRaises(ApiError) as ctx:
                    parse_url(url)
                self.assertEqual(ctx.exception.code, ErrorCode.invalid_request)
                self.assertIn(why, ctx.exception.message)


class TestSettings(unittest.TestCase):
    def test_defaults_then_saved_settings_are_kept_in_a_private_file_and_read_back(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "local_comfy.json"
            local = LocalComfy(store=JsonStore(path), catalog_store=_store(), project_root=PROJECT_ROOT, runtime=PcRuntime())
            local.load()
            view = local.view()
            self.assertEqual((view.enabled, view.url, view.status, view.reason, view.models), (False, URL, "disabled", None, []))
            self.assertFalse(path.exists())

            pc = LocalPc(USER_PC_FILES)
            local = connect(Path(td), pc, _store(), PROJECT_ROOT, weights=USER_PC_CHOICES, url="http://localhost:8190/")
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
            self.assertEqual(
                json.loads(path.read_text(encoding="utf-8")),
                {"enabled": True, "url": "http://localhost:8190", "weights": USER_PC_CHOICES},
            )
            again = LocalComfy(store=JsonStore(path), catalog_store=_store(), project_root=PROJECT_ROOT, runtime=PcRuntime())
            again.load()  # a restart: the settings are in force, the connection is being made
            self.assertEqual((again.view().enabled, again.view().url, again.view().status), (True, "http://localhost:8190", "connecting"))

    def test_a_save_merges_the_chosen_files_and_none_clears_one(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            local = connect(Path(td), LocalPc(USER_PC_FILES), _store(), PROJECT_ROOT, weights=USER_PC_CHOICES)
            only_vae = LocalComfyRequest(enabled=True, url=URL, weights={QWEN: {"vae": "qwen_image_2.1_vae_bf16.safetensors", "clip": None}})
            view = local.save(only_vae)
            rows = {w.role: w for w in view.models[0].weights}
            self.assertEqual((rows["vae"].selected, rows["clip"].selected, rows["unet_gguf"].selected), ("qwen_image_2.1_vae_bf16.safetensors", None, USER_PC_CHOICES[QWEN]["unet_gguf"]))
            stored = json.loads((Path(td) / "local_comfy.json").read_text(encoding="utf-8"))
            self.assertEqual(stored["weights"], {QWEN: {"unet_gguf": USER_PC_CHOICES[QWEN]["unet_gguf"], "vae": "qwen_image_2.1_vae_bf16.safetensors"}})
            local.save(LocalComfyRequest(enabled=True, url=URL))  # no weights in the request: the choices stay
            self.assertEqual(json.loads((Path(td) / "local_comfy.json").read_text(encoding="utf-8"))["weights"], stored["weights"])

    def test_a_request_that_cannot_be_kept_is_refused_whole(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            local = connect(Path(td), LocalPc(USER_PC_FILES), _store(), PROJECT_ROOT, weights=USER_PC_CHOICES)
            before = (Path(td) / "local_comfy.json").read_text(encoding="utf-8")
            for request, why in (
                (LocalComfyRequest(enabled=False, url="http://8.8.8.8:8188"), "8.8.8.8"),
                (LocalComfyRequest(enabled=True, url=URL, weights={"qwen3-8b-fp8": {"clip": "x.safetensors"}}), "本机没有可用于生成的模型 qwen3-8b-fp8"),  # an LLM is not offered
                (LocalComfyRequest(enabled=True, url=URL, weights={QWEN: {"nope": "x.safetensors"}}), "没有权重角色 nope"),
                (LocalComfyRequest(enabled=True, url=URL, weights={QWEN: {"vae": " "}}), "文件名不能为空"),
            ):
                with self.subTest(why=why):
                    with self.assertRaises(ApiError) as ctx:
                        local.save(request)
                    self.assertEqual(ctx.exception.code, ErrorCode.invalid_request)
                    self.assertIn(why, ctx.exception.message)
            self.assertEqual((Path(td) / "local_comfy.json").read_text(encoding="utf-8"), before)  # nothing was written
            self.assertEqual(local.view().models[0].weights[0].selected, None)

    def test_a_settings_file_that_is_not_usable_stops_the_start_naming_it(self) -> None:
        for doc, why in (
            ({"enabled": "yes", "url": URL}, "enabled"),
            ({"enabled": True, "url": 3}, "url"),
            ({"enabled": True, "url": "http://8.8.8.8:8188"}, "url 无效"),
            ({"enabled": True, "url": URL, "weights": {"m": {"r": ""}}}, "weights"),
            ({"enabled": True, "url": URL, "weights": []}, "weights"),
            ({"enabled": True, "url": URL, "extra": 1}, "extra"),
        ):
            with tempfile.TemporaryDirectory() as td, self.subTest(doc=doc):
                path = Path(td) / "local_comfy.json"
                path.write_text(json.dumps(doc), encoding="utf-8")
                local = LocalComfy(store=JsonStore(path), catalog_store=_store(), project_root=PROJECT_ROOT, runtime=PcRuntime())
                with self.assertRaises(LocalConfigError) as ctx:
                    local.load()
                self.assertIn(str(path), str(ctx.exception))
                self.assertIn(why, str(ctx.exception))
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "local_comfy.json"
            path.write_text("{not json", encoding="utf-8")
            with self.assertRaises(LocalConfigError):
                LocalComfy(store=JsonStore(path), catalog_store=_store(), project_root=PROJECT_ROOT, runtime=PcRuntime()).load()


class TestOffers(unittest.TestCase):
    def test_the_users_pc_offers_the_image_model_without_its_optional_weights(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            local = connect(Path(td), LocalPc(USER_PC_FILES, queue=(1, 2)), _store(), PROJECT_ROOT, weights=USER_PC_CHOICES)
            view = local.view()
            self.assertEqual(
                (view.enabled, view.url, view.status, view.reason, view.running, view.pending, view.gpu, view.vram_gib),
                (True, URL, "connected", None, 1, 2, "NVIDIA GeForce RTX 3090", 24.0),
            )
            self.assertEqual([m.entry_id for m in view.models], [QWEN, "minimax-h3"])  # image and video models with an entry workflow; no LLM
            qwen = view.models[0]
            self.assertEqual((qwen.name, qwen.kind.value, qwen.served_name, qwen.generate.allowed, qwen.generate.reason), ("Qwen-Image 2.1 无审查完整版", "image", "qwen-image-2.1", True, None))
            rows = {w.role: w for w in qwen.weights}
            self.assertEqual(list(rows), ["pe_t2i", "pe_i2i", "clip", "vae", "unet_gguf", "upscale_vae", "upscale_unet"])  # the workflow's loaders, in order
            # optional = named by a param's requirement, and the param it enables
            self.assertEqual({r: (w.optional, w.gates) for r, w in rows.items()}, {
                "pe_t2i": (True, ["enhance"]), "pe_i2i": (True, ["enhance"]), "clip": (False, []), "vae": (False, []),
                "unet_gguf": (False, []), "upscale_vae": (True, ["upscale_4k"]), "upscale_unet": (True, ["upscale_4k"]),
            })
            # the models folder is that of the catalog file the workflow names (the converted one for the diffusion model)
            self.assertEqual({r: w.folder for r, w in rows.items()}, {
                "pe_t2i": "text_encoders", "pe_i2i": "text_encoders", "clip": "text_encoders", "vae": "vae",
                "unet_gguf": "diffusion_models", "upscale_vae": "vae", "upscale_unet": "diffusion_models",
            })
            # current: the chosen file when the PC lists it, else the file the workflow names when listed, else none
            self.assertEqual(
                {r: (w.selected, w.current) for r, w in rows.items()},
                {
                    "pe_t2i": (None, None),
                    "pe_i2i": (None, None),
                    "clip": ("qwen3vl_8b_int8_convrot.safetensors",) * 2,
                    "vae": (None, "qwen_image_2.1_vae_bf16.safetensors"),  # not chosen, and the workflow's own file is there
                    "unet_gguf": ("qwen-image-2.1-UC-int8_convrot.safetensors",) * 2,
                    "upscale_vae": (None, None),
                    "upscale_unet": (None, None),
                },
            )
            self.assertEqual(rows["unet_gguf"].expected, "qwen-image-2.1-UC-BF16.safetensors")
            self.assertEqual(rows["unet_gguf"].options, USER_PC_FILES["diffusion_models"])
            self.assertEqual(rows["vae"].options, USER_PC_FILES["vae"])

            h3 = view.models[1]
            self.assertFalse(h3.generate.allowed)
            self.assertTrue(h3.generate.reason.startswith("本机缺少权重：文本编码器需要 qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors（另有 10 项），"))
            self.assertTrue(all(not w.optional and w.gates == [] for w in h3.weights))  # every H3 weight is required
            self.assertEqual(len(h3.weights), len(workflow_weights(json.loads((PROJECT_ROOT / "comfy_assets/workflows/h3_auto_api.json").read_text(encoding="utf-8")))))

    def test_a_chosen_file_that_is_not_listed_falls_back_to_the_workflows_own_and_then_to_none(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            gone = {QWEN: {"unet_gguf": "deleted.safetensors", "vae": "also-deleted.safetensors", "pe_t2i": "qwen3.5_9b_qwen_image_2.1_pe_t2i.int8_convrot.safetensors"}}
            local = connect(Path(td), LocalPc({**USER_PC_FILES, "diffusion_models": ["qwen-image-2.1-UC-BF16.safetensors"]}), _store(), PROJECT_ROOT, weights=gone)
            rows = _rows(local)
            self.assertEqual((rows["unet_gguf"].selected, rows["unet_gguf"].current), ("deleted.safetensors", "qwen-image-2.1-UC-BF16.safetensors"))
            self.assertEqual((rows["vae"].selected, rows["vae"].current), ("also-deleted.safetensors", "qwen_image_2.1_vae_bf16.safetensors"))
            self.assertEqual(rows["pe_t2i"].current, "qwen3.5_9b_qwen_image_2.1_pe_t2i.int8_convrot.safetensors")  # the user chose the official one

    def test_why_a_model_is_not_offered_in_the_order_the_checks_run(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            for name, pc, weights, reason in (
                ("down", LocalPc(USER_PC_FILES, reachable=False), USER_PC_CHOICES, "无法连接 http://127.0.0.1:8188：实例不可达（GET /queue）"),
                ("no-node", LocalPc(USER_PC_FILES, missing_classes=["QwenImageRouter"]), USER_PC_CHOICES,
                 "本机 ComfyUI 没有入口节点 QwenImageRouter：先运行 python3 scripts/local_comfy.py setup"),
                ("no-vae", LocalPc({**USER_PC_FILES, "vae": []}), USER_PC_CHOICES,
                 "本机缺少权重：VAE需要 qwen_image_2.1_vae_bf16.safetensors，可在本机设置里改选"),
                ("two-missing", LocalPc({**USER_PC_FILES, "vae": [], "text_encoders": []}), {},
                 "本机缺少权重：文本编码器需要 qwen3vl_8b_bf16.safetensors（另有 2 项），可在本机设置里改选"),
                ("no-loader", LocalPc(USER_PC_FILES, missing_classes=["VAELoader"]), USER_PC_CHOICES,
                 "本机缺少权重：VAE需要 qwen_image_2.1_vae_bf16.safetensors，可在本机设置里改选"),  # a loader class it does not have lists nothing
                ("small-card", LocalPc(USER_PC_FILES, device=DeviceInfo("Tiny GPU", 8 * 2**30, 6 * 2**30)), USER_PC_CHOICES,
                 "需要约 20 GB 显存，本机 Tiny GPU 只有 8 GB"),
            ):
                with self.subTest(case=name):
                    (base / name).mkdir()
                    model = _model(connect(base / name, pc, _store(), PROJECT_ROOT, weights=weights))
                    self.assertFalse(model.generate.allowed)
                    self.assertTrue(model.generate.reason.startswith(reason), model.generate.reason)
            # the weights of a model that is refused for its memory are still listed (the user can see what is chosen)
            self.assertEqual([w.role for w in model.weights][-1], "upscale_unet")
            # without a reachable ComfyUI there is nothing to say about weights
            self.assertEqual(_model(connect(base / "down", LocalPc(USER_PC_FILES, reachable=False), _store(), PROJECT_ROOT)).weights, [])

    def test_the_workflow_to_run_has_the_chosen_files_and_none_of_the_missing_optional_ones(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            local = connect(Path(td), LocalPc(USER_PC_FILES), _store(), PROJECT_ROOT, weights=USER_PC_CHOICES)
            target = local.target(QWEN)
            self.assertEqual(target.reason, None)
            self.assertEqual(target.upstream.url, URL)
            self.assertEqual((target.workflow_name, target.entry.node_id, target.entry.class_type), ("qwen_image_auto_api.json", "router", "QwenImageRouter"))
            wf = target.workflow
            self.assertEqual(wf["unet"]["inputs"]["unet_name"], "qwen-image-2.1-UC-int8_convrot.safetensors")  # the file the user chose
            self.assertEqual(wf["clip"]["inputs"]["clip_name"], "qwen3vl_8b_int8_convrot.safetensors")
            self.assertEqual(wf["vae"]["inputs"]["vae_name"], "qwen_image_2.1_vae_bf16.safetensors")
            self.assertNotIn("pe_t2i_clip", wf)  # no enhancer file and no SeedVR2 file: those loaders and what hangs on them are gone
            self.assertNotIn("up_unet", wf)
            self.assertEqual({w.role for w in workflow_weights(wf)}, {"clip", "vae", "unet_gguf"})
            self.assertEqual(
                set(target.unavailable),
                {"pe_t2i", "pe_i2i", "upscale_unet", "upscale_vae"},
            )
            self.assertEqual(target.unavailable["upscale_unet"], "4K 放大模型需要 seedvr2_3b_int8_convrot.safetensors")

            # choosing the official enhancer files brings the enhancer back
            chosen = {QWEN: {**USER_PC_CHOICES[QWEN], "pe_t2i": "qwen3.5_9b_qwen_image_2.1_pe_t2i.int8_convrot.safetensors", "pe_i2i": "qwen3.5_9b_qwen_image_2.1_pe_i2i.int8_convrot.safetensors"}}
            (Path(td) / "pe").mkdir()
            with_pe = connect(Path(td) / "pe", LocalPc(USER_PC_FILES), _store(), PROJECT_ROOT, weights=chosen)
            wf2 = with_pe.target(QWEN).workflow
            self.assertEqual(wf2["pe_t2i_clip"]["inputs"]["clip_name"], "qwen3.5_9b_qwen_image_2.1_pe_t2i.int8_convrot.safetensors")
            self.assertIn("pe_pick", wf2)
            self.assertEqual(set(with_pe.target(QWEN).unavailable), {"upscale_unet", "upscale_vae"})

    def test_a_pc_with_every_file_runs_the_bundled_workflow_unchanged(self) -> None:
        files = {"diffusion_models": ["qwen-image-2.1-UC-BF16.safetensors", "seedvr2_3b_int8_convrot.safetensors"],
                 "text_encoders": ["qwen3vl_8b_bf16.safetensors", "Qwen-Image-2.1-PE-T2I-Heretic-ARA-int8_convrot.safetensors", "Qwen-Image-2.1-PE-I2I-Heretic-ARA-int8_convrot.safetensors"],
                 "vae": ["qwen_image_2.1_vae_bf16.safetensors", "seedvr2_ema_vae_fp16.safetensors"]}
        with tempfile.TemporaryDirectory() as td:
            local = connect(Path(td), LocalPc(files), _store(), PROJECT_ROOT)
            target = local.target(QWEN)
            self.assertEqual((target.reason, dict(target.unavailable)), (None, {}))
            self.assertEqual(target.workflow, build_qwen_image_workflow.build())
            self.assertTrue(all(w.current == w.expected for w in _model(local).weights))

    def test_a_target_says_why_it_is_not_there(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            off = LocalComfy(store=JsonStore(Path(td) / "a.json"), catalog_store=_store(), project_root=PROJECT_ROOT, runtime=PcRuntime())
            off.load()
            with self.assertRaises(ApiError) as ctx:
                off.target(QWEN)
            self.assertEqual((ctx.exception.code, ctx.exception.message), (ErrorCode.not_offered, "本机 ComfyUI 未启用"))
            local = connect(Path(td), LocalPc(USER_PC_FILES, reachable=False), _store(), PROJECT_ROOT)
            target = local.target(QWEN)  # enabled but not answering: no upstream, and the reason
            self.assertIsNone(target.upstream)
            self.assertIn("无法连接", target.reason)
            for model_id in ("qwen3-8b-fp8", "nope"):
                with self.assertRaises(ApiError) as ctx:
                    local.target(model_id)
                self.assertEqual(ctx.exception.code, ErrorCode.not_found)


class _Hold:
    """A PC whose answers to the queue hang, once `on`, until their address is let go."""

    def __init__(self, pc: LocalPc) -> None:
        self.pc = pc
        self.on = False
        self.asked: dict[str, threading.Event] = {}  # address -> a look at it is hanging
        self.release: dict[str, threading.Event] = {}  # address -> its looks may answer
        self.ended: set[str] = set()  # addresses whose hanging look has answered

    @staticmethod
    def event(table: dict[str, threading.Event], url: str) -> threading.Event:
        return table.setdefault(url, threading.Event())

    def queue_counts(self, upstream, *, timeout):
        if self.on:
            # the event that lets it go exists before the look says it is hanging, so a test that saw it hang
            # always finds that event to set
            release = self.event(self.release, upstream.url)
            self.event(self.asked, upstream.url).set()
            try:
                if not release.wait(timeout=30):
                    raise AssertionError(f"the look at {upstream.url} was never let go")
            finally:
                self.ended.add(upstream.url)
        return self.pc.queue_counts(upstream, timeout=timeout)

    def let_go(self) -> None:
        """Let every hanging look answer, and no later look hang."""
        self.on = False
        for event in list(self.release.values()):
            event.set()


class TestTheLook(unittest.TestCase):
    def _local(self, td: str, pc: LocalPc, clock: list[float]) -> LocalComfy:
        local = LocalComfy(
            store=JsonStore(Path(td) / "local_comfy.json"), catalog_store=_store(), project_root=PROJECT_ROOT, runtime=PcRuntime(),
            queue_fn=pc.queue_counts, stats_fn=pc.system_stats, info_fn=pc.object_info, clock_fn=lambda: clock[0],
        )
        local.save(LocalComfyRequest(enabled=True, url=URL))
        return local

    def test_the_queue_and_the_device_are_asked_each_time_and_the_nodes_when_due(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            clock = [100.0]
            pc = LocalPc(USER_PC_FILES, queue=(1, 0))
            local = self._local(td, pc, clock)
            self.assertEqual(local.view().status, "connected")
            first = list(pc.calls)
            self.assertEqual(first[:2], ["/queue", "/system_stats"])
            classes = {c.removeprefix("/object_info/") for c in first if c.startswith("/object_info/")}
            # the entry nodes of the bundled workflows and every loader class their marks name; nothing else
            self.assertEqual(classes, {"QwenImageRouter", "H3AutoRouter", "UNETLoader", "CLIPLoader", "VAELoader", "LoraLoaderModelOnly", "LoadDA3Model", "ModelPatchLoader", "LatentUpscaleModelLoader"})

            pc.calls.clear()
            pc.queue = (0, 3)
            clock[0] += 10
            local.probe()  # 10 s later: the queue and the device, not the nodes
            self.assertEqual(pc.calls, ["/queue", "/system_stats"])
            self.assertEqual((local.view().running, local.view().pending), (0, 3))
            pc.calls.clear()
            clock[0] += 25
            local.probe()  # 35 s after the nodes were read: the nodes again
            self.assertEqual(pc.calls[:2], ["/queue", "/system_stats"])
            self.assertGreater(len(pc.calls), 2)

    def test_it_is_unreachable_with_the_reason_and_read_again_when_it_comes_back(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            clock = [0.0]
            pc = LocalPc(USER_PC_FILES)
            local = self._local(td, pc, clock)
            pc.reachable = False
            clock[0] += 3
            local.probe()
            view = local.view()
            self.assertEqual((view.status, view.running, view.gpu), ("unreachable", None, None))
            self.assertEqual(view.reason, "无法连接 http://127.0.0.1:8188：实例不可达（GET /queue）：[Errno 111] Connection refused")
            self.assertEqual(_model(local).generate.reason, view.reason)  # the models say the same
            pc.reachable = True
            pc.files["vae"] = []  # it came back with another set of files
            pc.calls.clear()
            clock[0] += 3
            local.probe()
            self.assertEqual(pc.calls[:2], ["/queue", "/system_stats"])  # read again at once, not 30 s later
            self.assertEqual(local.view().status, "connected")
            self.assertIsNone(_rows(local)["vae"].current)
            self.assertIn("缺少权重", _model(local).generate.reason)
            # a call that fails after the queue answered is not "connected" either
            pc.object_info = mock.Mock(side_effect=ComfyApiError("实例 5 秒内未应答（GET /object_info/UNETLoader）"))  # type: ignore[method-assign]
            local = LocalComfy(store=JsonStore(Path(td) / "b.json"), catalog_store=_store(), project_root=PROJECT_ROOT, runtime=PcRuntime(), queue_fn=pc.queue_counts, stats_fn=pc.system_stats, info_fn=pc.object_info)
            local.save(LocalComfyRequest(enabled=True, url=URL))
            self.assertEqual((local.view().status, "未应答" in local.view().reason), ("unreachable", True))

    def test_saving_looks_at_once_and_a_disabled_connection_asks_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            clock = [0.0]
            pc = LocalPc(USER_PC_FILES)
            local = self._local(td, pc, clock)
            pc.calls.clear()
            same = local.save(LocalComfyRequest(enabled=True, url=URL))  # settings saved: the device and nodes are read, whatever the clock says
            self.assertEqual(same.status, "connected")
            self.assertEqual(pc.calls[:2], ["/queue", "/system_stats"])
            pc.calls.clear()
            off = local.save(LocalComfyRequest(enabled=False, url=URL))
            self.assertEqual((off.status, off.models, off.gpu, off.running), ("disabled", [], None, None))
            local.probe()
            self.assertEqual(pc.calls, [])  # nothing is asked while it is off
            on = local.save(LocalComfyRequest(enabled=True, url="http://127.0.0.1:8199"))  # another address: read again
            self.assertEqual((on.status, on.url), ("connected", "http://127.0.0.1:8199"))

    def test_the_test_asks_the_address_and_stores_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pc = LocalPc(USER_PC_FILES)
            local = LocalComfy(store=JsonStore(Path(td) / "local_comfy.json"), catalog_store=_store(), project_root=PROJECT_ROOT, runtime=PcRuntime(), queue_fn=pc.queue_counts, stats_fn=pc.system_stats, info_fn=pc.object_info)
            ok = local.test("http://192.168.1.20:8188")
            self.assertEqual((ok.ok, ok.reason, ok.gpu, ok.vram_gib), (True, None, RTX_3090.name, 24.0))
            pc.reachable = False
            down = local.test(URL)
            self.assertEqual((down.ok, down.gpu, down.vram_gib), (False, None, None))
            self.assertIn("无法连接 http://127.0.0.1:8188", down.reason)
            with self.assertRaises(ApiError) as ctx:
                local.test("http://8.8.8.8:8188")
            self.assertEqual(ctx.exception.code, ErrorCode.invalid_request)
            self.assertFalse((Path(td) / "local_comfy.json").exists())
            self.assertEqual(local.view().status, "disabled")

    def _held(self, td: str, hold: _Hold) -> tuple[LocalComfy, threading.Thread]:
        """A LocalComfy connected to `hold`'s PC at URL, and a look at it that is hanging now."""
        local = LocalComfy(store=JsonStore(Path(td) / "local_comfy.json"), catalog_store=_store(), project_root=PROJECT_ROOT, runtime=PcRuntime(), queue_fn=hold.queue_counts, stats_fn=hold.pc.system_stats, info_fn=hold.pc.object_info)
        local.save(LocalComfyRequest(enabled=True, url=URL, weights=USER_PC_CHOICES))
        hold.on = True
        look = threading.Thread(target=local.probe, daemon=True)
        look.start()
        self.addCleanup(look.join, 30)
        self.addCleanup(hold.let_go)
        self.assertTrue(hold.event(hold.asked, URL).wait(timeout=30))
        return local, look

    def test_a_look_that_hangs_never_holds_the_state_back(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            hold = _Hold(LocalPc(USER_PC_FILES, queue=(1, 2)))
            local, _look = self._held(td, hold)
            # while the ComfyUI does not answer, the view and the target answer at once with the previous look
            view = local.view()
            self.assertEqual((view.status, view.running, view.pending, _model(local).generate.allowed), ("connected", 1, 2, True))
            self.assertEqual(local.target(QWEN).upstream.url, URL)
            self.assertEqual(hold.ended, set())  # the look was still hanging the whole time

    def test_a_look_at_the_previous_address_is_never_shown_for_the_new_one(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            hold = _Hold(LocalPc(USER_PC_FILES, queue=(1, 2)))
            local, look = self._held(td, hold)
            # the settings change to another address while the look at the old one runs; then that look ends
            JsonStore(Path(td) / "local_comfy.json").write({"enabled": True, "url": "http://127.0.0.1:8199", "weights": USER_PC_CHOICES})
            local.load()
            hold.event(hold.release, URL).set()
            look.join(timeout=30)
            self.assertFalse(look.is_alive())  # the old look ended, and stored what it saw
            view = local.view()
            self.assertEqual((view.url, view.status, view.reason, view.running, view.gpu), ("http://127.0.0.1:8199", "connecting", None, None, None))
            self.assertEqual({m.generate.reason for m in view.models}, {local_comfy.CONNECTING})  # no files of the old address
            self.assertEqual(_model(local).weights, [])
            target = local.target(QWEN)
            self.assertEqual((target.upstream, target.reason), (None, local_comfy.CONNECTING))
            hold.event(hold.release, "http://127.0.0.1:8199").set()
            local.probe()  # its own look
            self.assertEqual((local.view().status, local.target(QWEN).upstream.url), ("connected", "http://127.0.0.1:8199"))

    def test_the_background_loop_keeps_looking_until_it_is_stopped(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            looked = threading.Event()
            counts = {"n": 0}
            pc = LocalPc(USER_PC_FILES)

            def queue(upstream, *, timeout):
                counts["n"] += 1
                if counts["n"] >= 3:
                    looked.set()
                return pc.queue_counts(upstream, timeout=timeout)

            local = LocalComfy(store=JsonStore(Path(td) / "local_comfy.json"), catalog_store=_store(), project_root=PROJECT_ROOT, runtime=PcRuntime(), queue_fn=queue, stats_fn=pc.system_stats, info_fn=pc.object_info)
            local.save(LocalComfyRequest(enabled=True, url=URL))
            with mock.patch.object(local_comfy, "QUEUE_INTERVAL_S", 0.01):
                local.start()
                local.start()  # a second start does not start a second loop
                self.assertTrue(looked.wait(timeout=5), "the loop did not look again")
            local.stop()
            stopped_at = counts["n"]
            self.assertEqual(local.view().status, "connected")
            self.assertEqual(counts["n"], stopped_at)  # stopped: no more looks


if __name__ == "__main__":
    unittest.main()


class TestTheProjectsRuntime(unittest.TestCase):
    def _local(self, td: str, pc: LocalPc, runtime: PcRuntime, url: str = URL, *, enabled: bool = True) -> LocalComfy:
        """Saved with these settings from the default (off): saving them on starts a runtime the page may start."""
        return connect(Path(td), pc, _store(), PROJECT_ROOT, weights=USER_PC_CHOICES, url=url, enabled=enabled, runtime=runtime)

    def _on(self, td: str, pc: LocalPc, runtime: PcRuntime, url: str = URL) -> LocalComfy:
        """On since the manager started (nothing saved): the runtime is as `runtime` has it."""
        return restarted(Path(td), pc, _store(), PROJECT_ROOT, weights=USER_PC_CHOICES, url=url, runtime=runtime)

    def _stored_enabled(self, td: str) -> bool:
        return json.loads((Path(td) / "local_comfy.json").read_text(encoding="utf-8"))["enabled"]

    def test_what_the_connection_and_the_runtime_say_in_each_case(self) -> None:
        stopped = local_comfy.STOPPED
        cases = [
            # (what answers at the address, the runtime: set up / its port, the address) -> status, controls, the reason
            (True, (True, 8188), URL, "connected", True, None),
            (False, (True, None), URL, "stopped", True, None),
            (False, (True, 8188), URL, "connecting", True, None),
            (False, (False, None), URL, "unreachable", False, local_comfy.NOT_SET_UP),
            (False, (True, None), "http://192.168.1.20:8188", "unreachable", False, local_comfy.NOT_THIS_PC.format(url="http://192.168.1.20:8188")),
            (False, (True, 8190), URL, "unreachable", False, local_comfy.OTHER_PORT.format(port=8190, pid=4242, url=URL)),
            (True, (True, None), URL, "connected", False, local_comfy.OTHER_COMFY.format(url=URL)),
        ]
        for answers, (available, port), url, status, controls, reason in cases:
            with self.subTest(status=status, reason=reason), tempfile.TemporaryDirectory() as td:
                pc = LocalPc(USER_PC_FILES, reachable=answers)
                local = self._on(td, pc, PcRuntime(pc, available=available, port=port), url)
                view = local.view()
                self.assertEqual((view.status, view.runtime.controls, view.runtime.reason), (status, controls, reason))
                self.assertEqual((view.runtime.running, view.runtime.pid), (port is not None, 4242 if port is not None else None))
                if status == "stopped":  # the models say so too
                    self.assertEqual((view.reason, _model(local).generate.reason), (stopped, stopped))
                if status == "connecting":
                    self.assertEqual(view.reason, local_comfy.STARTING.format(pid=4242))
        with tempfile.TemporaryDirectory() as td:  # off: the runtime is still seen, and may be stopped
            view = self._local(td, LocalPc(USER_PC_FILES), PcRuntime(available=True, port=8188), enabled=False).view()
            self.assertEqual((view.status, view.runtime.controls, view.runtime.running), ("disabled", True, True))
            runtime = PcRuntime(available=True)
            runtime.ps_error = "无法运行 ps 列出进程：[Errno 2] No such file or directory: 'ps'"
            view = self._on(td, LocalPc(USER_PC_FILES, reachable=False), runtime).view()
            self.assertEqual((view.status, view.runtime.controls), ("unreachable", False))
            self.assertIn("无法读取本机进程列表", view.runtime.reason)

    def test_a_start_runs_it_on_the_addresss_port_and_the_look_follows_it(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pc = LocalPc(USER_PC_FILES, reachable=False)
            runtime = PcRuntime(pc, available=True)
            local = self._on(td, pc, runtime, "http://localhost:8189")
            runtime.taken.add(8189)  # something else listens there
            with self.assertRaisesRegex(ApiError, "127.0.0.1:8189 已被另一个程序占用") as ctx:
                local.start_runtime()
            self.assertEqual((ctx.exception.code, runtime.spawned), (ErrorCode.not_offered, []))
            runtime.taken.clear()
            runtime.spawn_error = "启动脚本已退出（退出码 1）"
            with self.assertRaises(ApiError) as ctx:
                local.start_runtime()
            self.assertEqual((ctx.exception.code, ctx.exception.message), (ErrorCode.internal, "本机 ComfyUI 没有启动：启动脚本已退出（退出码 1）"))
            runtime.spawn_error = None
            view = local.start_runtime()
            self.assertEqual((runtime.spawned, view.status, view.runtime.running, view.runtime.pid), ([8189], "connecting", True, 5151))
            with self.assertRaisesRegex(ApiError, r"已在运行（pid 5151）"):
                local.start_runtime()
            pc.reachable = True  # it has loaded
            local.probe()
            self.assertEqual(local.view().status, "connected")

    def test_a_stop_ends_it_and_the_connection_says_it_is_stopped(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pc = LocalPc(USER_PC_FILES)
            runtime = PcRuntime(pc, available=True, port=8188)
            local = self._local(td, pc, runtime)
            runtime.stuck = True
            with self.assertRaisesRegex(ApiError, r"pid 4242.*仍在运行") as ctx:
                local.stop_runtime()
            self.assertEqual(ctx.exception.code, ErrorCode.internal)
            runtime.stuck = False
            view = local.stop_runtime()
            self.assertEqual((runtime.ended, view.status, view.reason, view.runtime.running), (2, "stopped", local_comfy.STOPPED, False))
            with self.assertRaisesRegex(ApiError, "没有在运行"):
                local.stop_runtime()
            # a ComfyUI the page does not control is never stopped
            other = self._local(td, LocalPc(USER_PC_FILES), PcRuntime(available=True), "http://192.168.1.20:8188")
            with self.assertRaises(ApiError) as ctx:
                other.stop_runtime()
            self.assertEqual((ctx.exception.code, ctx.exception.message), (ErrorCode.not_offered, local_comfy.NOT_THIS_PC.format(url="http://192.168.1.20:8188")))

    def test_switching_the_connection_off_stops_the_runtime_and_on_starts_it(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pc = LocalPc(USER_PC_FILES, queue=(1, 2))
            runtime = PcRuntime(pc, available=True, port=8188)
            local = self._local(td, pc, runtime)  # switched on while it runs: nothing to start
            off = local.save(LocalComfyRequest(enabled=False, url=URL))
            self.assertEqual((runtime.ended, off.enabled, off.status, off.reason, off.runtime.running), (1, False, "disabled", None, False))
            on = local.save(LocalComfyRequest(enabled=True, url=URL))
            self.assertEqual((runtime.spawned, on.status, on.reason, on.runtime.pid), ([8188], "connecting", local_comfy.STARTING.format(pid=5151), 5151))
            local.stop_runtime()
            again = local.save(LocalComfyRequest(enabled=True, url=URL))  # a save that leaves it on starts nothing
            self.assertEqual((runtime.spawned, runtime.ended, again.status), ([8188], 2, "stopped"))

    def test_a_comfyui_the_page_does_not_control_is_never_started_or_stopped_by_the_switch(self) -> None:
        for answers, url, port, reason in (
            (False, "http://192.168.1.20:8188", None, local_comfy.NOT_THIS_PC.format(url="http://192.168.1.20:8188")),
            (True, URL, None, local_comfy.OTHER_COMFY.format(url=URL)),  # the user's own ComfyUI answers there
            (True, URL, 8190, local_comfy.OTHER_PORT.format(port=8190, pid=4242, url=URL)),
        ):
            with self.subTest(reason=reason), tempfile.TemporaryDirectory() as td:
                pc = LocalPc(USER_PC_FILES, reachable=answers)
                runtime = PcRuntime(pc, available=True, port=port)
                local = self._local(td, pc, runtime, url)  # switched on
                on = local.view()
                self.assertEqual((on.enabled, on.runtime.controls, on.runtime.reason), (True, False, reason))
                off = local.save(LocalComfyRequest(enabled=False, url=url))
                self.assertEqual((runtime.spawned, runtime.ended, off.enabled, off.reason, off.runtime.running), ([], 0, False, None, port is not None))

    def test_a_start_or_stop_that_fails_keeps_the_switch_and_says_why(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pc = LocalPc(USER_PC_FILES)
            runtime = PcRuntime(pc, available=True, port=8188)
            local = self._local(td, pc, runtime)
            runtime.stuck = True
            off = local.save(LocalComfyRequest(enabled=False, url=URL))
            self.assertEqual((off.enabled, off.status, off.runtime.running, self._stored_enabled(td)), (False, "disabled", True, False))
            self.assertEqual(off.reason, "本机 ComfyUI（pid 4242）在 SIGTERM 与 SIGKILL 之后仍在运行")
            runtime.process, pc.reachable = None, False  # it ended later
            runtime.spawn_error = "启动脚本已退出（退出码 1）"
            on = local.save(LocalComfyRequest(enabled=True, url=URL))
            self.assertEqual((on.enabled, on.status, on.runtime.running, self._stored_enabled(td)), (True, "stopped", False, True))
            self.assertEqual(on.reason, "本机 ComfyUI 没有启动：启动脚本已退出（退出码 1）")

    def test_its_memory_is_freed_while_it_answers(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pc = LocalPc(USER_PC_FILES)
            local = self._local(td, pc, PcRuntime(pc))
            pc.calls.clear()
            local.free()
            self.assertEqual(pc.calls, ["/free"])
            pc.free_memory = mock.Mock(side_effect=ComfyApiError("POST /free 返回 HTTP 500：boom"))  # type: ignore[method-assign]
            local = self._local(td, pc, PcRuntime(pc))
            with self.assertRaises(ApiError) as ctx:
                local.free()
            self.assertEqual(ctx.exception.code, ErrorCode.upstream)
            pc.reachable = False
            local.probe()
            with self.assertRaises(ApiError) as ctx:
                local.free()
            self.assertEqual(ctx.exception.code, ErrorCode.not_offered)


def _figures(view):
    return (view.gpu, view.vram_gib, view.vram_used_gib, view.comfy_vram_gib, view.vram_source)


class TestTheGpuMemory(unittest.TestCase):
    # PcGpu: the desktop holds 1024 MiB (1.0), the runtime 10957 MiB (10.7) while it runs, of 24576 MiB (24)
    CARD = ("NVIDIA GeForce RTX 3090", 24.0)

    def test_this_pcs_card_with_what_the_runtime_holds_of_it_and_freed_once_it_is_stopped(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pc = LocalPc(USER_PC_FILES)
            runtime = PcRuntime(pc, available=True, port=8188, gpu=PcGpu())
            local = connect(Path(td), pc, _store(), PROJECT_ROOT, runtime=runtime)  # on, the runtime running as pid 4242
            self.assertEqual(_figures(local.view()), (*self.CARD, 11.7, 10.7, "nvidia-smi"))  # the desktop's share is not its
            self.assertEqual(_figures(local.stop_runtime()), (*self.CARD, 1.0, None, "nvidia-smi"))  # freed, nothing answering
            off = local.save(LocalComfyRequest(enabled=False, url=URL))
            local.probe()  # a look while off reads the card too
            self.assertEqual((off.status, _figures(off), _figures(local.view())), ("disabled", (*self.CARD, 1.0, None, "nvidia-smi"), _figures(off)))
            on = local.save(LocalComfyRequest(enabled=True, url=URL))  # started again: a process of another pid
            self.assertEqual((on.runtime.pid, _figures(on)), (5151, (*self.CARD, 11.7, 10.7, "nvidia-smi")))

    def test_off_this_pc_or_without_a_reading_the_comfyuis_own_device_or_nothing(self) -> None:
        lan = "http://192.168.1.20:8188"
        own = (RTX_3090.name, 24.0, 11.0, None, "comfyui")  # 24 GiB, 13 free, as the ComfyUI reports its device
        none = (None, None, None, None, None)
        cases = [
            # (the address, it answers, this PC's card has a reading) -> the figures
            (URL, True, False, own),  # no nvidia-smi (macOS): what the ComfyUI says
            (URL, False, False, none),
            (lan, True, True, own),  # another machine: never this PC's card
            (lan, False, True, none),
        ]
        for url, answers, card, figures in cases:
            with self.subTest(url=url, answers=answers, card=card), tempfile.TemporaryDirectory() as td:
                pc = LocalPc(USER_PC_FILES, reachable=answers)
                local = connect(Path(td), pc, _store(), PROJECT_ROOT, url=url, runtime=PcRuntime(pc, available=True, gpu=PcGpu() if card else None))
                self.assertEqual(_figures(local.view()), figures)
