"""Isolated unit tests for the H3 entry node (colab_routers), its routing logic, and the built workflow."""

from __future__ import annotations

import base64
import sys
import tempfile
import unittest
from pathlib import Path

from comfy_assets.custom_nodes import colab_routers
from comfy_assets.custom_nodes.colab_routers import h3 as r
from comfy_assets.custom_nodes.colab_routers import media, nodes_h3
from comfy_assets.workflows import build_h3_workflow
from comfy_assets.workflows.catalog_weights import weight_names
from comfy_assets.workflows.workflow_format import find_entry, stages

WORKFLOW_JSON_PATH = (
    Path(__file__).resolve().parents[2] / "comfy_assets" / "workflows" / "h3_auto_api.json"
)


class _FakeTensor:
    """Minimal tensor stand-in supporting `.shape` and frame slicing without torch."""

    def __init__(self, shape: tuple[int, ...], tag: str = "raw") -> None:
        self.shape = shape
        self.tag = tag

    def __getitem__(self, item):
        if isinstance(item, slice):
            n = len(range(*item.indices(self.shape[0])))
            return _FakeTensor((n,) + self.shape[1:], tag=self.tag)
        raise TypeError(f"unsupported slice: {item!r}")


def _base_req(**kw):
    req = {
        "prompt": "a cat",
        "mode": "auto",
        "images": "",
        "ref_videos": "",
        "ref_audios": "",
        "control_video": "",
        "control_type": "depth",
        "control_strength": 1.0,
        "seconds": 0.0,
        "aspect_ratio": "auto",
        "ref_image_size": "match",
        "megapixels": 1.04,
        "upscale": 1.0,
        "turbo": True,
        "sparse_attn": True,
        "fast_decode": True,
        "steps": 0,
        "shift": 0.0,
        "seed": 7,
    }
    req.update(kw)
    return req


class TestH3Router(unittest.TestCase):
    def test_decide_mode_matrix_and_rejections(self) -> None:
        cases = [
            ("auto", "a cat", 0, 0, 0, "t2v"),
            ("auto", "a cat", 1, 0, 0, "i2v"),
            ("auto", "a cat", 2, 0, 0, "flf2v"),
            ("auto", "a cat", 3, 0, 0, "r2v"),
            ("auto", "<Picture 1> walks", 1, 0, 0, "r2v"),
            ("auto", "图1里的人物，参考其服装", 2, 0, 0, "r2v"),
            ("auto", "@图1 跳舞", 1, 0, 0, "r2v"),
            ("auto", "a cat", 0, 1, 0, "r2v"),
            ("auto", "a cat", 1, 0, 1, "r2v"),
            ("t2v", "a cat", 2, 0, 0, "t2v"),
            ("r2v", "a cat", 1, 0, 0, "r2v"),
            ("i2v", "a cat", 3, 0, 0, "i2v"),
        ]
        for mode, prompt, ni, nv, na, expected in cases:
            self.assertEqual(r.decide_mode(mode, prompt, ni, nv, na), expected)
        for bad_mode, ni in (("i2v", 0), ("flf2v", 1), ("bogus", 0)):
            with self.assertRaises(media.RouterError):
                r.decide_mode(bad_mode, "", ni, 0, 0)

    def test_canvas_size_and_plan_canvas_grid_and_caps(self) -> None:
        size_cases = [
            (16 / 9, 1.04, (1344, 768)),
            (9 / 16, 1.04, (768, 1344)),
            (1.0, 1.04, (768, 768)),
            (16 / 9, 0.4, (864, 480)),
            (16 / 9, 0.25, (672, 384)),
            (21 / 9, 1.04, (1536, 672)),
            (4 / 3, 1.04, (1024, 768)),
        ]
        for ratio, mp, expected in size_cases:
            w, h = r.canvas_size(ratio, mp)
            self.assertEqual((w, h), expected)
            self.assertEqual(w % 32, 0)
            self.assertEqual(h % 32, 0)
            self.assertLessEqual(w * h, r.MAX_PIXELS)

        plan_cases = [
            (16 / 9, 1.04, 1.0, (1344, 768), (1344, 768)),
            (16 / 9, 1.04, 2.0, (960, 544), (1920, 1088)),
            (9 / 16, 1.04, 2.0, (544, 960), (1088, 1920)),
            (16 / 9, 1.04, 1.5, (1312, 736), (1920, 1088)),
            (16 / 9, 0.4, 2.0, (864, 480), (1728, 960)),
            (1.0, 1.04, 2.0, (736, 736), (1440, 1440)),
        ]
        for ratio, mp, factor, base, final in plan_cases:
            b, f = r.plan_canvas(ratio, mp, factor)
            self.assertEqual((b, f), (base, final))
            self.assertLessEqual(f[0] * f[1], r.MAX_UPSCALED_PIXELS)
        for bad_factor in (0.5, 2.5):
            with self.assertRaises(media.RouterError):
                r.plan_canvas(16 / 9, 1.04, bad_factor)

    def test_frame_count_snaps_to_17k_plus_5(self) -> None:
        cases = [
            (5, 0, 124),
            (15, 0, 362),
            (2, 0, 124),
            (0, 0, 124),
            (0, 168, 158),
            (0, 72, 124),
            (0, 900, 362),
            (8, 168, 192),
        ]
        for sec, ctrl, expected in cases:
            n = r.frame_count(sec, ctrl)
            self.assertEqual(n, expected)
            self.assertEqual(n % 17, 5)

    def test_sampling_plan_decision18_turbo_and_full(self) -> None:
        self.assertEqual(r.sampling_plan("fl2va", True), (8, 12.0, 1.0, "euler"))
        self.assertEqual(r.sampling_plan("ref2va", True), (8, 12.0, 1.0, "euler"))
        self.assertEqual(r.sampling_plan("fl2va", False), (20, 12.0, 0.0, "res_multistep"))
        self.assertEqual(r.sampling_plan("ref2va", False), (20, 12.0, 0.0, "res_multistep"))
        self.assertEqual(
            r.sampling_plan("ref2va", True, steps_override=6, shift_override=9.5),
            (6, 9.5, 1.0, "euler"),
        )

    def test_split_specs_json_lines_and_commas(self) -> None:
        self.assertEqual(media.split_specs(""), [])
        self.assertEqual(media.split_specs("a.png\n\n h3/b.png \n"), ["a.png", "h3/b.png"])
        self.assertEqual(
            media.split_specs("https://cdn.x/w_500,h_300/a.jpg\nshot 1, take 2.png"),
            ["https://cdn.x/w_500,h_300/a.jpg", "shot 1, take 2.png"],
        )
        self.assertEqual(media.split_specs('["a.png", "h3/b.png"]'), ["a.png", "h3/b.png"])
        uri = "data:image/png;base64,AAAA"
        self.assertEqual(media.split_specs(uri + "\nx.png"), [uri, "x.png"])
        with self.assertRaises(media.RouterError):
            media.split_specs("[bad json")
        # What programs write (join_specs) reads back unchanged for any name.
        for names in ([], ["[draft].png"], ["[a].png", "b\nc.png", " x, y.png"[1:]], ["https://cdn.x/w_500,h_300/a.jpg"]):
            self.assertEqual(media.split_specs(media.join_specs(names)), names)
        with self.assertRaises(media.RouterError):
            media.join_specs([""])

    def test_media_resolver_paths_ssrf_toggle_and_data_uri(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "h3").mkdir()
            sq = root / "h3" / "sq.jpg"
            sq.write_bytes(b"img")
            res = media.MediaResolver(root)

            self.assertEqual(res.resolve("h3/sq.jpg"), str(sq.resolve()))
            for bad in ("../etc/passwd", "/etc/passwd", "h3/../../x"):
                with self.assertRaises(media.RouterError):
                    res.resolve(bad)
            with self.assertRaisesRegex(media.RouterError, "not found"):
                res.resolve("missing.png")

            for url in (
                "http://127.0.0.1/x.png",
                "http://localhost:8188/view",
                "http://169.254.169.254/computeMetadata/v1/",
                "http://10.0.0.1/a.png",
                "http://[::1]/a.png",
            ):
                with self.assertRaises(media.RouterError):
                    res.resolve(url)

            with self.assertRaisesRegex(media.RouterError, "disabled"):
                media.MediaResolver(root, allow_urls=False).resolve("https://example.com/a.png")

            payload = b"\x89PNG\r\n\x1a\nfake"
            uri = "data:image/png;base64," + base64.b64encode(payload).decode("ascii")
            cached = Path(res.resolve(uri))
            self.assertTrue(cached.is_file())
            self.assertEqual(cached.read_bytes(), payload)

    def test_route_t2v_and_mock_media_branches_with_toggles(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for name in ("portrait.png", "land.png", "clay.mp4", "short.mp4", "voice.wav", "silent.mp4"):
                (root / name).write_bytes(b"x")
            res = media.MediaResolver(root)

            def fake_img(path: str) -> _FakeTensor:
                if path.endswith("portrait.png"):
                    return _FakeTensor((1, 1920, 1080, 3))
                return _FakeTensor((1, 900, 1600, 3))

            def fake_vid(path: str, max_frames: int = r.MAX_FRAMES) -> _FakeTensor:
                if path.endswith("short.mp4"):
                    return _FakeTensor((min(72, max_frames), 360, 640, 3))
                return _FakeTensor((min(168, max_frames), 756, 1344, 3))

            def fake_aud(path: str, max_seconds: float = 15.0):
                if path.endswith("silent.mp4"):
                    return None
                return {"waveform": _FakeTensor((1, 2, int(max_seconds * 48000))), "sample_rate": 48000}

            # Default t2v with Decision #18 toggles ON
            out = r.route(_base_req(), res)
            self.assertEqual((out["mode"], out["use_ref"], out["use_control"]), ("t2v", False, False))
            self.assertEqual((out["width"], out["height"], out["length"]), (1344, 768, 124))
            self.assertEqual((out["steps"], out["shift"], out["lora_strength"], out["sampler"]), (8, 12.0, 1.0, "euler"))
            self.assertEqual((out["use_turbo"], out["use_sparse_attn"], out["use_fast_decode"]), (True, True, True))
            self.assertTrue(out["info"]["sparse_attn"] and out["info"]["fast_decode"])
            self.assertEqual(out["info"]["sampler"], "euler")

            # Disable all speedups -> 20 steps res_multistep, sparse/fast off
            off = r.route(_base_req(turbo=False, sparse_attn=False, fast_decode=False), res)
            self.assertEqual((off["steps"], off["shift"], off["lora_strength"], off["sampler"]), (20, 12.0, 0.0, "res_multistep"))
            self.assertEqual((off["use_turbo"], off["use_sparse_attn"], off["use_fast_decode"]), (False, False, False))

            # i2v + upscale=2.0 inherits portrait aspect
            up = r.route(_base_req(images="portrait.png", upscale=2.0), res, image_loader=fake_img)
            self.assertEqual((up["mode"], up["use_upscale"]), ("i2v", True))
            self.assertEqual((up["width"], up["height"], up["up_width"], up["up_height"]), (544, 960, 1088, 1920))
            self.assertEqual(up["filename_prefix"], "H3/i2v_up")

            # r2v with short video snapped to 17k+5 (56) and audio trimmed
            r2v = r.route(
                _base_req(prompt="<Picture 1> sings", images="portrait.png", ref_videos="short.mp4", ref_audios="voice.wav", seed=-1),
                res,
                rng_seed=99,
                image_loader=fake_img,
                video_loader=fake_vid,
                audio_loader=fake_aud,
            )
            self.assertEqual((r2v["mode"], r2v["use_ref"], r2v["steps"], r2v["shift"], r2v["seed"]), ("r2v", True, 8, 12.0, 99))
            self.assertEqual(r2v["ref_videos"][0].shape[0], 56)

            # control video (depth, gray, canny)
            ctrl = r.route(
                _base_req(control_video="clay.mp4", control_type="gray"),
                res,
                video_loader=fake_vid,
                gray_fn=lambda t: _FakeTensor(t.shape, tag="gray"),
            )
            self.assertEqual((ctrl["use_control"], ctrl["ctrl_depth"], ctrl["length"]), (True, False, 158))
            self.assertEqual(ctrl["control_video"].shape[0], 158)
            self.assertEqual(ctrl["control_video"].tag, "gray")

            # The control video is a media list like the other media inputs (what clients and 生成 write).
            listed = r.route(_base_req(control_video=media.join_specs(["clay.mp4"])), res, video_loader=fake_vid)
            self.assertEqual(listed["control_video"].shape[0], ctrl["control_video"].shape[0])
            with self.assertRaisesRegex(media.RouterError, "at most 1 control video"):
                r.route(_base_req(control_video=media.join_specs(["clay.mp4", "short.mp4"])), res, video_loader=fake_vid)

            # error paths
            with self.assertRaises(media.RouterError):
                r.route(_base_req(images="\n".join(["portrait.png"] * 10)), res, image_loader=fake_img)
            with self.assertRaises(media.RouterError):
                r.route(_base_req(ref_audios="silent.mp4"), res, audio_loader=fake_aud)
            with self.assertRaises(media.RouterError):
                r.route(_base_req(aspect_ratio="5:4"), res)

    def test_h3_auto_router_schema_and_zero_heavy_deps_at_import(self) -> None:
        self.assertIs(colab_routers.NODE_CLASS_MAPPINGS["H3AutoRouter"], nodes_h3.H3AutoRouter)
        inputs = nodes_h3.H3AutoRouter.INPUT_TYPES()["required"]
        self.assertTrue(inputs["sparse_attn"][1]["default"])
        self.assertTrue(inputs["fast_decode"][1]["default"])
        for out_name in ("use_turbo", "use_sparse_attn", "use_fast_decode", "ref_image_size", "control_strength"):
            self.assertIn(out_name, nodes_h3.OUTPUT_INDEX)
        # Pure stdlib import guarantee in manager venv
        for heavy in ("torch", "av", "kornia", "folder_paths"):
            self.assertNotIn(heavy, sys.modules)

    def test_entry_node_definition_carries_every_form_need_in_chinese(self) -> None:
        inputs = nodes_h3.H3AutoRouter.INPUT_TYPES()["required"]
        # The two parameters that used to sit on other nodes, with the pinned node's options and range.
        self.assertEqual(inputs["ref_image_size"][0], ["match", "max"])
        self.assertEqual(inputs["ref_image_size"][1]["default"], "match")
        strength = inputs["control_strength"][1]
        self.assertEqual((strength["default"], strength["min"], strength["max"], strength["step"]), (1.0, 0.0, 10.0, 0.01))
        for name, (kind, opts) in inputs.items():
            with self.subTest(input=name):
                self.assertIn("default", opts)
                self.assertTrue(any("\u4e00" <= ch <= "\u9fff" for ch in opts["display_name"]) or opts["display_name"] == "Shift")
                self.assertTrue(any("\u4e00" <= ch <= "\u9fff" for ch in opts["tooltip"]))
                self.assertIsInstance(opts["advanced"], bool)
                if isinstance(kind, list):
                    labels = opts.get("colab_option_labels", {})
                    self.assertTrue(set(labels) <= set(kind))
        self.assertEqual(
            {n: o["colab_media"] for n, (_, o) in inputs.items() if "colab_media" in o},
            {
                "images": {"kind": "image", "max": 9, "tag": "<Picture {n}>"},
                "ref_videos": {"kind": "video", "max": 3},
                "ref_audios": {"kind": "audio", "max": 3},
                "control_video": {"kind": "video", "max": 1},
            },
        )
        self.assertEqual([n for n, (_, o) in inputs.items() if not o["advanced"]], ["prompt", "mode", "images", "seconds", "aspect_ratio"])
        self.assertEqual([n for n, (_, o) in inputs.items() if o.get("colab_seed")], ["seed"])  # the one param that is the generation seed
        self.assertEqual([n for n, (_, o) in inputs.items() if o.get("colab_steps")], ["steps"])  # its 0 = by branch and Turbo

    def test_route_outputs_the_two_moved_parameters_and_checks_them(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            res = media.MediaResolver(td)
            out = r.route(_base_req(ref_image_size="max", control_strength=0.6), res)
            self.assertEqual((out["ref_image_size"], out["control_strength"]), ("max", 0.6))
            with self.assertRaises(media.RouterError):
                r.route(_base_req(ref_image_size="huge"), res)
            with self.assertRaises(media.RouterError):
                r.route(_base_req(control_strength=10.5), res)

    def test_workflow_build_matches_json_and_enforces_decision18_wiring(self) -> None:
        # Byte for byte: the committed file is exactly what the builder renders.
        self.assertEqual(build_h3_workflow.render(), WORKFLOW_JSON_PATH.read_text(encoding="utf-8"))
        built = build_h3_workflow.build()
        router = nodes_h3.OUTPUT_INDEX

        # The router is the one entry node; its values are the node's own defaults.
        self.assertEqual(find_entry(built).node_id, "router")
        defaults = {n: spec[1]["default"] for n, spec in nodes_h3.H3AutoRouter.INPUT_TYPES()["required"].items()}
        self.assertEqual(built["router"]["inputs"], defaults)
        # The two moved parameters are links from the router, not literals on other nodes.
        self.assertEqual(built["r2v"]["inputs"]["ref_image_size"], ["router", router["ref_image_size"]])
        self.assertEqual(built["cn_apply"]["inputs"]["strength"], ["router", router["control_strength"]])
        # Stages cover every node, in run order.
        order, by_node = stages(built)
        self.assertEqual(order, ["读取素材", "编码提示词", "采样（第一遍）", "潜空间放大", "精修 3 步", "解码视频与音轨", "封装 MP4"])
        self.assertEqual(set(by_node), set(built))

        # Every loader file name comes from the catalog entry by role.
        names = weight_names("minimax-h3")
        self.assertEqual(built["lora_fl2va"]["inputs"]["lora_name"], names["lora_fl2va"])
        self.assertEqual(built["lora_ref2va"]["inputs"]["lora_name"], names["lora_ref2va"])
        self.assertEqual(built["sol_vae"]["inputs"]["vae_name"], names["sol_vae"])
        self.assertEqual(built["clip"]["inputs"]["clip_name"], names["text_encoder"])
        self.assertEqual(built["cn_patch"]["inputs"]["name"], names["controlnet"])

        # Critical ordering: BlockSparseAttention BEFORE MiniMaxH3FunControlNetApply
        sa = built["sparse_attn"]
        self.assertEqual(sa["class_type"], "BlockSparseAttention")
        self.assertEqual(sa["inputs"]["model"], ["shift", 0])
        self.assertEqual(sa["inputs"]["selection"], "sol-attn")
        self.assertEqual(sa["inputs"]["selection.tau"], 1.3)
        self.assertEqual(built["model_sparse"]["inputs"]["switch"], ["router", router["use_sparse_attn"]])
        self.assertEqual(built["cn_apply"]["inputs"]["model"], ["model_sparse", 0])
        self.assertEqual(built["model_final"]["inputs"]["on_false"], ["model_sparse", 0])

        # Sol-H3-VAE wired ONLY to final VAEDecode; all encoding nodes stay on standard video_vae
        self.assertEqual(built["decode_vae"]["inputs"]["switch"], ["router", router["use_fast_decode"]])
        self.assertEqual(built["decode_vae"]["inputs"]["on_true"], ["sol_vae", 0])
        self.assertEqual(built["decode_vae"]["inputs"]["on_false"], ["vae", 0])
        self.assertEqual(built["decode"]["inputs"]["vae"], ["decode_vae", 0])
        for enc_node in ("i2v", "r2v", "cn_apply", "i2v_up"):
            self.assertEqual(built[enc_node]["inputs"]["vae"], ["vae", 0])

        # Sampler lazy switch + SaveVideo flat keys + pass-2 frozen audio
        self.assertEqual(built["sampler_turbo"]["inputs"]["sampler_name"], "euler")
        self.assertEqual(built["sampler_full"]["inputs"]["sampler_name"], "res_multistep")
        self.assertEqual(built["sampler"]["inputs"]["switch"], ["router", router["use_turbo"]])
        self.assertEqual(built["save"]["class_type"], "SaveVideo")
        self.assertEqual(built["save"]["inputs"]["format"], "mp4")
        self.assertEqual(built["save"]["inputs"]["format.codec"], "h264")
        self.assertEqual(built["keep_mask"]["inputs"]["value"], 0.0)


if __name__ == "__main__":
    unittest.main()
