"""Isolated unit tests for H3AutoRouter pure routing logic and unified workflow (stdlib only)."""

from __future__ import annotations

import base64
import json
import sys
import tempfile
import unittest
from pathlib import Path

from comfy_assets.custom_nodes import h3_router
from comfy_assets.custom_nodes.h3_router import router as r
from comfy_assets.workflows import build_h3_workflow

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
        "seconds": 0.0,
        "aspect_ratio": "auto",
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
            with self.assertRaises(r.RouterError):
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
            with self.assertRaises(r.RouterError):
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
        self.assertEqual(r.split_specs(""), [])
        self.assertEqual(r.split_specs("a.png\n\n h3/b.png \n"), ["a.png", "h3/b.png"])
        self.assertEqual(
            r.split_specs("https://cdn.x/w_500,h_300/a.jpg\nshot 1, take 2.png"),
            ["https://cdn.x/w_500,h_300/a.jpg", "shot 1, take 2.png"],
        )
        self.assertEqual(r.split_specs('["a.png", "h3/b.png"]'), ["a.png", "h3/b.png"])
        uri = "data:image/png;base64,AAAA"
        self.assertEqual(r.split_specs(uri + "\nx.png"), [uri, "x.png"])
        with self.assertRaises(r.RouterError):
            r.split_specs("[bad json")

    def test_media_resolver_paths_ssrf_toggle_and_data_uri(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "h3").mkdir()
            sq = root / "h3" / "sq.jpg"
            sq.write_bytes(b"img")
            res = r.MediaResolver(root)

            self.assertEqual(res.resolve("h3/sq.jpg"), str(sq.resolve()))
            for bad in ("../etc/passwd", "/etc/passwd", "h3/../../x"):
                with self.assertRaises(r.RouterError):
                    res.resolve(bad)
            with self.assertRaisesRegex(r.RouterError, "not found"):
                res.resolve("missing.png")

            for url in (
                "http://127.0.0.1/x.png",
                "http://localhost:8188/view",
                "http://169.254.169.254/computeMetadata/v1/",
                "http://10.0.0.1/a.png",
                "http://[::1]/a.png",
            ):
                with self.assertRaises(r.RouterError):
                    res.resolve(url)

            with self.assertRaisesRegex(r.RouterError, "disabled"):
                r.MediaResolver(root, allow_urls=False).resolve("https://example.com/a.png")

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
            res = r.MediaResolver(root)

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

            # error paths
            with self.assertRaises(r.RouterError):
                r.route(_base_req(images="\n".join(["portrait.png"] * 10)), res, image_loader=fake_img)
            with self.assertRaises(r.RouterError):
                r.route(_base_req(ref_audios="silent.mp4"), res, audio_loader=fake_aud)
            with self.assertRaises(r.RouterError):
                r.route(_base_req(aspect_ratio="5:4"), res)

    def test_h3_auto_router_schema_and_zero_heavy_deps_at_import(self) -> None:
        inputs = h3_router.H3AutoRouter.INPUT_TYPES()["required"]
        self.assertIn("sparse_attn", inputs)
        self.assertIn("fast_decode", inputs)
        self.assertTrue(inputs["sparse_attn"][1]["default"])
        self.assertTrue(inputs["fast_decode"][1]["default"])
        for out_name in ("use_turbo", "use_sparse_attn", "use_fast_decode"):
            self.assertIn(out_name, h3_router.OUTPUT_INDEX)
        # Pure stdlib import guarantee in manager venv
        for heavy in ("torch", "av", "kornia", "folder_paths"):
            self.assertNotIn(heavy, sys.modules)

    def test_workflow_build_matches_json_and_enforces_decision18_wiring(self) -> None:
        built = build_h3_workflow.build()
        disk = json.loads(WORKFLOW_JSON_PATH.read_text(encoding="utf-8"))
        self.assertEqual(built, disk)

        # Verify all 11 model files match Decision #17/#18 filenames
        self.assertEqual(built["lora_fl2va"]["inputs"]["lora_name"], "minimax_h3_fl2v_turbo_8step_v1.2_768p_comfyui_bf16.safetensors")
        self.assertEqual(built["lora_ref2va"]["inputs"]["lora_name"], "minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors")
        self.assertEqual(built["sol_vae"]["inputs"]["vae_name"], "minimax_h3_sol_vae_int8_convrot.safetensors")

        # Critical ordering: BlockSparseAttention BEFORE MiniMaxH3FunControlNetApply
        sa = built["sparse_attn"]
        self.assertEqual(sa["class_type"], "BlockSparseAttention")
        self.assertEqual(sa["inputs"]["model"], ["shift", 0])
        self.assertEqual(sa["inputs"]["selection"], "sol-attn")
        self.assertEqual(sa["inputs"]["selection.tau"], 1.3)
        self.assertEqual(built["model_sparse"]["inputs"]["switch"], ["router", h3_router.OUTPUT_INDEX["use_sparse_attn"]])
        self.assertEqual(built["cn_apply"]["inputs"]["model"], ["model_sparse", 0])
        self.assertEqual(built["model_final"]["inputs"]["on_false"], ["model_sparse", 0])

        # Sol-H3-VAE wired ONLY to final VAEDecode; all encoding nodes stay on standard video_vae
        self.assertEqual(built["decode_vae"]["inputs"]["switch"], ["router", h3_router.OUTPUT_INDEX["use_fast_decode"]])
        self.assertEqual(built["decode_vae"]["inputs"]["on_true"], ["sol_vae", 0])
        self.assertEqual(built["decode_vae"]["inputs"]["on_false"], ["vae", 0])
        self.assertEqual(built["decode"]["inputs"]["vae"], ["decode_vae", 0])
        for enc_node in ("i2v", "r2v", "cn_apply", "i2v_up"):
            self.assertEqual(built[enc_node]["inputs"]["vae"], ["vae", 0])

        # Sampler lazy switch + SaveVideo flat keys + pass-2 frozen audio
        self.assertEqual(built["sampler_turbo"]["inputs"]["sampler_name"], "euler")
        self.assertEqual(built["sampler_full"]["inputs"]["sampler_name"], "res_multistep")
        self.assertEqual(built["sampler"]["inputs"]["switch"], ["router", h3_router.OUTPUT_INDEX["use_turbo"]])
        self.assertEqual(built["save"]["class_type"], "SaveVideo")
        self.assertEqual(built["save"]["inputs"]["format"], "mp4")
        self.assertEqual(built["save"]["inputs"]["format.codec"], "h264")
        self.assertEqual(built["keep_mask"]["inputs"]["value"], 0.0)


if __name__ == "__main__":
    unittest.main()
