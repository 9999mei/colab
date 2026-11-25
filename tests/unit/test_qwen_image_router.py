"""Unit tests for the Qwen-Image entry node, its routing logic, and the built image workflow (stdlib only)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

from comfy_assets.custom_nodes import colab_routers
from comfy_assets.custom_nodes.colab_routers import canvas, media, nodes_qwen_image
from comfy_assets.custom_nodes.colab_routers import qwen_image as q
from comfy_assets.workflows import build_qwen_image_workflow
from comfy_assets.workflows.catalog_weights import weight_names
from comfy_assets.workflows.workflow_format import find_entry, stages

WORKFLOW_JSON_PATH = Path(__file__).resolve().parents[2] / "comfy_assets" / "workflows" / "qwen_image_auto_api.json"


def _req(**kw):
    req = {name: spec[1]["default"] for name, spec in nodes_qwen_image.QwenImageRouter.INPUT_TYPES()["required"].items()}
    req.update(prompt="a lighthouse at dusk", seed=7)
    req.update(kw)
    return req


class TestQwenImageRouter(unittest.TestCase):
    def test_no_image_is_text_to_image_on_the_native_2k_canvas(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = q.route(_req(), media.MediaResolver(td))
        self.assertEqual((out["use_edit"], out["use_enhance"], out["use_upscale"]), (False, True, False))
        self.assertEqual((out["width"], out["height"], out["steps"], out["seed"]), (2720, 1536, 25, 7))
        self.assertEqual(out["filename_prefix"], "QwenImage/t2i")
        self.assertEqual(out["images"], [])
        self.assertEqual(out["info"]["mode"], "t2i")

    def test_canvas_is_the_resolution_selector_arithmetic_at_2k(self) -> None:
        expected = {
            "1:1": (2048, 2048),
            "16:9": (2720, 1536),
            "9:16": (1536, 2720),
            "4:3": (2368, 1760),
            "3:4": (1760, 2368),
            "3:2": (2496, 1664),
            "2:3": (1664, 2496),
        }
        self.assertEqual(set(expected), set(q.ASPECT_NAMES))
        with tempfile.TemporaryDirectory() as td:
            for aspect, size in expected.items():
                out = q.route(_req(aspect_ratio=aspect), media.MediaResolver(td))
                self.assertEqual((out["width"], out["height"]), size, aspect)
                self.assertEqual(out["width"] % 32 + out["height"] % 32, 0)
        self.assertEqual(canvas.size_for_pixels(1, 1, 1024 * 1024, 8), (1024, 1024))

    def test_images_mean_reference_edit_with_up_to_ten(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for i in range(11):
                (root / f"r{i}.png").write_bytes(b"x")
            res = media.MediaResolver(root)
            loaded: list[str] = []

            def fake_image(path: str) -> str:
                loaded.append(Path(path).name)
                return f"img:{Path(path).name}"

            out = q.route(
                _req(images="r0.png\nr1.png", upscale_4k=True, enhance=False, steps=12, seed=-1),
                res,
                rng_seed=99,
                image_loader=fake_image,
            )
            self.assertEqual(loaded, ["r0.png", "r1.png"])
            self.assertEqual((out["use_edit"], out["use_enhance"], out["use_upscale"]), (True, False, True))
            self.assertEqual((out["steps"], out["seed"], out["filename_prefix"]), (12, 99, "QwenImage/edit_4k"))
            self.assertEqual(out["images"], ["img:r0.png", "img:r1.png"])
            self.assertEqual((out["info"]["width"], out["info"]["height"]), (None, None))

            values = [nodes_qwen_image._pick(out, key) for _, _, key in nodes_qwen_image.OUTPUTS]
            idx = nodes_qwen_image.OUTPUT_INDEX
            self.assertEqual(values[idx["image_1"]], "img:r0.png")
            self.assertIsNone(values[idx["image_10"]])

            ten = "\n".join(f"r{i}.png" for i in range(10))
            self.assertEqual(len(q.route(_req(images=ten), res, image_loader=fake_image)["images"]), 10)
            with self.assertRaisesRegex(media.RouterError, "at most 10 images"):
                q.route(_req(images="\n".join(f"r{i}.png" for i in range(11))), res, image_loader=fake_image)

    def test_rejections(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            res = media.MediaResolver(td)
            for bad in (dict(aspect_ratio="5:4"), dict(steps=101), dict(steps=-1)):
                with self.assertRaises(media.RouterError, msg=bad):
                    q.route(_req(**bad), res)
            with self.assertRaisesRegex(media.RouterError, "not found"):
                q.route(_req(images="missing.png"), res)

    def test_entry_node_definition_and_zero_heavy_deps_at_import(self) -> None:
        self.assertIs(colab_routers.NODE_CLASS_MAPPINGS["QwenImageRouter"], nodes_qwen_image.QwenImageRouter)
        inputs = nodes_qwen_image.QwenImageRouter.INPUT_TYPES()["required"]
        self.assertEqual(list(inputs), ["prompt", "images", "aspect_ratio", "upscale_4k", "enhance", "steps", "seed"])
        self.assertNotIn("mode", inputs)  # no mode: images decide text-to-image or edit
        self.assertEqual(inputs["images"][1]["colab_media"], {"kind": "image", "max": 10})
        self.assertEqual([n for n, (_, o) in inputs.items() if o["advanced"]], ["steps", "seed"])
        for name, (_kind, opts) in inputs.items():
            with self.subTest(input=name):
                self.assertTrue(any("一" <= ch <= "鿿" for ch in opts["display_name"] + opts["tooltip"]))
                self.assertIn("default", opts)
        for heavy in ("torch", "PIL", "folder_paths"):
            self.assertNotIn(heavy, sys.modules)

    def test_workflow_build_matches_json_and_follows_the_official_chain(self) -> None:
        self.assertEqual(build_qwen_image_workflow.render(), WORKFLOW_JSON_PATH.read_text(encoding="utf-8"))
        wf = build_qwen_image_workflow.build()
        idx = nodes_qwen_image.OUTPUT_INDEX
        self.assertEqual(find_entry(wf).node_id, "router")
        defaults = {n: spec[1]["default"] for n, spec in nodes_qwen_image.QwenImageRouter.INPUT_TYPES()["required"].items()}
        self.assertEqual(wf["router"]["inputs"], defaults)

        names = weight_names("qwen-image-2.1-uc")
        self.assertEqual(wf["unet"]["inputs"]["unet_name"], "qwen-image-2.1-UC-BF16.safetensors")  # the converted file
        self.assertEqual(wf["unet"]["inputs"]["unet_name"], names["unet_gguf"])
        self.assertEqual(wf["clip"]["inputs"]["clip_name"], names["clip"])
        self.assertEqual(wf["pe_t2i_clip"]["inputs"]["clip_name"], names["pe_t2i"])
        self.assertEqual(wf["pe_i2i_clip"]["inputs"]["clip_name"], names["pe_i2i"])
        self.assertEqual(wf["up_unet"]["inputs"]["unet_name"], names["upscale_unet"])

        # Current text-generation node, enhancer chosen by edit and used only when on.
        self.assertEqual({wf[n]["class_type"] for n in ("pe_t2i", "pe_i2i")}, {"TextGenerateV2"})
        self.assertNotIn("TextGenerate", {n["class_type"] for n in wf.values()})
        self.assertEqual(wf["pe_pick"]["inputs"]["switch"], ["router", idx["use_edit"]])
        self.assertEqual(wf["prompt_final"]["inputs"]["switch"], ["router", idx["use_enhance"]])
        self.assertEqual(wf["prompt_final"]["inputs"]["on_false"], ["router", idx["prompt"]])
        self.assertEqual(wf["encode"]["inputs"]["prompt"], ["prompt_final", 0])
        self.assertTrue(wf["pe_t2i"]["inputs"]["system_prompt"].startswith("# Image Prompt Rewriting Expert"))
        self.assertIn("images.image10", wf["pe_i2i"]["inputs"])
        self.assertNotIn("images.image1", wf["pe_t2i"]["inputs"])
        # Edit uses the encoder's latent (image 1 canvas); text-to-image the aspect canvas.
        self.assertEqual(wf["latent"]["inputs"], {"switch": ["router", idx["use_edit"]], "on_true": ["encode", 2], "on_false": ["empty", 0]})
        self.assertEqual(wf["encode"]["inputs"]["images.image_1"], ["router", idx["image_1"]])
        sample = wf["sample"]["inputs"]
        self.assertEqual((sample["cfg"], sample["sampler_name"], sample["scheduler"]), (1.0, "euler", "simple"))
        self.assertEqual(sample["model"], ["cache", 0])
        self.assertEqual(wf["final"]["inputs"]["switch"], ["router", idx["use_upscale"]])
        self.assertEqual(wf["save"]["class_type"], "SaveImage")

        order, by_node = stages(wf)
        self.assertEqual(order, ["读取参考图", "提示词增强", "编码提示词", "采样", "解码", "4K 放大", "保存 PNG"])
        self.assertEqual(set(by_node), set(wf))


if __name__ == "__main__":
    unittest.main()
