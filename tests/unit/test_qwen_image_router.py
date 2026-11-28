"""Unit tests for the Qwen-Image entry node, its routing logic (mode, sizes, mask), and the built image workflow
(stdlib only: the pixel work is replaced by recording stand-ins)."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

from comfy_assets.custom_nodes import colab_routers
from comfy_assets.custom_nodes.colab_routers import canvas, media, nodes_qwen_image
from comfy_assets.custom_nodes.colab_routers import qwen_image as q
from comfy_assets.workflows import build_qwen_image_workflow
from comfy_assets.workflows.catalog_weights import weight_names
from comfy_assets.workflows.workflow_format import find_entry, prune_roles, stages, weights

WORKFLOW_JSON_PATH = Path(__file__).resolve().parents[2] / "comfy_assets" / "workflows" / "qwen_image_auto_api.json"


def _req(**kw):
    req = {name: spec[1]["default"] for name, spec in nodes_qwen_image.QwenImageRouter.INPUT_TYPES()["required"].items()}
    req.update(prompt="a lighthouse at dusk", seed=7)
    req.update(kw)
    return req


class _Pixels:
    """A loaded image or mask as far as the router looks at it: its shape."""

    def __init__(self, name: str, width: int, height: int, channels: int | None = 3) -> None:
        self.name = name
        self.shape = (1, height, width) + ((channels,) if channels else ())


class _Ops:
    """Stand-ins for the pixel work: files are named like their size says, and every resize is recorded."""

    def __init__(self, sizes: dict[str, tuple[int, int]]) -> None:
        self.sizes = sizes
        self.log: list[tuple[Any, ...]] = []
        self.loaded: list[str] = []

    def ops(self) -> q.ImageOps:
        def load_image(path: str) -> _Pixels:
            name = Path(path).name
            self.loaded.append(name)
            return _Pixels(name, *self.sizes[name])

        def load_mask(path: str) -> _Pixels:
            name = Path(path).name
            self.loaded.append(name)
            return _Pixels(name, *self.sizes[name], channels=None)

        def fit_canvas(image: _Pixels, width: int, height: int) -> str:
            self.log.append(("canvas", image.name, width, height))
            return f"canvas:{image.name}@{width}x{height}"

        def fit_mask(mask: _Pixels, width: int, height: int) -> str:
            self.log.append(("mask", mask.name, width, height))
            return f"mask:{mask.name}@{width}x{height}"

        def blank_masked(image: str, mask: str) -> str:
            self.log.append(("blank", image, mask))
            return f"blank:{image}|{mask}"

        return q.ImageOps(load_image, load_mask, fit_canvas, fit_mask, blank_masked)


def _resolver(td: str, names: list[str]) -> media.MediaResolver:
    for name in names:
        (Path(td) / name).write_bytes(b"x")
    return media.MediaResolver(td)


class TestModes(unittest.TestCase):
    def test_describe_decides_the_mode_the_picture_and_its_summary(self) -> None:
        cases = [
            # (values, media sizes, mode, size, summary, params without effect in that mode); the base image (image 1
            # as the canvas) follows from the mode: BASE_OF
            (dict(), {}, "t2i", (2720, 1536), "文生图 · 画面 2720×1536（16:9）", ["ref_mode", "mask"]),
            (dict(aspect_ratio="1:1"), {}, "t2i", (2048, 2048), "文生图 · 画面 2048×2048（1:1）", ["ref_mode", "mask"]),
            (dict(images="a.png"), {"images": [(1664, 1248)]}, "edit", (2368, 1760), "编辑 · 画面 2368×1760 跟随图1", ["aspect_ratio"]),
            (dict(images="a.png"), {}, "edit", (None, None), "编辑 · 画面 — 跟随图1", ["aspect_ratio"]),  # image 1's size is not known yet
            (
                dict(images=media.join_specs(["a.png", "b.png"]), aspect_ratio="1:1"),
                {"images": [(1024, 1536), (1024, 1024)]},
                "edit",
                (1664, 2496),
                "编辑 · 画面 1664×2496 跟随图1 · 图2 作参考",  # the aspect does not matter while editing
                ["aspect_ratio"],
            ),
            (
                dict(images=media.join_specs(["a.png", "b.png", "c.png"]), mask="m.png"),
                {"images": [(1664, 1248)] * 3, "mask": [(1664, 1248)]},
                "inpaint",
                (2368, 1760),
                "局部重绘 · 画面 2368×1760 跟随图1 · 图2–图3 作参考",
                ["aspect_ratio"],
            ),
            (
                dict(images=media.join_specs(["a.png", "b.png", "c.png"]), ref_mode="reference", aspect_ratio="4:3"),
                {"images": [(1664, 1248)] * 3},
                "reference",
                (2368, 1760),
                "参考生成 · 画面 2368×1760（4:3） · 参考 3 张",
                ["mask"],
            ),
            # a mask has nothing to be drawn on without an image, and no use beside the reference mode: ignored, not refused,
            # and not read either (neither counted nor parsed)
            (dict(mask="m.png", ref_mode="reference"), {}, "t2i", (2720, 1536), "文生图 · 画面 2720×1536（16:9）", ["ref_mode", "mask"]),
            (dict(mask=media.join_specs(["m.png", "n.png"])), {}, "t2i", (2720, 1536), "文生图 · 画面 2720×1536（16:9）", ["ref_mode", "mask"]),
            (
                dict(images="a.png", ref_mode="reference", mask="m.png"),
                {},
                "reference",
                (2720, 1536),
                "参考生成 · 画面 2720×1536（16:9） · 参考 1 张",
                ["mask"],
            ),
            (
                dict(images="a.png", ref_mode="reference", mask="[not a list"),
                {},
                "reference",
                (2720, 1536),
                "参考生成 · 画面 2720×1536（16:9） · 参考 1 张",
                ["mask"],
            ),
            # with 4K on, the picture is the one saved after the SeedVR2 step: twice the sampled size
            (dict(upscale_4k=True), {}, "t2i", (5440, 3072), "文生图 · 画面 5440×3072（16:9）", ["ref_mode", "mask"]),
            (dict(images="a.png", upscale_4k=True), {"images": [(1664, 1248)]}, "edit", (4736, 3520), "编辑 · 画面 4736×3520 跟随图1", ["aspect_ratio"]),
            (dict(images="a.png", upscale_4k=True), {}, "edit", (None, None), "编辑 · 画面 — 跟随图1", ["aspect_ratio"]),
        ]
        # image 1 is the base exactly while it is edited or repainted; a new picture has none
        BASE_OF = {"t2i": None, "edit": "images", "inpaint": "images", "reference": None}
        self.assertEqual({c[2] for c in cases}, set(BASE_OF))  # every mode is covered
        for values, sizes, mode, size, summary, ignored in cases:
            with self.subTest(summary=summary, values=values):
                got = q.describe(_req(**values), sizes)
                self.assertEqual(
                    got,
                    {"mode": mode, "mode_label": q.MODE_LABELS[mode], "width": size[0], "height": size[1], "summary": summary,
                     "ignored": ignored, "base": BASE_OF[mode]},
                )
        # An image of a named aspect's shape gets that aspect's native size: the picture and the canvas agree.
        for name in q.ASPECT_NAMES:
            ratio = canvas.parse_aspect(name)
            self.assertEqual(q.edit_size(*ratio), canvas.size_for_pixels(*ratio, q.NATIVE_PIXELS, q.GRID), name)
        self.assertEqual(q.edit_size(100000, 1)[1], 32)  # a side is never less than one grid step

    def test_describe_refuses_what_the_entry_node_would_refuse(self) -> None:
        many = media.join_specs([f"{i}.png" for i in range(11)])
        cases = [
            (dict(images="a.png", mask=media.join_specs(["m.png", "n.png"])), "at most 1 mask"),  # a mask that is used
            (dict(images=many), "at most 10 images"),
            (dict(ref_mode="turn"), "unknown ref_mode 'turn'"),
            (dict(aspect_ratio="5:4"), "unknown aspect_ratio '5:4'"),
        ]
        for values, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(media.RouterError, message):
                q.describe(_req(**values))
        with self.assertRaisesRegex(media.RouterError, "image size must be positive"):
            q.describe(_req(images="a.png"), {"images": [(0, 100)]})
        with self.assertRaisesRegex(media.RouterError, "media list must be text, got int"):
            q.describe(_req(images=5))

    def test_no_image_is_text_to_image_on_the_native_2k_canvas(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = q.route(_req(), media.MediaResolver(td))
        self.assertEqual((out["use_edit"], out["use_canvas"], out["use_mask"]), (False, False, False))
        self.assertEqual((out["use_enhance"], out["use_upscale"]), (False, False))  # the enhancer is off by default
        self.assertEqual((out["width"], out["height"], out["steps"], out["seed"]), (2720, 1536, 25, 7))
        self.assertEqual(out["filename_prefix"], "QwenImage/t2i")
        self.assertEqual((out["images"], out["canvas"], out["mask"]), ([], None, None))
        self.assertEqual(
            out["info"],
            {"mode": "t2i", "images": 0, "width": 2720, "height": 1536, "steps": 25, "seed": 7, "enhance": False, "upscale_4k": False, "mask": False},
        )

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

    def test_images_mean_edit_with_up_to_ten(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            names = [f"r{i}.png" for i in range(11)]
            res = _resolver(td, names)
            stand_ins = _Ops({n: (1664, 1248) for n in names})
            out = q.route(
                _req(images="r0.png\nr1.png", upscale_4k=True, enhance=False, steps=12, seed=-1), res, rng_seed=99, ops=stand_ins.ops()
            )
            self.assertEqual(stand_ins.loaded, ["r0.png", "r1.png"])
            self.assertEqual((out["use_edit"], out["use_canvas"], out["use_mask"], out["use_upscale"]), (True, True, False, True))
            self.assertEqual((out["steps"], out["seed"], out["filename_prefix"]), (12, 99, "QwenImage/edit_4k"))
            self.assertEqual([i.name for i in out["images"]], ["r0.png", "r1.png"])
            self.assertEqual((out["canvas"], out["mask"], stand_ins.log), (None, None, []))  # no mask: nothing to resize
            # the real size of the saved picture: image 1's edit size, twice over after the 4K step
            self.assertEqual((out["info"]["mode"], out["info"]["width"], out["info"]["height"]), ("edit", 4736, 3520))
            self.assertEqual((out["width"], out["height"]), (2720, 1536))  # what feeds the aspect canvas

            values = [nodes_qwen_image._pick(out, key) for _, _, key in nodes_qwen_image.OUTPUTS]
            idx = nodes_qwen_image.OUTPUT_INDEX
            self.assertEqual(values[idx["image_1"]].name, "r0.png")
            self.assertIsNone(values[idx["image_10"]])
            self.assertEqual((values[idx["use_canvas"]], values[idx["canvas"]], values[idx["mask"]]), (True, None, None))

            ten = "\n".join(names[:10])
            self.assertEqual(len(q.route(_req(images=ten), res, ops=stand_ins.ops())["images"]), 10)
            with self.assertRaisesRegex(media.RouterError, "at most 10 images"):
                q.route(_req(images="\n".join(names)), res, ops=stand_ins.ops())

    def test_a_mask_repaints_image_1_on_the_edit_canvas(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            res = _resolver(td, ["photo.png", "style.png", "mask.png"])
            stand_ins = _Ops({"photo.png": (1664, 1248), "style.png": (1024, 1024), "mask.png": (1664, 1248)})
            req = _req(images=media.join_specs(["photo.png", "style.png"]), mask="mask.png", seed=5)
            out = q.route(req, res, ops=stand_ins.ops())
            self.assertEqual((out["use_edit"], out["use_canvas"], out["use_mask"]), (True, True, True))
            self.assertEqual(out["filename_prefix"], "QwenImage/inpaint")
            # image 1 and the mask are both brought to the size the text encoder gives image 1; the model is given that
            # canvas with the painted part blanked, the kept part and the composite come from the canvas as it is
            self.assertEqual(stand_ins.log[:2], [("canvas", "photo.png", 2368, 1760), ("mask", "mask.png", 2368, 1760)])
            self.assertEqual((out["canvas"], out["mask"]), ("canvas:photo.png@2368x1760", "mask:mask.png@2368x1760"))
            self.assertEqual(stand_ins.log[2:], [("blank", out["canvas"], out["mask"])])
            self.assertEqual([getattr(i, "name", i) for i in out["images"]], [f"blank:{out['canvas']}|{out['mask']}", "style.png"])
            self.assertEqual(
                (out["info"]["mode"], out["info"]["images"], out["info"]["width"], out["info"]["height"], out["info"]["mask"]),
                ("inpaint", 2, 2368, 1760, True),
            )
            values = [nodes_qwen_image._pick(out, key) for _, _, key in nodes_qwen_image.OUTPUTS]
            self.assertEqual((values[nodes_qwen_image.OUTPUT_INDEX["canvas"]], values[nodes_qwen_image.OUTPUT_INDEX["mask"]]), (out["canvas"], out["mask"]))

            # with 4K on, the canvas is still the sampled size; only the saved picture is twice as large
            upscaled = _Ops({"photo.png": (1664, 1248), "style.png": (1024, 1024), "mask.png": (1664, 1248)})
            out = q.route({**req, "upscale_4k": True}, res, ops=upscaled.ops())
            self.assertEqual(upscaled.log[:2], [("canvas", "photo.png", 2368, 1760), ("mask", "mask.png", 2368, 1760)])
            self.assertEqual((out["info"]["width"], out["info"]["height"]), (4736, 3520))

            # drawn on image 1: the same shape within 2 %, else refused with both sizes
            close = _Ops({"photo.png": (1664, 1248), "style.png": (1024, 1024), "mask.png": (1664, 1240)})  # 0.6 % off
            self.assertEqual(q.route(req, res, ops=close.ops())["use_mask"], True)
            far = _Ops({"photo.png": (1664, 1248), "style.png": (1024, 1024), "mask.png": (1664, 1200)})  # 4 % off
            with self.assertRaisesRegex(media.RouterError, r"mask is 1664x1200 but image 1 is 1664x1248"):
                q.route(req, res, ops=far.ops())

    def test_reference_mode_makes_a_new_picture_at_the_aspect_and_drops_a_mask(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            res = _resolver(td, ["a.png", "b.png"])  # no mask file at all: an ignored mask is not read
            stand_ins = _Ops({"a.png": (1664, 1248), "b.png": (1024, 1024)})
            out = q.route(_req(images=media.join_specs(["a.png", "b.png"]), ref_mode="reference", aspect_ratio="3:4"), res, ops=stand_ins.ops())
            self.assertEqual((out["use_edit"], out["use_canvas"], out["use_mask"]), (True, False, False))  # references, but no canvas of image 1
            self.assertEqual(out["filename_prefix"], "QwenImage/reference")
            self.assertEqual((out["width"], out["height"]), (1760, 2368))
            self.assertEqual((out["info"]["mode"], out["info"]["width"], out["info"]["height"]), ("reference", 1760, 2368))
            self.assertEqual(stand_ins.log, [])
            stand_ins.loaded.clear()
            out = q.route(_req(images="a.png", ref_mode="reference", mask="missing-mask.png"), res, ops=stand_ins.ops())
            self.assertEqual((out["use_mask"], out["mask"], out["canvas"], out["info"]["mask"]), (False, None, None, False))
            self.assertEqual(stand_ins.loaded, ["a.png"])  # the mask was dropped, not looked for

    def test_a_mask_beside_no_image_is_dropped_and_the_picture_is_text_to_image(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            stand_ins = _Ops({})
            out = q.route(_req(mask="m.png", ref_mode="reference"), media.MediaResolver(td), ops=stand_ins.ops())
            self.assertEqual((out["info"]["mode"], out["use_edit"], out["use_canvas"], out["use_mask"], out["images"]), ("t2i", False, False, False, []))
            self.assertEqual(stand_ins.loaded, [])

    def test_rejections(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            res = media.MediaResolver(td)
            for bad in (dict(aspect_ratio="5:4"), dict(steps=101), dict(steps=-1), dict(ref_mode="turn")):
                with self.assertRaises(media.RouterError, msg=bad):
                    q.route(_req(**bad), res)
            with self.assertRaisesRegex(media.RouterError, "not found"):
                q.route(_req(images="missing.png"), res)
            real = _resolver(td, ["photo.png"])  # a mask that is used must be there
            with self.assertRaisesRegex(media.RouterError, "input file not found: missing-mask.png"):
                q.route(_req(images="photo.png", mask="missing-mask.png"), real, ops=_Ops({"photo.png": (64, 48)}).ops())


class TestAnnotatedSpecs(unittest.TestCase):
    def test_an_output_file_is_named_like_comfyui_names_it(self) -> None:
        self.assertEqual(media.output_spec("t2i_00001_.png", "QwenImage"), "QwenImage/t2i_00001_.png [output]")
        self.assertEqual(media.output_spec("a b.png"), "a b.png [output]")
        self.assertEqual(media.split_annotation("QwenImage/t2i_00001_.png [output]"), ("output", "QwenImage/t2i_00001_.png"))
        self.assertEqual(media.split_annotation("a.png [input]"), ("input", "a.png"))
        self.assertEqual(media.split_annotation("a.png"), ("input", "a.png"))
        self.assertEqual(media.split_annotation("a[output]"), ("input", "a[output]"))  # the annotation is a space and the bracket
        self.assertEqual(media.split_annotation(" [output]"), ("input", " [output]"))  # and a name before it

    def test_each_spec_resolves_inside_its_own_folder_only(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for folder in ("in", "out"):
                (root / folder / "sub").mkdir(parents=True)
                (root / folder / "sub" / "a.png").write_bytes(folder.encode())
            (root / "secret.png").write_bytes(b"s")
            res = media.MediaResolver(root / "in", output_dir=root / "out")
            self.assertEqual(Path(res.resolve("sub/a.png")).read_bytes(), b"in")
            self.assertEqual(Path(res.resolve("sub/a.png [input]")).read_bytes(), b"in")
            self.assertEqual(Path(res.resolve("sub/a.png [output]")).read_bytes(), b"out")
            with self.assertRaisesRegex(media.RouterError, "path escapes the output directory"):
                res.resolve("../secret.png [output]")
            with self.assertRaisesRegex(media.RouterError, "path escapes the input directory"):
                res.resolve("../secret.png")
            os.symlink(root / "secret.png", root / "out" / "link.png")  # a link out of the folder is out as well
            with self.assertRaisesRegex(media.RouterError, "path escapes the output directory"):
                res.resolve("link.png [output]")
            with self.assertRaisesRegex(media.RouterError, "output file not found"):
                res.resolve("sub/missing.png [output]")
            with self.assertRaisesRegex(media.RouterError, "output files cannot be used here"):
                media.MediaResolver(root / "in").resolve("sub/a.png [output]")

    def test_the_fingerprint_follows_the_files_the_specs_name(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "in").mkdir()
            (root / "out").mkdir()
            (root / "out" / "a.png").write_bytes(b"1")
            (root / "in" / "m.png").write_bytes(b"1")
            res = media.MediaResolver(root / "in", output_dir=root / "out")
            specs = ["a.png [output]", "m.png"]
            before = res.fingerprint(specs)
            self.assertEqual(res.fingerprint(specs), before)
            (root / "out" / "a.png").write_bytes(b"22")  # the saved output is replaced
            self.assertNotEqual(res.fingerprint(specs), before)
            self.assertNotEqual(res.fingerprint(["a.png [output]"]), res.fingerprint(["m.png"]))
            self.assertEqual(len(res.fingerprint(["../x.png [output]", "https://example.test/a.png", "data:image/png;base64,AAAA"])), 64)  # never raises


class TestEntryNodeAndWorkflow(unittest.TestCase):
    def test_entry_node_definition_and_zero_heavy_deps_at_import(self) -> None:
        self.assertIs(colab_routers.NODE_CLASS_MAPPINGS["QwenImageRouter"], nodes_qwen_image.QwenImageRouter)
        self.assertIs(colab_routers.DESCRIBERS["QwenImageRouter"], q.describe)
        inputs = nodes_qwen_image.QwenImageRouter.INPUT_TYPES()["required"]
        self.assertEqual(
            list(inputs), ["prompt", "images", "ref_mode", "mask", "aspect_ratio", "upscale_4k", "enhance", "steps", "seed"]
        )
        self.assertEqual(inputs["images"][1]["colab_media"], {"kind": "image", "max": 10, "tag": "<image{n}>"})
        self.assertEqual(inputs["mask"][1]["colab_media"], {"kind": "mask", "max": 1, "base": "images"})
        self.assertEqual((inputs["ref_mode"][0], inputs["ref_mode"][1]["default"]), (["edit", "reference"], "edit"))
        self.assertEqual(inputs["ref_mode"][1]["colab_option_labels"], {"edit": "编辑第 1 张图", "reference": "参考生成新图"})
        self.assertEqual(inputs["upscale_4k"][1]["colab_requires"], [{"roles": ["upscale_unet", "upscale_vae"]}])
        self.assertEqual(
            inputs["enhance"][1]["colab_requires"],
            [
                {"roles": ["pe_t2i"], "media_param": "images", "media_present": False},
                {"roles": ["pe_i2i"], "media_param": "images", "media_present": True},
            ],
        )
        self.assertEqual((inputs["enhance"][1]["default"], inputs["upscale_4k"][1]["default"]), (False, False))
        self.assertEqual([n for n, (_, o) in inputs.items() if o["advanced"]], ["steps", "seed"])
        self.assertEqual([n for n, (_, o) in inputs.items() if o.get("colab_seed")], ["seed"])  # the one param that is the generation seed
        self.assertEqual([n for n, (_, o) in inputs.items() if o.get("colab_steps")], ["steps"])  # the one param that counts steps (0 = auto)
        for name, (_kind, opts) in inputs.items():
            with self.subTest(input=name):
                self.assertTrue(any("一" <= ch <= "鿿" for ch in opts["display_name"] + opts["tooltip"]))
                self.assertIn("default", opts)
        self.assertEqual(
            [(n, t) for n, t, _ in nodes_qwen_image.OUTPUTS[:13]],
            [
                ("use_edit", "BOOLEAN"), ("use_enhance", "BOOLEAN"), ("use_upscale", "BOOLEAN"), ("prompt", "STRING"), ("width", "INT"),
                ("height", "INT"), ("steps", "INT"), ("seed", "INT"), ("filename_prefix", "STRING"), ("use_canvas", "BOOLEAN"),
                ("use_mask", "BOOLEAN"), ("canvas", "IMAGE"), ("mask", "MASK"),
            ],
        )
        self.assertEqual([n for n, _, _ in nodes_qwen_image.OUTPUTS[13:]], [f"image_{i}" for i in range(1, 11)])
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
        self.assertEqual(names["pe_t2i"], "Qwen-Image-2.1-PE-T2I-Heretic-ARA-int8_convrot.safetensors")
        self.assertEqual(wf["up_unet"]["inputs"]["unet_name"], names["upscale_unet"])

        # Every loader says which catalog role it serves, and what the role is called on the page.
        self.assertEqual(
            {w.node_id: (w.role, w.input, w.label) for w in weights(wf)},
            {
                "pe_t2i_clip": ("pe_t2i", "clip_name", "提示词增强 T2I"),
                "pe_i2i_clip": ("pe_i2i", "clip_name", "提示词增强 I2I"),
                "clip": ("clip", "clip_name", "文本编码器"),
                "vae": ("vae", "vae_name", "VAE"),
                "unet": ("unet_gguf", "unet_name", "扩散模型"),
                "up_vae": ("upscale_vae", "vae_name", "4K 放大 VAE"),
                "up_unet": ("upscale_unet", "unet_name", "4K 放大模型"),
            },
        )
        self.assertEqual({w.expected for w in weights(wf)}, {names[w.role] for w in weights(wf)})
        loaders = {nid for nid, node in wf.items() if node["class_type"] in ("CLIPLoader", "VAELoader", "UNETLoader")}
        self.assertEqual({w.node_id for w in weights(wf)}, loaders)  # every loader is marked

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

        # The latent: an edit canvas of image 1, or the aspect canvas; with a mask, the canvas encoded and
        # noised only under the mask. The decode is composited over the untouched canvas the same way.
        self.assertEqual(wf["latent_base"]["inputs"], {"switch": ["router", idx["use_canvas"]], "on_true": ["encode", 2], "on_false": ["empty", 0]})
        self.assertEqual(wf["inp_enc"]["inputs"], {"pixels": ["router", idx["canvas"]], "vae": ["vae", 0]})
        self.assertEqual(wf["inp_latent"]["inputs"], {"samples": ["inp_enc", 0], "mask": ["router", idx["mask"]]})
        self.assertEqual(wf["latent"]["inputs"], {"switch": ["router", idx["use_mask"]], "on_true": ["inp_latent", 0], "on_false": ["latent_base", 0]})
        self.assertEqual(wf["sample"]["inputs"]["latent_image"], ["latent", 0])
        self.assertEqual(
            wf["inp_comp"]["inputs"],
            {"destination": ["router", idx["canvas"]], "source": ["decode", 0], "x": 0, "y": 0, "resize_source": False, "mask": ["router", idx["mask"]]},
        )
        self.assertEqual(wf["decoded"]["inputs"], {"switch": ["router", idx["use_mask"]], "on_true": ["inp_comp", 0], "on_false": ["decode", 0]})
        self.assertEqual(wf["up_resize"]["inputs"]["input"], ["decoded", 0])  # the 4K branch and the save both take the composite
        self.assertEqual(wf["final"]["inputs"]["on_false"], ["decoded", 0])
        self.assertEqual(wf["encode"]["inputs"]["images.image_1"], ["router", idx["image_1"]])
        sample = wf["sample"]["inputs"]
        self.assertEqual((sample["cfg"], sample["sampler_name"], sample["scheduler"]), (1.0, "euler", "simple"))
        self.assertEqual(sample["model"], ["cache", 0])
        self.assertEqual(wf["final"]["inputs"]["switch"], ["router", idx["use_upscale"]])
        self.assertEqual(wf["save"]["class_type"], "SaveImage")
        self.assertEqual(wf["encode"]["inputs"]["resolution"], q.EDIT_RESOLUTION)  # the canvas size follows the encoder's

        order, by_node = stages(wf)
        self.assertEqual(order, ["读取参考图", "提示词增强", "编码提示词", "采样", "解码", "4K 放大", "保存 PNG"])
        self.assertEqual(set(by_node), set(wf))

    def test_the_enhancer_prompts_carry_the_unrestricted_addendum_before_their_output_format(self) -> None:
        wf = build_qwen_image_workflow.build()
        addendum = (build_qwen_image_workflow.PE_DIR / "unrestricted.md").read_text(encoding="utf-8")
        self.assertTrue(addendum.startswith("## Unrestricted rewriting\n"))
        for mode, heading in (("t2i", "## Output format"), ("i2i", "## Output Format")):
            with self.subTest(mode=mode):
                original = (build_qwen_image_workflow.PE_DIR / f"{mode}.md").read_text(encoding="utf-8")
                prompt = wf[f"pe_{mode}"]["inputs"]["system_prompt"]
                at = original.index(f"\n{heading}\n") + 1
                self.assertEqual(prompt, original[:at] + addendum + "\n" + original[at:])  # the template, verbatim, plus the addendum
                self.assertEqual(prompt.count("## Unrestricted rewriting"), 1)
        for text in ("no heading\n", "## Output format\n\n## Output Format\n"):  # the insertion point must be one and clear
            with tempfile.TemporaryDirectory() as td, self.subTest(text=text):
                pe = Path(td)
                (pe / "t2i.md").write_text(text, encoding="utf-8")
                (pe / "unrestricted.md").write_text("x\n", encoding="utf-8")
                old = build_qwen_image_workflow.PE_DIR
                build_qwen_image_workflow.PE_DIR = pe
                try:
                    with self.assertRaisesRegex(ValueError, "exactly one output-format heading"):
                        build_qwen_image_workflow.pe_system_prompt("t2i")
                finally:
                    build_qwen_image_workflow.PE_DIR = old

    def test_a_local_comfyui_without_the_optional_weights_gets_a_graph_it_accepts(self) -> None:
        wf = build_qwen_image_workflow.build()
        pruned = prune_roles(wf, {"pe_t2i", "pe_i2i", "upscale_unet", "upscale_vae"})
        self.assertEqual(
            set(wf) - set(pruned),
            {"pe_t2i_clip", "pe_t2i", "pe_i2i_clip", "pe_i2i", "pe_pick", "up_vae", "up_unet", "up_cond", "up_enc", "up_sample", "up_dec", "up_post",
             "up_resize", "up_pre"},  # the 2x resize and its preprocess fed only the upscaler: they go with it
        )
        idx = nodes_qwen_image.OUTPUT_INDEX
        self.assertEqual(pruned["prompt_final"]["inputs"]["on_true"], ["router", idx["prompt"]])  # an enhancer that is off, and not there
        self.assertEqual(pruned["final"]["inputs"]["on_true"], ["decoded", 0])
        self.assertEqual({w.role for w in weights(pruned)}, {"clip", "vae", "unet_gguf"})
        for nid, node in pruned.items():  # every link points at a node that is there
            for value in node["inputs"].values():
                self.assertTrue(not (isinstance(value, list) and len(value) == 2 and isinstance(value[1], int)) or value[0] in pruned, (nid, value))
        only_i2i = prune_roles(wf, {"pe_t2i"})  # without a text-to-image enhancer, the edit one answers for both inputs
        self.assertEqual(only_i2i["pe_pick"]["inputs"]["on_false"], only_i2i["pe_pick"]["inputs"]["on_true"])
        self.assertEqual(json.loads(json.dumps(pruned)), pruned)


if __name__ == "__main__":
    unittest.main()
