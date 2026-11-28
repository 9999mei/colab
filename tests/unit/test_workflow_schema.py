"""Unit tests for manager/workflow_schema.py: schema from the entry node's real INPUT_TYPES, stages, the mask
kind, the requirements of weights (with a target's reasons), upload limit from the stored plan, and fill."""

from __future__ import annotations

import json
import unittest

from comfy_assets.custom_nodes.colab_routers import NODE_CLASS_MAPPINGS
from comfy_assets.custom_nodes.colab_routers.media import split_specs
from comfy_assets.workflows import build_h3_workflow, build_qwen_image_workflow
from manager.catalog import load_catalog
from manager.workflow_schema import WorkflowSchemaError, build_schema, fill, max_upload_bytes, missing_weights_reason
from tests.fixtures.catalog import PROJECT_ROOT, REAL_CATALOG_PATH


def _image_schema(plan: dict, **kw):
    return build_schema(
        "qwen_image_auto_api.json", build_qwen_image_workflow.build(), _node_info("QwenImageRouter"), max_upload_bytes=max_upload_bytes(plan), **kw
    )


def _node_info(class_type: str) -> dict:
    """What the instance's /object_info/<class> returns for a classic node (JSON, INPUT_TYPES verbatim)."""
    cls = NODE_CLASS_MAPPINGS[class_type]
    info = {"input": cls.INPUT_TYPES(), "input_order": {k: list(v) for k, v in cls.INPUT_TYPES().items()}}
    return json.loads(json.dumps(info))


class TestWorkflowSchema(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        catalog = load_catalog(REAL_CATALOG_PATH, PROJECT_ROOT)
        cls.h3_plan = catalog.models["minimax-h3"].to_plan_entry()
        cls.image_plan = catalog.models["qwen-image-2.1-uc"].to_plan_entry()

    def test_video_schema_from_the_entry_node_definition(self) -> None:
        wf = build_h3_workflow.build()
        schema = build_schema("h3_auto_api.json", wf, _node_info("H3AutoRouter"), max_upload_bytes=max_upload_bytes(self.h3_plan))
        self.assertEqual((schema.workflow, schema.entry_node, schema.entry_class), ("h3_auto_api.json", "router", "H3AutoRouter"))
        by_name = {p.name: p for p in schema.params}
        self.assertEqual(list(by_name), list(NODE_CLASS_MAPPINGS["H3AutoRouter"].INPUT_TYPES()["required"]))
        prompt = by_name["prompt"]
        self.assertEqual((prompt.type, prompt.label, prompt.multiline, prompt.advanced), ("string", "提示词", True, False))
        mode = by_name["mode"]
        self.assertEqual(mode.type, "enum")
        self.assertEqual([(o.value, o.label) for o in mode.options][:2], [("auto", "自动"), ("t2v", "文生视频")])
        aspect = {o.value: o.label for o in by_name["aspect_ratio"].options}
        self.assertEqual((aspect["auto"], aspect["16:9"]), ("自动", "16:9"))  # a ratio is its own label
        images = by_name["images"]
        self.assertEqual((images.type, images.media.kind, images.media.max, images.default), ("media", "image", 9, ""))
        # how the prompt names image n; the reference videos declare no such name
        self.assertEqual((images.media.tag, by_name["ref_videos"].media.tag), ("<Picture {n}>", None))
        strength = by_name["control_strength"]
        self.assertEqual((strength.type, strength.min, strength.max, strength.step, strength.advanced), ("float", 0.0, 10.0, 0.01, True))
        seed = by_name["seed"]
        self.assertEqual((seed.type, seed.default, seed.min, seed.max), ("int", -1, -1, 2**53))
        self.assertEqual(by_name["turbo"].type, "bool")
        self.assertIsNone(by_name["turbo"].options)

        self.assertEqual(schema.stages, ["读取素材", "编码提示词", "采样（第一遍）", "潜空间放大", "精修 3 步", "解码视频与音轨", "封装 MP4"])
        self.assertEqual(set(schema.node_stages), set(wf))
        self.assertEqual(schema.stages[schema.node_stages["router"]], "读取素材")
        self.assertEqual(schema.stages[schema.node_stages["save"]], "封装 MP4")
        self.assertEqual(schema.max_upload_bytes, 512 * 1024 * 1024)

    def test_image_schema_and_unset_upload_limit(self) -> None:
        schema = _image_schema(self.image_plan)
        self.assertEqual(
            [p.name for p in schema.params],
            ["prompt", "images", "ref_mode", "mask", "aspect_ratio", "upscale_4k", "enhance", "steps", "seed"],
        )
        self.assertEqual(schema.params[1].media.model_dump(), {"kind": "image", "max": 10, "base": None, "tag": "<image{n}>"})
        self.assertIsNone(schema.max_upload_bytes)
        self.assertIsNone(max_upload_bytes({"engine_args": {}}))
        self.assertEqual(max_upload_bytes({"engine_args": {"max_upload_mb": 1}}), 1048576)
        # The contract shape, written out (mapping §4.0).
        doc = schema.model_dump(mode="json")
        self.assertEqual(set(doc), {"workflow", "entry_node", "entry_class", "params", "stages", "node_stages", "max_upload_bytes"})
        self.assertEqual(
            set(doc["params"][0]),
            {"name", "label", "type", "default", "min", "max", "step", "multiline", "tooltip", "advanced", "options", "media", "requires", "seed", "steps"},
        )
        self.assertTrue(all(isinstance(i, int) for i in doc["node_stages"].values()))

    def test_mask_kind_and_weight_requirements_come_from_the_entry_node(self) -> None:
        schema = _image_schema(self.image_plan)
        by_name = {p.name: p for p in schema.params}
        self.assertEqual(by_name["mask"].media.model_dump(), {"kind": "mask", "max": 1, "base": "images", "tag": None})
        self.assertEqual((by_name["ref_mode"].type, [(o.value, o.label) for o in by_name["ref_mode"].options]), ("enum", [("edit", "编辑第 1 张图"), ("reference", "参考生成新图")]))
        self.assertEqual((by_name["enhance"].default, by_name["upscale_4k"].default), (False, False))
        self.assertEqual(
            [r.model_dump() for r in by_name["enhance"].requires],
            [
                {"roles": ["pe_t2i"], "media_param": "images", "media_present": False, "reason": None},
                {"roles": ["pe_i2i"], "media_param": "images", "media_present": True, "reason": None},
            ],
        )
        self.assertEqual([r.model_dump() for r in by_name["upscale_4k"].requires], [{"roles": ["upscale_unet", "upscale_vae"], "media_param": None, "media_present": None, "reason": None}])
        self.assertTrue(all(not p.requires for p in schema.params if p.name not in ("enhance", "upscale_4k")))
        self.assertEqual([p.name for p in schema.params if p.seed], ["seed"])  # the param that is the generation seed; -1 means random
        self.assertEqual((by_name["seed"].min, by_name["seed"].default), (-1, -1))
        h3 = build_schema("h3_auto_api.json", build_h3_workflow.build(), _node_info("H3AutoRouter"), max_upload_bytes=None)
        self.assertEqual([p.name for p in h3.params if p.seed], ["seed"])
        self.assertEqual([p.name for p in schema.params if p.steps], ["steps"])  # the step count; its min 0 means auto
        self.assertEqual((by_name["steps"].min, by_name["steps"].default), (0, 0))
        self.assertEqual([p.name for p in h3.params if p.steps], ["steps"])  # its 0: by branch and Turbo

        lacking = _image_schema(self.image_plan, unavailable={"pe_t2i": "提示词增强 T2I需要 t2i.safetensors", "upscale_vae": "4K 放大 VAE需要 v.safetensors", "upscale_unet": "4K 放大模型需要 u.safetensors"})
        requires = {p.name: [r.reason for r in p.requires] for p in lacking.params if p.requires}
        self.assertEqual(
            requires,
            {
                "enhance": ["本机缺少权重：提示词增强 T2I需要 t2i.safetensors，可在本机设置里改选", None],
                "upscale_4k": ["本机缺少权重：4K 放大模型需要 u.safetensors（另有 1 项），可在本机设置里改选"],  # the first role named, and how many more
            },
        )
        self.assertEqual(missing_weights_reason(["A需要 a"]), "本机缺少权重：A需要 a，可在本机设置里改选")

    def test_fill_refuses_a_switch_the_target_cannot_run(self) -> None:
        wf = build_qwen_image_workflow.build()
        schema = _image_schema(self.image_plan, unavailable={"pe_t2i": "T2I需要 x", "upscale_unet": "放大需要 y"})
        base = {p.name: ([] if p.type == "media" else p.default) for p in schema.params}
        self.assertEqual(fill(wf, schema, base)["router"]["inputs"]["enhance"], False)  # off is always allowed
        with self.assertRaisesRegex(WorkflowSchemaError, "本机缺少权重：T2I需要 x"):  # no image: the T2I enhancer applies
            fill(wf, schema, {**base, "enhance": True})
        filled = fill(wf, schema, {**base, "enhance": True, "images": ["a.png"]})  # with an image the I2I enhancer applies, and it is there
        self.assertEqual(filled["router"]["inputs"]["enhance"], True)
        with self.assertRaisesRegex(WorkflowSchemaError, "放大需要 y"):  # a requirement without a condition always applies
            fill(wf, schema, {**base, "upscale_4k": True})
        self.assertEqual(fill(wf, _image_schema(self.image_plan), {**base, "upscale_4k": True, "enhance": True})["router"]["inputs"]["upscale_4k"], True)
        # a param that has no effect in the request's mode is still sent, and its requirements are not asked
        ignoring = fill(wf, schema, {**base, "upscale_4k": True}, ignored=["upscale_4k", "mask"])
        self.assertEqual(ignoring["router"]["inputs"]["upscale_4k"], True)
        with self.assertRaisesRegex(WorkflowSchemaError, "T2I需要 x"):  # the requirement of a param that is not ignored still holds
            fill(wf, schema, {**base, "enhance": True}, ignored=["upscale_4k"])

    def test_fill_sets_the_entry_node_and_encodes_media(self) -> None:
        wf = build_qwen_image_workflow.build()
        schema = _image_schema(self.image_plan)
        params = {p.name: ([] if p.type == "media" else p.default) for p in schema.params}
        params.update(prompt="a fox", images=["fox.png", "forest (2).png"], aspect_ratio="3:2")
        filled = fill(wf, schema, params)
        self.assertEqual(split_specs(filled["router"]["inputs"]["images"]), ["fox.png", "forest (2).png"])
        self.assertEqual(filled["router"]["inputs"]["prompt"], "a fox")
        self.assertEqual(wf["router"]["inputs"]["prompt"], "")  # the deployed workflow is not modified
        self.assertEqual(fill(wf, schema, {**params, "images": []})["router"]["inputs"]["images"], "")

        missing = dict(params)
        del missing["seed"]
        with self.assertRaisesRegex(WorkflowSchemaError, "缺少 seed"):
            fill(wf, schema, missing)
        with self.assertRaisesRegex(WorkflowSchemaError, "多出 nope"):
            fill(wf, schema, {**params, "nope": "auto"})
        # Any uploaded name reaches the router unchanged, including one that starts with "[" in
        # first position or contains a newline (ComfyUI's upload keeps the original name).
        for names in (["[draft].png"], ["[draft].png", "b.png"], ["a\nb.png", "c, d.png"], ['say "hi".png']):
            encoded = fill(wf, schema, {**params, "images": names})["router"]["inputs"]["images"]
            self.assertEqual(split_specs(encoded), names)
        for bad in ("fox.png", [""], [" "], [3]):
            with self.assertRaisesRegex(WorkflowSchemaError, "文件名列表", msg=bad):
                fill(wf, schema, {**params, "images": bad})

    def test_unusable_definitions_are_named(self) -> None:
        wf = build_qwen_image_workflow.build()
        unmarked = json.loads(json.dumps(wf))
        del unmarked["router"]["_meta"]["colab_entry"]
        with self.assertRaisesRegex(WorkflowSchemaError, "没有入口节点"):
            build_schema("x.json", unmarked, _node_info("QwenImageRouter"), max_upload_bytes=None)
        with self.assertRaisesRegex(WorkflowSchemaError, "没有输入定义"):
            build_schema("x.json", wf, {"output": []}, max_upload_bytes=None)
        info = _node_info("QwenImageRouter")
        info["input"]["required"]["image"] = ["IMAGE"]
        with self.assertRaisesRegex(WorkflowSchemaError, "image 没有默认值"):
            build_schema("x.json", wf, info, max_upload_bytes=None)
        info["input"]["required"]["image"] = ["IMAGE", {"default": None}]
        with self.assertRaisesRegex(WorkflowSchemaError, "类型 'IMAGE' 不能由表单填写"):
            build_schema("x.json", wf, info, max_upload_bytes=None)

    def test_a_mask_or_a_requirement_the_form_cannot_honour_is_named(self) -> None:
        wf = build_qwen_image_workflow.build()

        def broken(param: str, mutate) -> str:
            info = _node_info("QwenImageRouter")
            mutate(info["input"]["required"][param][1])
            with self.assertRaises(WorkflowSchemaError) as ctx:
                build_schema("x.json", wf, info, max_upload_bytes=None)
            return str(ctx.exception)

        self.assertIn("max 1", broken("mask", lambda o: o["colab_media"].update(max=2)))
        self.assertIn("base 指明", broken("mask", lambda o: o["colab_media"].pop("base")))
        self.assertIn("不是图片参数", broken("mask", lambda o: o["colab_media"].update(base="prompt")))
        self.assertIn("不是图片参数", broken("mask", lambda o: o["colab_media"].update(base="mask")))  # a mask is not drawn on a mask
        self.assertIn("只有遮罩可以带 base", broken("images", lambda o: o["colab_media"].update(base="images")))
        self.assertIn("colab_media.max", broken("images", lambda o: o["colab_media"].update(max=0)))
        self.assertIn("正好含一个 {n}", broken("images", lambda o: o["colab_media"].update(tag="<image>")))
        self.assertIn("正好含一个 {n}", broken("images", lambda o: o["colab_media"].update(tag="<image{n}{n}>")))
        self.assertIn("正好含一个 {n}", broken("images", lambda o: o["colab_media"].update(tag=1)))
        self.assertIn("不能带 tag", broken("mask", lambda o: o["colab_media"].update(tag="<mask{n}>")))
        self.assertIn("colab_requires 项无效", broken("enhance", lambda o: o["colab_requires"].append({"roles": []})))
        self.assertIn("colab_requires 项无效", broken("enhance", lambda o: o["colab_requires"].append({"roles": ["x"], "media_param": "images"})))  # a condition needs both fields
        self.assertIn("colab_requires 项无效", broken("enhance", lambda o: o["colab_requires"].append({"roles": ["x"], "other": 1})))
        self.assertIn("非空列表", broken("enhance", lambda o: o.update(colab_requires=[])))
        self.assertIn("不是素材的参数 'prompt'", broken("enhance", lambda o: o["colab_requires"][0].update(media_param="prompt")))
        self.assertIn("不是开关", broken("steps", lambda o: o.update(colab_requires=[{"roles": ["x"]}])))
        self.assertIn("colab_seed", broken("seed", lambda o: o.update(colab_seed="yes")))
        self.assertIn("colab_seed", broken("prompt", lambda o: o.update(colab_seed=True)))  # only an integer can be the seed
        self.assertIn("colab_steps", broken("prompt", lambda o: o.update(colab_steps=True)))  # only an integer counts steps


if __name__ == "__main__":
    unittest.main()
