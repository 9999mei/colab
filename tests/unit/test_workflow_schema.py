"""Unit tests for manager/workflow_schema.py: schema from the entry node's real INPUT_TYPES, stages,
upload limit from the stored plan, and fill."""

from __future__ import annotations

import json
import unittest

from comfy_assets.custom_nodes.colab_routers import NODE_CLASS_MAPPINGS
from comfy_assets.custom_nodes.colab_routers.media import split_specs
from comfy_assets.workflows import build_h3_workflow, build_qwen_image_workflow
from manager.catalog import load_catalog
from manager.workflow_schema import WorkflowSchemaError, build_schema, fill, max_upload_bytes
from tests.fixtures.catalog import PROJECT_ROOT, REAL_CATALOG_PATH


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
        schema = build_schema("h3_auto_api.json", wf, _node_info("H3AutoRouter"), self.h3_plan)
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
        wf = build_qwen_image_workflow.build()
        schema = build_schema("qwen_image_auto_api.json", wf, _node_info("QwenImageRouter"), self.image_plan)
        self.assertEqual([p.name for p in schema.params], ["prompt", "images", "aspect_ratio", "upscale_4k", "enhance", "steps", "seed"])
        self.assertEqual(schema.params[1].media.model_dump(), {"kind": "image", "max": 10})
        self.assertIsNone(schema.max_upload_bytes)
        self.assertIsNone(max_upload_bytes({"engine_args": {}}))
        self.assertEqual(max_upload_bytes({"engine_args": {"max_upload_mb": 1}}), 1048576)
        # The contract shape, written out (mapping §4.0).
        doc = schema.model_dump(mode="json")
        self.assertEqual(set(doc), {"workflow", "entry_node", "entry_class", "params", "stages", "node_stages", "max_upload_bytes"})
        self.assertEqual(
            set(doc["params"][0]),
            {"name", "label", "type", "default", "min", "max", "step", "multiline", "tooltip", "advanced", "options", "media"},
        )
        self.assertTrue(all(isinstance(i, int) for i in doc["node_stages"].values()))

    def test_fill_sets_the_entry_node_and_encodes_media(self) -> None:
        wf = build_qwen_image_workflow.build()
        schema = build_schema("qwen_image_auto_api.json", wf, _node_info("QwenImageRouter"), self.image_plan)
        params = {p.name: p.default for p in schema.params}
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
        with self.assertRaisesRegex(WorkflowSchemaError, "多出 mode"):
            fill(wf, schema, {**params, "mode": "auto"})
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
            build_schema("x.json", unmarked, _node_info("QwenImageRouter"), self.image_plan)
        with self.assertRaisesRegex(WorkflowSchemaError, "没有输入定义"):
            build_schema("x.json", wf, {"output": []}, self.image_plan)
        info = _node_info("QwenImageRouter")
        info["input"]["required"]["image"] = ["IMAGE"]
        with self.assertRaisesRegex(WorkflowSchemaError, "image 没有默认值"):
            build_schema("x.json", wf, info, self.image_plan)
        info["input"]["required"]["image"] = ["IMAGE", {"default": None}]
        with self.assertRaisesRegex(WorkflowSchemaError, "类型 'IMAGE' 不能由表单填写"):
            build_schema("x.json", wf, info, self.image_plan)


if __name__ == "__main__":
    unittest.main()
