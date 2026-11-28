"""A11 beyond input consistency: the entry node is the only place a user parameter is set.

In each built workflow, an input of another node that shares a name with an entry parameter must be
fed by a link, never by a literal that would be a second copy of the parameter. The only exceptions
are pinned ComfyUI node inputs that merely share the name and are fixed by design (listed below).
Both clients' submit and 生成's fill change only the entry node of the deployed workflow.
"""

from __future__ import annotations

import json
import unittest
from collections.abc import Mapping
from typing import Any

from clients.h3_client import H3Client
from clients.qwen_image_client import QwenImageClient
from comfy_assets.custom_nodes.colab_routers import NODE_CLASS_MAPPINGS
from comfy_assets.workflows import build_h3_workflow, build_qwen_image_workflow
from comfy_assets.workflows.workflow_format import find_entry
from manager.workflow_schema import build_schema, fill
from tests.fixtures.fake_comfy_gateway import FakeComfyGateway, GatewayScript

BUILDERS = {
    "h3_auto_api.json": build_h3_workflow,
    "qwen_image_auto_api.json": build_qwen_image_workflow,
}

# (workflow, node id, input) -> why the literal is not a user parameter.
FIXED_BY_DESIGN: dict[tuple[str, str, str], str] = {
    ("h3_auto_api.json", "da3", "mode"): "DA3Inference depth mode (mono), unrelated to the router's task mode",
    ("qwen_image_auto_api.json", "up_sample", "steps"): "SeedVR2 restores in one step (utility template)",
}


def _is_link(value: Any) -> bool:
    return isinstance(value, list) and len(value) == 2 and isinstance(value[0], str) and isinstance(value[1], int)


def _second_copies(name: str, workflow: Mapping[str, Any]) -> list[str]:
    entry = find_entry(workflow)
    assert entry is not None, f"{name} has no entry node"
    params = set(NODE_CLASS_MAPPINGS[entry.class_type].INPUT_TYPES()["required"])
    found = []
    for node_id, node in workflow.items():
        if node_id == entry.node_id:
            continue
        for input_name, value in node["inputs"].items():
            if input_name in params and not _is_link(value) and (name, node_id, input_name) not in FIXED_BY_DESIGN:
                found.append(f"{node_id}.{input_name}={value!r}")
    return found


class TestEntryOnly(unittest.TestCase):
    def test_no_user_parameter_is_set_outside_the_entry_node(self) -> None:
        for name, builder in BUILDERS.items():
            with self.subTest(workflow=name):
                self.assertEqual(_second_copies(name, builder.build()), [])

    def test_every_listed_exception_still_exists(self) -> None:
        for (name, node_id, input_name), _why in FIXED_BY_DESIGN.items():
            with self.subTest(workflow=name, node=node_id):
                value = BUILDERS[name].build()[node_id]["inputs"][input_name]
                self.assertFalse(_is_link(value))

    def test_both_clients_change_only_the_entry_node(self) -> None:
        cases = [
            (H3Client, "h3_auto_api.json", {"seconds": 8.0, "ref_image_size": "max", "control_strength": 0.4}),
            (QwenImageClient, "qwen_image_auto_api.json", {"aspect_ratio": "3:2", "upscale_4k": True, "seed": 5}),
        ]
        for client_cls, name, params in cases:
            with self.subTest(workflow=name):
                deployed = BUILDERS[name].build()
                script = GatewayScript(workflows={name: deployed}, node_classes=NODE_CLASS_MAPPINGS)
                with FakeComfyGateway(script) as gw:
                    client_cls(gw.url, api_key="k").submit("a quiet harbor", **params)
                sent = script.prompts[0]["prompt"]
                entry = find_entry(deployed).node_id
                changed = {nid for nid in deployed if sent[nid] != deployed[nid]}
                self.assertEqual(changed, {entry})
                diff = {k: v for k, v in sent[entry]["inputs"].items() if deployed[entry]["inputs"][k] != v}
                self.assertEqual(diff, {"prompt": "a quiet harbor", **params})

    def test_generate_fill_changes_only_the_entry_node(self) -> None:
        for name, builder in BUILDERS.items():
            with self.subTest(workflow=name):
                deployed = builder.build()
                entry = find_entry(deployed)
                cls = NODE_CLASS_MAPPINGS[entry.class_type]
                info = json.loads(json.dumps({"input": cls.INPUT_TYPES()}))
                schema = build_schema(name, deployed, info, max_upload_bytes=None)
                params = {p.name: ([] if p.type == "media" else p.default) for p in schema.params}
                params["prompt"] = "a quiet harbor"
                filled = fill(deployed, schema, params)
                self.assertEqual({nid for nid in deployed if filled[nid] != deployed[nid]}, {entry.node_id})

    def test_a_literal_copy_of_a_parameter_is_reported(self) -> None:
        workflow = build_qwen_image_workflow.build()
        workflow["sample"]["inputs"]["steps"] = 25
        self.assertEqual(_second_copies("qwen_image_auto_api.json", workflow), ["sample.steps=25"])


if __name__ == "__main__":
    unittest.main()
